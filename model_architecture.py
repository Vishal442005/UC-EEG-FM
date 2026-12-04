"""
CASST-EEG (Channel-Agnostic Self-Supervised Spectral-Temporal Transformer)
Replaces the degenerate seq_len=1 bottleneck with a genuine 23-token multi-scale architecture:
  - [CLS] summary token (1 token)
  - Multi-scale 1D convolutional raw temporal patch tokens (8 x 0.5s patches from montage-invariant signals)
  - Individual semantic spectral-complexity biomarker tokens (14 distinct biomarker tokens)
Supports 'hybrid' (proposed), 'spectral_only' (14 tokens), and 'raw_only' (8 tokens) modes for controlled ablations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class MultiScaleTemporalPatchStem(nn.Module):
    """
    Extracts 8 temporal patch tokens (0.5s each across 4.0s @ 128Hz) using parallel
    multi-scale depthwise-separable 1D convolutions (kernels 7, 15, 31 covering ~55ms to ~240ms)
    over channel-agnostic virtual waveforms OR 16 canonical regional channels.
    """
    def __init__(self, in_ch: int = 16, d_model: int = 128, num_patches: int = 8, dropout: float = 0.1):
        super().__init__()
        branch_dim = 32
        self.spatial_proj = nn.Conv1d(in_ch, 16, kernel_size=1) if in_ch != 16 else nn.Identity()
        self.b1 = nn.Conv1d(16, branch_dim, kernel_size=7, padding=3)
        self.b2 = nn.Conv1d(16, branch_dim, kernel_size=15, padding=7)
        self.b3 = nn.Conv1d(16, branch_dim, kernel_size=31, padding=15)
        self.fuse = nn.Sequential(
            nn.Conv1d(branch_dim * 3, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(num_patches)
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_wave: torch.Tensor) -> torch.Tensor:
        # x_wave: (B, C, 512) -> (B, 8, d_model)
        xw = self.spatial_proj(x_wave)
        f = torch.cat([F.gelu(self.b1(xw)), F.gelu(self.b2(xw)), F.gelu(self.b3(xw))], dim=1)
        pooled = self.fuse(f).transpose(1, 2)  # (B, 8, d_model)
        return self.drop(self.norm(pooled))


class UCEEGFoundationModel(nn.Module):
    """
    Channel-Agnostic Self-Supervised Spectral-Temporal Transformer (CASST-EEG).
    Total parameters (~0.62M in hybrid mode) support <5ms CPU single-epoch inference.
    """
    def __init__(
        self,
        in_features: int = 14,
        wave_channels: int = 16,
        num_patches: int = 8,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        latent_dim: int = 64,
        dropout: float = 0.1,
        mode: str = "hybrid"
    ):
        super().__init__()
        assert mode in ("hybrid", "spectral_only", "raw_only")
        self.mode = mode
        self.in_features = in_features
        self.num_patches = num_patches
        self.d_model = d_model

        # Individual learnable linear tokenizers per spectral biomarker: (1, L_spec, d_model)
        self.spec_weight = nn.Parameter(torch.randn(1, in_features, d_model) * 0.02)
        self.spec_bias = nn.Parameter(torch.zeros(1, in_features, d_model))
        self.spec_norm = nn.LayerNorm(d_model)
        self.spec_drop = nn.Dropout(dropout)

        # Multi-scale raw temporal patch tokenizer
        self.wave_stem = MultiScaleTemporalPatchStem(
            in_ch=wave_channels, d_model=d_model, num_patches=num_patches, dropout=dropout
        )

        # Learnable [CLS], [MASK], and modality/token-type embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.spec_type_embed = nn.Parameter(torch.randn(1, in_features, d_model) * 0.02)
        self.time_pos_enc = SinusoidalPositionalEncoding(d_model, max_len=32)
        self.mod_time_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Token-level Masked Spectral Reconstruction Head
        self.spec_recon_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )
        # Patch-level Masked Temporal Energy/Summary Reconstruction Head (mean, std, rms per 0.5s patch)
        self.patch_recon_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 3)
        )

        # Contrastive Projection Head onto S^{63} unit hypersphere
        self.projection_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim)
        )

    def _tokenize_spec(self, x_spec: torch.Tensor) -> torch.Tensor:
        # x_spec: (B, 14) -> (B, 14, d_model)
        toks = x_spec.unsqueeze(-1) * self.spec_weight + self.spec_bias
        toks = F.gelu(self.spec_norm(toks)) + self.spec_type_embed
        return self.spec_drop(toks)

    def forward(self, x_spec: torch.Tensor, x_wave: torch.Tensor = None, mask_prob: float = 0.0):
        b = x_spec.size(0)
        device = x_spec.device

        tokens_list = [self.cls_token.expand(b, -1, -1)]
        spec_mask = None
        patch_mask = None

        if self.mode in ("hybrid", "raw_only"):
            if x_wave is None:
                raise ValueError("x_wave must be provided in hybrid or raw_only mode.")
            t_toks = self.wave_stem(x_wave)
            t_toks = self.time_pos_enc(t_toks) + self.mod_time_embed
            if self.training and mask_prob > 0.0:
                patch_mask = torch.rand((b, self.num_patches), device=device) < mask_prob
                t_toks = torch.where(patch_mask.unsqueeze(-1), self.mask_token.expand(b, self.num_patches, -1), t_toks)
            tokens_list.append(t_toks)

        if self.mode in ("hybrid", "spectral_only"):
            s_toks = self._tokenize_spec(x_spec)
            if self.training and mask_prob > 0.0:
                spec_mask = torch.rand((b, self.in_features), device=device) < mask_prob
                s_toks = torch.where(spec_mask.unsqueeze(-1), self.mask_token.expand(b, self.in_features, -1), s_toks)
            tokens_list.append(s_toks)

        seq = torch.cat(tokens_list, dim=1)  # (B, 1 + L_time + L_spec, d_model)
        encoded = self.transformer_encoder(seq)

        cls_rep = encoded[:, 0, :]
        mean_rep = encoded[:, 1:, :].mean(dim=1)
        latent_rep = 0.5 * (cls_rep + mean_rep)

        spec_recon = None
        patch_recon = None
        idx_cursor = 1
        if self.mode in ("hybrid", "raw_only"):
            p_enc = encoded[:, idx_cursor:idx_cursor + self.num_patches, :]
            patch_recon = self.patch_recon_head(p_enc)  # (B, 8, 3)
            idx_cursor += self.num_patches
        if self.mode in ("hybrid", "spectral_only"):
            s_enc = encoded[:, idx_cursor:idx_cursor + self.in_features, :]
            spec_recon = self.spec_recon_head(s_enc).squeeze(-1)  # (B, 14)

        proj = self.projection_head(latent_rep)
        proj_norm = F.normalize(proj, p=2, dim=-1)

        return {
            "latent_rep": latent_rep,
            "projection": proj_norm,
            "spec_recon": spec_recon,
            "patch_recon": patch_recon,
            "spec_mask": spec_mask,
            "patch_mask": patch_mask,
            "encoded_tokens": encoded
        }


def compute_patch_targets(x_wave: torch.Tensor, num_patches: int = 8) -> torch.Tensor:
    """Computes (B, num_patches, 3) ground-truth patch summaries (mean, std, rms) from x_wave (B, 3, 512)."""
    b, c, t = x_wave.shape
    w_p = t // num_patches
    reshaped = x_wave[:, 0, :num_patches * w_p].view(b, num_patches, w_p)
    p_mean = reshaped.mean(dim=-1)
    p_std = reshaped.std(dim=-1)
    p_rms = torch.sqrt((reshaped ** 2).mean(dim=-1) + 1e-8)
    return torch.stack([p_mean, p_std, p_rms], dim=-1)


def compute_contrastive_loss(projections: torch.Tensor, labels: torch.Tensor, subjects: torch.Tensor = None, temperature: float = 0.07) -> torch.Tensor:
    """
    Cross-Subject Supervised Contrastive Loss (InfoNCE).
    If subjects are provided, positives are strictly samples from DIFFERENT subjects (S(p) != S(i))
    with the SAME diagnostic label (y_p == y_i), neutralizing patient biometric shortcuts.
    """
    device = projections.device
    batch_size = projections.shape[0]
    sim_matrix = torch.matmul(projections, projections.T) / temperature

    labels = labels.contiguous().view(-1, 1)
    pos_mask = torch.eq(labels, labels.T).float().to(device)
    if subjects is not None:
        subjects = subjects.contiguous().view(-1, 1)
        diff_sub = (~torch.eq(subjects, subjects.T)).float().to(device)
        pos_mask = pos_mask * diff_sub

    logits_mask = 1.0 - torch.eye(batch_size, device=device)
    pos_mask = pos_mask * logits_mask

    logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
    logits = sim_matrix - logits_max.detach()
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

    pos_per_row = pos_mask.sum(1)
    valid = pos_per_row > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)
    mean_log_prob_pos = (pos_mask[valid] * log_prob[valid]).sum(1) / pos_per_row[valid]
    return -mean_log_prob_pos.mean()
