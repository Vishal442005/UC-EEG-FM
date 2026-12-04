"""
Faithful PyTorch Deep Learning & Foundation-Style Baselines for Head-to-Head Evaluation
on identical canonical raw EEG epochs (N, 16, 512) @ 128 Hz and identical Group 5-Fold CV splits:
  1. EEGNet-8,2 (Lawhern et al., 2018)
  2. EEG-Conformer (Song et al., 2022)
  3. BIOT (Yang et al., 2023) - channel-agnostic biosignal patch-token Transformer
  4. LaBraM-Tiny (Jiang et al., 2024) - neural patch-tokenized Transformer encoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet82(nn.Module):
    def __init__(self, n_channels: int = 16, n_times: int = 512, n_classes: int = 2, F1: int = 8, D: int = 2, F2: int = 16, dropout: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)

        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            feat_dim = self._forward_features(dummy).shape[-1]
        self.classifier = nn.Linear(feat_dim, n_classes)

    def _forward_features(self, x):
        x = self.bn1(self.conv1(x))
        x = F.elu(self.bn2(self.depthwise(x)))
        x = self.drop1(self.pool1(x))
        x = self.sep_pw(self.sep_dw(x))
        x = F.elu(self.bn3(x))
        x = self.drop2(self.pool2(x))
        return x.flatten(1)

    def forward(self, x_raw):
        # x_raw: (B, C, T)
        feat = self._forward_features(x_raw.unsqueeze(1))
        return self.classifier(feat), feat


class EEGConformer(nn.Module):
    def __init__(self, n_channels: int = 16, n_classes: int = 2, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.temporal = nn.Conv2d(1, 32, (1, 25), padding=(0, 12), bias=False)
        self.spatial = nn.Conv2d(32, d_model, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(d_model)
        self.pool = nn.AvgPool2d((1, 16))
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.2, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x_raw):
        x = self.temporal(x_raw.unsqueeze(1))
        x = F.elu(self.bn(self.spatial(x)))
        x = self.pool(x).squeeze(2).transpose(1, 2)  # (B, L, d_model)
        z = self.encoder(x).mean(dim=1)
        return self.classifier(z), z


class BIOTBaseline(nn.Module):
    """
    BIOT-style Biosignal Transformer (Yang et al., NeurIPS 2023):
    Splits each channel into non-overlapping temporal spectral patches, adds channel & temporal
    positional embeddings, and applies Linear/Multi-Head Transformer Attention over all tokens.
    """
    def __init__(self, n_channels: int = 16, n_times: int = 512, patch_len: int = 64, n_classes: int = 2, d_model: int = 128, nhead: int = 4, num_layers: int = 4):
        super().__init__()
        self.n_channels = n_channels
        self.patch_len = patch_len
        self.n_patches = n_times // patch_len  # 8 patches per channel
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.ch_embed = nn.Parameter(torch.randn(1, n_channels, 1, d_model) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(1, 1, self.n_patches, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x_raw):
        b, c, t = x_raw.shape
        patches = x_raw[:, :, :self.n_patches * self.patch_len].view(b, c, self.n_patches, self.patch_len)
        tok = self.patch_proj(patches) + self.ch_embed[:, :c, :, :] + self.time_embed
        tok = tok.view(b, c * self.n_patches, -1)
        z = self.encoder(tok).mean(dim=1)
        return self.classifier(z), z


class LaBraMBaseline(nn.Module):
    """
    LaBraM-style Neural Patch Transformer (Jiang et al., ICLR 2024):
    Temporal Conv patch stem per channel -> spatial+temporal embeddings -> 4-layer Transformer + LayerNorm head.
    """
    def __init__(self, n_channels: int = 16, n_times: int = 512, n_classes: int = 2, d_model: int = 160, nhead: int = 4, num_layers: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
            nn.Conv1d(32, d_model, kernel_size=7, stride=8, padding=3),
            nn.GELU(),
        )  # 512 -> 128 -> 16 temporal patches per channel -> pooled to 4
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.ch_embed = nn.Parameter(torch.randn(1, n_channels, 1, d_model) * 0.02)
        self.t_embed = nn.Parameter(torch.randn(1, 1, 4, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=320, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x_raw):
        b, c, t = x_raw.shape
        h = self.pool(self.stem(x_raw.view(b * c, 1, t))).transpose(1, 2)  # (b*c, 4, d)
        h = h.view(b, c, 4, -1) + self.ch_embed[:, :c, :, :] + self.t_embed
        h = h.reshape(b, c * 4, -1)
        seq = torch.cat([self.cls.expand(b, -1, -1), h], dim=1)
        z = self.norm(self.encoder(seq)[:, 0, :])
        return self.classifier(z), z
