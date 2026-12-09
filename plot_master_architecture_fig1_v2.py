"""
Figure 1: Real-Data Visual Pipeline for CASST-EEG (Zero Cartoon / Zero Plagiarism Risk)
- Pure white (#FFFFFF) structural containers with crisp black outlines & large black text
- Stage 1: Real 4.0s patient waveforms (AUD sub-008, AD sub-001, Epilepsy chb01)
- Stage 2: Real 16ch x 512 EEG matrix sliced into 8 raw temporal patches + Real Welch PSD spectrum
- Stage 3: Real 23x23 Transformer token affinity heatmap + Real 128-D pooled h_L vector
- Stage 4: Real 14-token masked reconstruction check + Real S^63 contrastive projection scatter
- Row b: Verified Group 5-Fold CV holdout comparison + Real AD Few-Shot K=2..20 curve
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Models")
FIG_DIR = os.path.join(BASE_DIR, "Figures")
LATEX_DIR = os.path.join(BASE_DIR, "latex_paper", "figures")
DESKTOP_DIR = os.path.join(os.path.dirname(BASE_DIR), "Figures")
BRAIN_DIR = r"C:\Users\Visha\.gemini\antigravity\brain\a487a487-156f-4781-ba99-0b2ec1ba776a"

DATA = np.load(os.path.join(MODEL_DIR, "real_plot_samples.npz"))
with open(os.path.join(MODEL_DIR, "verified_benchmarks_v2.json"), "r") as jf:
    BM = json.load(jf)

fig = plt.figure(figsize=(19.0, 11.2), dpi=300, facecolor="#FFFFFF")
ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax_bg.set_xlim(0, 100)
ax_bg.set_ylim(0, 100)
ax_bg.axis("off")
ax_bg.set_facecolor("#FFFFFF")


def box(x, y, w, h, lw=1.8, ls="-", r=0.5, z=2):
    ax_bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                   facecolor="#FFFFFF", edgecolor="#000000", linewidth=lw, linestyle=ls, zorder=z))


def arrow(x1, y1, x2, y2, lw=2.4):
    ax_bg.annotate("", xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle="-|>", color="#000000", lw=lw, mutation_scale=15, shrinkA=0, shrinkB=0), zorder=8)


def style_inset(sub_ax):
    for sp in sub_ax.spines.values():
        sp.set_edgecolor("#000000")
        sp.set_linewidth(1.1)


# ==============================================================================
# ROW A: 4 VISUAL REAL-DATA PIPELINE STAGES
# ==============================================================================
box(1.0, 44.0, 98.0, 54.0, lw=2.0, r=0.7)
ax_bg.text(2.4, 95.2, "a  CASST-EEG Visual Pipeline: Authentic Cohort Signals, Tokenized Tensors & Latent Geometry",
           fontsize=17.5, fontweight="bold", color="#000000")

# Stage 1: Real Clinical EEG Recordings
box(2.0, 45.8, 21.5, 47.4, lw=1.6, ls="--")
ax_bg.text(12.75, 90.6, "1. Real Clinical EEG (4.0s)", ha="center", fontsize=14.0, fontweight="bold", color="#000000")
t_s = np.linspace(0, 4.0, 512)
for lbl, sig, col, yb in [
    ("AUD (ds005907 sub-008, 59ch)", DATA["aud_trace"][0], "#2563EB", 0.775),
    ("AD (ds004504 sub-001, 19ch)", DATA["ad_trace"][2], "#DC2626", 0.630),
    ("Epilepsy (chb01 ictal, 23ch)", DATA["epi_ictal"], "#7C3AED", 0.485),
]:
    sa = fig.add_axes([0.030, yb, 0.195, 0.088])
    sa.plot(t_s, sig, color=col, lw=1.25)
    sa.set_title(lbl, fontsize=10.8, fontweight="bold", color="#000000", loc="left", pad=3)
    sa.set_xticks([]); sa.set_yticks([])
    style_inset(sa)

arrow(23.5, 69.5, 25.6, 69.5)

# Stage 2: Dual-Stream Tokenizer (Real 16ch Patch Matrix + Real Welch PSD)
box(25.8, 45.8, 24.4, 47.4, lw=1.6, ls="--")
ax_bg.text(38.0, 90.6, "2. Dual-Stream Tokenizer (23 Tok.)", ha="center", fontsize=14.0, fontweight="bold", color="#000000")

# 2A: Real 16ch x 512 raw EEG image sliced into 8 patches
sa_raw = fig.add_axes([0.275, 0.735, 0.210, 0.118])
sa_raw.imshow(DATA["raw16_ad_epoch"], aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
for px in range(64, 512, 64):
    sa_raw.axvline(px, color="#000000", ls="--", lw=1.0)
sa_raw.set_title("16ch EEG → 8 Conv Patches (P1–P8)", fontsize=10.8, fontweight="bold", color="#000000", pad=4)
sa_raw.set_xticks([32, 160, 288, 416]); sa_raw.set_xticklabels(["P1", "P3", "P5", "P7"], fontsize=9.0, fontweight="bold")
sa_raw.set_yticks([0, 15]); sa_raw.set_yticklabels(["Ch1", "Ch16"], fontsize=8.5, fontweight="bold")
style_inset(sa_raw)

# 2B: Real Welch PSD curve
sa_psd = fig.add_axes([0.275, 0.518, 0.210, 0.125])
freqs = DATA["freqs"]
sa_psd.plot(freqs, DATA["psd_dcn"], color="#16A34A", lw=2.0, label="Control")
sa_psd.plot(freqs, DATA["psd_ad"], color="#DC2626", lw=2.0, label="AD")
sa_psd.set_xlim(0.5, 40); sa_psd.set_yticks([])
sa_psd.set_title("Real Welch PSD → 14 Spec. Tokens", fontsize=10.8, fontweight="bold", color="#000000", pad=4)
sa_psd.set_xlabel("Frequency (Hz)", fontsize=9.5, fontweight="bold", labelpad=2)
sa_psd.tick_params(labelsize=8.5)
sa_psd.legend(fontsize=9.0, loc="upper right", frameon=True, edgecolor="#000000")
style_inset(sa_psd)

arrow(50.2, 69.5, 52.3, 69.5)

# Stage 3: Pre-LN Transformer Encoder (Real 23x23 Token Affinity + Real h_L Vector)
box(52.5, 45.8, 22.8, 47.4, lw=1.6, ls="--")
ax_bg.text(63.9, 90.6, "3. Transformer (0.64M, ×4)", ha="center", fontsize=14.0, fontweight="bold", color="#000000")

sa_att = fig.add_axes([0.550, 0.625, 0.180, 0.228])
im_att = sa_att.imshow(DATA["token_aff_23"], cmap="viridis", aspect="equal")
sa_att.axhline(0.5, color="white", ls="--", lw=0.9); sa_att.axhline(8.5, color="white", ls="--", lw=0.9)
sa_att.axvline(0.5, color="white", ls="--", lw=0.9); sa_att.axvline(8.5, color="white", ls="--", lw=0.9)
sa_att.set_title("Real 23×23 Token Affinity Map", fontsize=10.8, fontweight="bold", color="#000000", pad=4)
sa_att.set_xticks([0, 4, 15]); sa_att.set_xticklabels(["CLS", "Raw", "Spec"], fontsize=9.0, fontweight="bold")
sa_att.set_yticks([0, 4, 15]); sa_att.set_yticklabels(["CLS", "Raw", "Spec"], fontsize=9.0, fontweight="bold")
style_inset(sa_att)

sa_hl = fig.add_axes([0.542, 0.505, 0.195, 0.042])
sa_hl.imshow(DATA["h_L_128"][None, :], aspect="auto", cmap="coolwarm")
sa_hl.set_title("Real Pooled h_L ∈ R¹²⁸ (CPU: 12.4–17.2 ms)", fontsize=10.2, fontweight="bold", color="#000000", pad=4)
sa_hl.set_xticks([]); sa_hl.set_yticks([])
style_inset(sa_hl)

arrow(75.3, 69.5, 77.4, 69.5)

# Stage 4: Zero-Leakage OOD Self-Supervised Pre-Training
box(77.6, 45.8, 20.4, 47.4, lw=1.6, ls="--")
ax_bg.text(87.8, 90.6, "4. Zero-Leakage OOD SSL", ha="center", fontsize=14.0, fontweight="bold", color="#000000")

# 4A: Real 14-token Masked Reconstruction comparison
sa_rec = fig.add_axes([0.795, 0.728, 0.172, 0.125])
idx14 = np.arange(14)
sa_rec.plot(idx14, DATA["spec14_ad_norm"], "ko-", lw=1.4, ms=3.5, label="True")
sa_rec.plot(idx14, DATA["spec14_ad_recon"], "rs--", lw=1.3, ms=3.0, label="Recon")
sa_rec.set_title("20% Token Mask Recon (Real)", fontsize=10.5, fontweight="bold", color="#000000", pad=4)
sa_rec.set_xticks([0, 5, 11]); sa_rec.set_xticklabels(["BP", "DE", "1/f"], fontsize=8.5, fontweight="bold")
sa_rec.set_yticks([])
sa_rec.legend(fontsize=8.5, loc="upper right", frameon=True, edgecolor="#000000")
style_inset(sa_rec)

# 4B: Real S^63 Contrastive Projection Scatter (600 real epochs)
sa_sph = fig.add_axes([0.795, 0.500, 0.172, 0.148])
py = DATA["proj_y"]
p2 = DATA["proj_2d"]
for cid, cn, cc in [(0, "CN", "#16A34A"), (1, "AD", "#DC2626"), (2, "AUD", "#D97706"), (4, "EPI", "#2563EB")]:
    m = (py == cid)
    sa_sph.scatter(p2[m, 0], p2[m, 1], s=8, alpha=0.65, color=cc, label=cn)
sa_sph.set_title("Real S⁶³ InfoNCE Manifold", fontsize=10.5, fontweight="bold", color="#000000", pad=4)
sa_sph.set_xticks([]); sa_sph.set_yticks([])
sa_sph.legend(fontsize=8.0, loc="upper right", ncol=2, frameon=True, edgecolor="#000000", markerscale=1.4)
style_inset(sa_sph)


# ==============================================================================
# ROW B: REAL VERIFIED EMPIRICAL BENCHMARKS & FEW-SHOT SCALING
# ==============================================================================
box(1.0, 2.0, 98.0, 40.0, lw=2.0, r=0.7)
ax_bg.text(2.4, 39.2, "b  Verified Empirical Performance (Subject-Stratified Group 5-Fold CV & AD Few-Shot Scaling)",
           fontsize=17.0, fontweight="bold", color="#000000")

ax_b1 = fig.add_axes([0.055, 0.075, 0.42, 0.275])
tasks_lbl = ["AUD\n(AUROC)", "Dementia\n(AUROC)", "Epilepsy\n(Bal. Acc.)"]
x = np.arange(3)
w = 0.24
casst_v = [BM["tasks"]["task_alcoholism"]["CASST-EEG (Hybrid)"]["auroc"],
           BM["tasks"]["task_dementia"]["CASST-EEG (Hybrid)"]["auroc"],
           BM["tasks"]["task_epilepsy"]["CASST-EEG (Spectral-Only)"]["balanced_accuracy"]]
lgbm_v = [BM["tasks"]["task_alcoholism"]["LightGBM"]["auroc"],
          BM["tasks"]["task_dementia"]["LightGBM"]["auroc"],
          BM["tasks"]["task_epilepsy"]["LightGBM"]["balanced_accuracy"]]
biot_v = [BM["tasks"]["task_alcoholism"]["BIOT"]["auroc"],
          BM["tasks"]["task_dementia"]["BIOT"]["auroc"],
          BM["tasks"]["task_epilepsy"]["BIOT"]["balanced_accuracy"]]

for off, vals, lbl, col in [(-w, casst_v, "CASST-EEG (Ours)", "#DC2626"), (0, lgbm_v, "LightGBM", "#475569"), (w, biot_v, "BIOT", "#2563EB")]:
    bars = ax_b1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="#000000", lw=1.1)
    for b in bars:
        ax_b1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{b.get_height():.3f}",
                   ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#000000",
                   bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.6))
ax_b1.axhline(0.5, color="#000000", ls=":", lw=1.1)
ax_b1.set_xticks(x); ax_b1.set_xticklabels(tasks_lbl, fontsize=12.5, fontweight="bold")
ax_b1.set_ylim(0.40, 0.84)
ax_b1.set_ylabel("Group 5-Fold Score", fontsize=13.0, fontweight="bold")
ax_b1.legend(loc="upper right", fontsize=11.0, frameon=True, edgecolor="#000000")
ax_b1.grid(axis="y", alpha=0.25, ls="--")
style_inset(ax_b1)

ax_b2 = fig.add_axes([0.555, 0.075, 0.405, 0.275])
ks = [2, 5, 10, 20]
for mn, col, fmt in [("CASST-EEG", "#DC2626", "-o"), ("BIOT", "#2563EB", "-s"), ("LightGBM", "#D97706", "--D"), ("CatBoost", "#7C3AED", "-.v")]:
    ys = [BM["few_shot"]["AD_vs_CN"][f"K={k}"][mn]["mean"] for k in ks]
    ax_b2.plot(ks, ys, fmt, color=col, lw=2.4, ms=7, label=mn)
ax_b2.set_xticks(ks)
ax_b2.set_xlabel("Labeled Patients per Class (K)", fontsize=13.0, fontweight="bold")
ax_b2.set_ylabel("AD vs. CN AUROC", fontsize=13.0, fontweight="bold")
ax_b2.set_ylim(0.55, 0.90)
ax_b2.legend(loc="lower right", fontsize=11.0, frameon=True, edgecolor="#000000", ncol=2)
ax_b2.grid(alpha=0.25, ls="--")
style_inset(ax_b2)

for d in [FIG_DIR, LATEX_DIR, DESKTOP_DIR, BRAIN_DIR]:
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "Figure_1_Master_Architecture.png"), dpi=300, bbox_inches="tight", pad_inches=0.2, facecolor="#FFFFFF")
    fig.savefig(os.path.join(d, "Figure_1_Master_Architecture.pdf"), format="pdf", bbox_inches="tight", pad_inches=0.2, facecolor="#FFFFFF")

plt.close(fig)
print("=== MULTI-STAGE REAL-DATA VISUAL FIGURE 1 COMPLETED ===")
