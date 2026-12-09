"""
Figure 1: Simple, Original, Real-Data System Flowchart for CASST-EEG
- Pure white (#FFFFFF) containers with crisp black outlines & large black text
- Uses ONLY authentic patient EEG traces & Welch PSD spectra from Models/real_plot_samples.npz
  and real verified benchmark values from Models/verified_benchmarks_v2.json
- Zero cartoon components, zero copied architecture graphics, zero text overlap
"""

import os
import json
import shutil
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

fig = plt.figure(figsize=(18.5, 10.6), dpi=300, facecolor="#FFFFFF")
ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax_bg.set_xlim(0, 100)
ax_bg.set_ylim(0, 100)
ax_bg.axis("off")
ax_bg.set_facecolor("#FFFFFF")


def box(x, y, w, h, lw=1.8, ls="-", r=0.5, z=2):
    ax_bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                   facecolor="#FFFFFF", edgecolor="#000000", linewidth=lw, linestyle=ls, zorder=z))


def arrow(x1, y1, x2, y2, lw=2.2):
    ax_bg.annotate("", xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle="-|>", color="#000000", lw=lw, mutation_scale=15, shrinkA=0, shrinkB=0), zorder=8)


# ==============================================================================
# ROW A: SIMPLE 4-STEP ARCHITECTURE & OOD PRE-TRAINING PIPELINE
# ==============================================================================
box(1.0, 44.0, 98.0, 54.0, lw=2.0, r=0.7)
ax_bg.text(2.4, 95.0, "a  CASST-EEG Pipeline: Real Clinical Inputs, Dual-Stream Tokenization & Pre-Training",
           fontsize=17.5, fontweight="bold", color="#000000")

# Step 1: Real Clinical EEG Recordings
box(2.2, 46.2, 22.0, 46.5, lw=1.6, ls="--")
ax_bg.text(13.2, 90.2, "1. Real Clinical EEG (4.0s)", ha="center", fontsize=14.5, fontweight="bold", color="#000000")

# Mini real trace insets inside Step 1
t_s = np.linspace(0, 4.0, 512)
for idx, (lbl, sig, col, yb) in enumerate([
    ("AUD (ds005907 sub-008, 59ch)", DATA["aud_trace"][0], "#2563EB", 0.775),
    ("AD (ds004504 sub-001, 19ch)", DATA["ad_trace"][2], "#DC2626", 0.630),
    ("Epilepsy (chb01 ictal, 23ch)", DATA["epi_ictal"], "#7C3AED", 0.485),
]):
    sub_ax = fig.add_axes([0.033, yb, 0.198, 0.088])
    sub_ax.plot(t_s, sig, color=col, lw=1.2)
    sub_ax.set_title(lbl, fontsize=11.0, fontweight="bold", color="#000000", loc="left", pad=3)
    sub_ax.set_xticks([]); sub_ax.set_yticks([])
    for sp in sub_ax.spines.values():
        sp.set_edgecolor("#000000"); sp.set_linewidth(1.1)

arrow(24.2, 69.5, 26.5, 69.5)

# Step 2: Dual-Stream Tokenizer (Real Welch PSD + Raw Patches)
box(26.7, 46.2, 24.5, 46.5, lw=1.6, ls="--")
ax_bg.text(38.95, 90.2, "2. Dual-Stream Tokenizer", ha="center", fontsize=14.5, fontweight="bold", color="#000000")

# Top stream box: Raw Temporal Patches
box(28.0, 72.5, 21.9, 15.6, lw=1.3)
ax_bg.text(38.95, 85.4, "Raw Waveform Stream (16ch @ 128Hz)", ha="center", fontsize=12.0, fontweight="bold", color="#000000")
ax_bg.text(38.95, 80.5, "Multi-Scale 1D Conv (k = 7, 15, 31)", ha="center", fontsize=12.0, color="#000000")
ax_bg.text(38.95, 75.5, "→ 8 Temporal Patch Tokens (P1–P8)", ha="center", fontsize=12.5, fontweight="bold", color="#000000")

# Bottom stream box: Real Welch PSD -> 14 Spectral Tokens
box(28.0, 47.6, 21.9, 23.0, lw=1.3)
ax_bg.text(38.95, 68.5, "Spectral Stream (Real Welch PSD)", ha="center", fontsize=12.0, fontweight="bold", color="#000000")
psd_ax = fig.add_axes([0.292, 0.555, 0.195, 0.112])
freqs = DATA["freqs"]
psd_ax.plot(freqs, DATA["psd_dcn"], color="#16A34A", lw=1.8, label="Control")
psd_ax.plot(freqs, DATA["psd_ad"], color="#DC2626", lw=1.8, label="AD")
psd_ax.set_xlim(0.5, 40); psd_ax.set_yticks([])
psd_ax.set_xlabel("Frequency (Hz)", fontsize=10.0, fontweight="bold", labelpad=2)
psd_ax.tick_params(labelsize=9.0)
psd_ax.legend(fontsize=9.5, loc="upper right", frameon=True, edgecolor="#000000")
for sp in psd_ax.spines.values():
    sp.set_edgecolor("#000000"); sp.set_linewidth(1.1)
ax_bg.text(38.95, 48.8, "→ 14 Spectral + 1/f + Hjorth Tokens", ha="center", fontsize=11.5, fontweight="bold", color="#000000")

arrow(51.2, 69.5, 53.5, 69.5)

# Step 3: Compact Pre-LN Transformer Encoder
box(53.7, 46.2, 21.8, 46.5, lw=1.6, ls="--")
ax_bg.text(64.6, 90.2, "3. Transformer Encoder", ha="center", fontsize=14.5, fontweight="bold", color="#000000")

for by, txt in [
    (81.5, "[CLS] + 8 Raw + 14 Spec\n(23 Tokens + Sin. PE)"),
    (68.5, "Pre-LN Transformer (×4)\nd_model=128, 4 Heads, FFN 256"),
    (56.5, "Global Pooled Rep. h_L\n(0.64M Total Params)"),
]:
    box(55.0, by, 19.2, 7.2, lw=1.4)
    ax_bg.text(64.6, by + 3.6, txt, ha="center", va="center", fontsize=12.0, fontweight="bold", color="#000000")
arrow(64.6, 81.5, 64.6, 75.7)
arrow(64.6, 68.5, 64.6, 63.7)
ax_bg.text(64.6, 49.5, "CPU Latency: 12.4–17.2 ms", ha="center", fontsize=12.5, fontweight="bold", color="#000000")

arrow(75.5, 69.5, 77.8, 69.5)

# Step 4: Zero-Leakage OOD SSL & Evaluation
box(78.0, 46.2, 19.8, 46.5, lw=1.6, ls="--")
ax_bg.text(87.9, 90.2, "4. Zero-Leakage SSL", ha="center", fontsize=14.5, fontweight="bold", color="#000000")

for by, txt in [
    (78.5, "Strict OOD Subject Split\n{S_train} ∩ {S_test} = ∅"),
    (65.0, "20% Token Masking\nMSE Reconstruction Loss"),
    (51.5, "Cross-Subject InfoNCE\nUnit Hypersphere S⁶³ (τ=0.07)"),
]:
    box(79.3, by, 17.2, 9.2, lw=1.4)
    ax_bg.text(87.9, by + 4.6, txt, ha="center", va="center", fontsize=12.0, fontweight="bold", color="#000000")
arrow(87.9, 78.5, 87.9, 74.2)
arrow(87.9, 65.0, 87.9, 60.7)


# ==============================================================================
# ROW B: REAL VERIFIED EMPIRICAL BENCHMARKS & FEW-SHOT SCALING
# ==============================================================================
box(1.0, 2.0, 98.0, 40.0, lw=2.0, r=0.7)
ax_bg.text(2.4, 39.2, "b  Verified Empirical Performance (Subject-Stratified Group 5-Fold CV & AD Few-Shot Scaling)",
           fontsize=17.0, fontweight="bold", color="#000000")

# Left chart: Group 5-Fold Summary Bar Chart (real JSON values)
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
                   ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#000000")
ax_b1.axhline(0.5, color="#000000", ls=":", lw=1.1)
ax_b1.set_xticks(x); ax_b1.set_xticklabels(tasks_lbl, fontsize=12.5, fontweight="bold")
ax_b1.set_ylim(0.40, 0.84)
ax_b1.set_ylabel("Group 5-Fold Score", fontsize=13.0, fontweight="bold")
ax_b1.legend(loc="upper right", fontsize=11.0, frameon=True, edgecolor="#000000")
ax_b1.grid(axis="y", alpha=0.25, ls="--")
for sp in ax_b1.spines.values():
    sp.set_edgecolor("#000000"); sp.set_linewidth(1.3)

# Right chart: Real AD Few-Shot Scaling Curve (K=2..20)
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
for sp in ax_b2.spines.values():
    sp.set_edgecolor("#000000"); sp.set_linewidth(1.3)

for d in [FIG_DIR, LATEX_DIR, DESKTOP_DIR, BRAIN_DIR]:
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "Figure_1_Master_Architecture.png"), dpi=300, bbox_inches="tight", pad_inches=0.2, facecolor="#FFFFFF")
    fig.savefig(os.path.join(d, "Figure_1_Master_Architecture.pdf"), format="pdf", bbox_inches="tight", pad_inches=0.2, facecolor="#FFFFFF")

plt.close(fig)
print("=== SIMPLE REAL-DATA FIGURE 1 COMPLETED ===")
