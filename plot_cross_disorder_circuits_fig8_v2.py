"""
Figure 8: Simple, Authentic Multi-Cohort Neurophysiology & Verified Transfer Summary
- Zero cartoon brains or synthetic Gaussian bumps: plots REAL Welch PSDs (ds004504, ds005907),
  REAL interictal -> ictal waveforms (chb01.h5), and REAL verified benchmark bars
- Pure white (#FFFFFF) containers, black outlines, simple large black text, zero overlap
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "black",
    "axes.linewidth": 1.6,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.titlesize": 15.5,
    "axes.titleweight": "bold",
    "legend.fontsize": 11.5,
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

fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.2), dpi=300)
freqs = DATA["freqs"]

# Panel a: Real Welch PSD for AD vs Control (ds004504)
ax = axes[0, 0]
ax.plot(freqs, DATA["psd_dcn"], color="#16A34A", lw=2.6, label="Healthy Control (sub-037)")
ax.plot(freqs, DATA["psd_ad"], color="#DC2626", lw=2.6, label="Alzheimer's Disease (sub-001)")
ax.axvspan(8, 13, color="#16A34A", alpha=0.10, label="Alpha Band (8–13 Hz)")
ax.set_xlim(0.5, 40)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Relative Spectral Power")
ax.set_title("a  Dementia Cohort (ds004504): Real Welch PSD", loc="left", pad=10)
ax.legend(loc="upper right", frameon=True, edgecolor="black")
ax.grid(alpha=0.25, ls="--")

# Panel b: Real Welch PSD for AUD vs Control (ds005907)
ax = axes[0, 1]
ax.plot(freqs, DATA["psd_acn"], color="#16A34A", lw=2.6, label="Healthy Control (sub-001)")
ax.plot(freqs, DATA["psd_aud"], color="#2563EB", lw=2.6, label="Alcohol Use Disorder (sub-008)")
ax.axvspan(13, 40, color="#2563EB", alpha=0.10, label="Fast Beta/Gamma (13–40 Hz)")
ax.set_xlim(0.5, 40)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Relative Spectral Power")
ax.set_title("b  Alcoholism Cohort (ds005907): Real Welch PSD", loc="left", pad=10)
ax.legend(loc="upper right", frameon=True, edgecolor="black")
ax.grid(alpha=0.25, ls="--")

# Panel c: Real CHB-MIT Interictal -> Ictal EEG Waveform (chb01)
ax = axes[1, 0]
t_full = np.linspace(0, 8.0, 1024)
sig_cat = np.concatenate([DATA["epi_inter"], DATA["epi_ictal"]]) * 1e6
ax.plot(t_full[:512], sig_cat[:512], color="#475569", lw=1.6, label="Interictal Baseline (0–4s)")
ax.plot(t_full[512:], sig_cat[512:], color="#7C3AED", lw=1.8, label="Ictal Seizure Epoch (4–8s)")
ax.axvline(4.0, color="#DC2626", ls="--", lw=2.0, label="Seizure Onset")
ax.set_xlabel("Time (Seconds)")
ax.set_ylabel("Amplitude (μV)")
ax.set_title("c  Pediatric Epilepsy (CHB-MIT chb01): Real EEG Transition", loc="left", pad=10)
ax.legend(loc="upper left", frameon=True, edgecolor="black")
ax.grid(alpha=0.25, ls="--")

# Panel d: Verified Transfer & Imbalance Summary (Real Metrics)
ax = axes[1, 1]
cats = ["Strict Zero-Shot\n(AUD→AD AUROC)", "Few-Shot AD\n(K=10 AUROC)", "Few-Shot AD\n(K=20 AUROC)", "Epilepsy 1:295\n(Bal. Acc.)"]
x = np.arange(len(cats))
w = 0.25
casst_m = [BM["zero_shot"]["AUD_to_AD"]["CASST-EEG"],
           BM["few_shot"]["AD_vs_CN"]["K=10"]["CASST-EEG"]["mean"],
           BM["few_shot"]["AD_vs_CN"]["K=20"]["CASST-EEG"]["mean"],
           BM["tasks"]["task_epilepsy"]["CASST-EEG (Spectral-Only)"]["balanced_accuracy"]]
biot_m = [BM["zero_shot"]["AUD_to_AD"]["BIOT"],
          BM["few_shot"]["AD_vs_CN"]["K=10"]["BIOT"]["mean"],
          BM["few_shot"]["AD_vs_CN"]["K=20"]["BIOT"]["mean"],
          BM["tasks"]["task_epilepsy"]["BIOT"]["balanced_accuracy"]]
lgbm_m = [BM["zero_shot"]["AUD_to_AD"]["LightGBM"],
          BM["few_shot"]["AD_vs_CN"]["K=10"]["LightGBM"]["mean"],
          BM["few_shot"]["AD_vs_CN"]["K=20"]["LightGBM"]["mean"],
          BM["tasks"]["task_epilepsy"]["LightGBM"]["balanced_accuracy"]]

for off, vals, lbl, col in [(-w, casst_m, "CASST-EEG (Ours)", "#DC2626"), (0, biot_m, "BIOT", "#2563EB"), (w, lgbm_m, "LightGBM", "#475569")]:
    bars = ax.bar(x + off, vals, w, label=lbl, color=col, edgecolor="black", lw=1.1)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=10.5, fontweight="bold")
ax.axhline(0.5, color="black", ls=":", lw=1.2)
ax.set_xticks(x); ax.set_xticklabels(cats, fontweight="bold", fontsize=11.5)
ax.set_ylim(0.40, 0.96)
ax.set_ylabel("Held-Out Score")
ax.set_title("d  Verified Cross-Cohort Transfer & Imbalance Summary", loc="left", pad=10)
ax.legend(loc="upper right", frameon=True, edgecolor="black")
ax.grid(axis="y", alpha=0.25, ls="--")

fig.tight_layout(h_pad=3.0, w_pad=2.8)
for d in [FIG_DIR, LATEX_DIR, DESKTOP_DIR, BRAIN_DIR]:
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "Figure_8_Cross_Disorder_Neurobiology_and_Connectomes.png"), dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="#FFFFFF")
    fig.savefig(os.path.join(d, "Figure_8_Cross_Disorder_Neurobiology_and_Connectomes.pdf"), format="pdf", bbox_inches="tight", pad_inches=0.22, facecolor="#FFFFFF")

plt.close(fig)
print("=== SIMPLE REAL-DATA FIGURE 8 COMPLETED ===")
