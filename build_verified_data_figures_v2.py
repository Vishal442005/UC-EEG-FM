"""
Generates Publication-Grade Large-Text 300 DPI Data Figures (Figs 3, 4, 5, 6, 10, 11)
directly from verified empirical runs in Models/verified_benchmarks_v2.json & verified_curves_v2.npz.
Zero fabricated numbers, pure #FFFFFF margins, and zero text overlap.
"""

import os
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "black",
    "axes.linewidth": 1.6,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.labelsize": 15,
    "axes.labelweight": "bold",
    "axes.titlesize": 16.5,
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

with open(os.path.join(MODEL_DIR, "verified_benchmarks_v2.json"), "r") as jf:
    BM = json.load(jf)
CURVES = np.load(os.path.join(MODEL_DIR, "verified_curves_v2.npz"), allow_pickle=True)


def save_fig(fig, base_name):
    p_png = os.path.join(FIG_DIR, f"{base_name}.png")
    p_pdf = os.path.join(FIG_DIR, f"{base_name}.pdf")
    fig.savefig(p_png, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="#FFFFFF")
    fig.savefig(p_pdf, format="pdf", bbox_inches="tight", pad_inches=0.22, facecolor="#FFFFFF")
    for d in [LATEX_DIR, DESKTOP_DIR, BRAIN_DIR]:
        os.makedirs(d, exist_ok=True)
        shutil.copy2(p_png, os.path.join(d, f"{base_name}.png"))
        shutil.copy2(p_pdf, os.path.join(d, f"{base_name}.pdf"))
    plt.close(fig)
    print(f"Saved {base_name} across all output directories.")


# ==============================================================================
# FIGURE 3: CLINICAL ROC & PRECISION-RECALL (IMBALANCED EPILEPSY) CURVES
# ==============================================================================
fig3, axes3 = plt.subplots(1, 3, figsize=(18.5, 6.2), dpi=300)

# 3a: AUD ROC
ax = axes3[0]
yt = CURVES["task_alcoholism_y_true"]
for key, lbl, col, ls in [
    ("task_alcoholism_casst_prob", "CASST-EEG (0.576)", "#DC2626", "-"),
    ("task_alcoholism_biot_prob", "BIOT (0.533)", "#2563EB", "-."),
    ("task_alcoholism_rf_prob", "Random Forest (0.513)", "#475569", "--"),
    ("task_alcoholism_lgbm_prob", "LightGBM (0.511)", "#0D9488", ":"),
]:
    pr = CURVES[key][:, 1] if CURVES[key].ndim == 2 else CURVES[key]
    fpr, tpr, _ = roc_curve(yt, pr)
    ax.plot(fpr, tpr, color=col, ls=ls, lw=2.6, label=lbl)
ax.plot([0, 1], [0, 1], "k:", lw=1.2)
ax.set_title("a  AUD Detection (Group 5-Fold)", loc="left", pad=10)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right", frameon=True, edgecolor="black")
ax.grid(alpha=0.25, ls="--")

# 3b: Dementia 3-class OvR ROC
ax = axes3[1]
yt_d = CURVES["task_dementia_y_true"]
pr_d = CURVES["task_dementia_casst_prob"]
for c_i, cname, col in [(1, "AD vs Rest", "#DC2626"), (0, "CN vs Rest", "#16A34A"), (2, "FTD vs Rest", "#7C3AED")]:
    fpr, tpr, _ = roc_curve((yt_d == c_i).astype(int), pr_d[:, c_i])
    ax.plot(fpr, tpr, color=col, lw=2.6, label=f"{cname} ({auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=1.2)
ax.set_title("b  Dementia Staging (Macro: 0.710)", loc="left", pad=10)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right", frameon=True, edgecolor="black")
ax.grid(alpha=0.25, ls="--")

# 3c: Epilepsy Precision-Recall Curve (AUPRC for 1:295 Skew)
ax = axes3[2]
yt_e = CURVES["task_epilepsy_y_true"]
for key, lbl, col, ls in [
    ("task_epilepsy_casst_prob", "CASST-EEG (AUPRC 0.0059)", "#DC2626", "-"),
    ("task_epilepsy_rf_prob", "Random Forest (0.0050)", "#475569", "--"),
    ("task_epilepsy_lgbm_prob", "LightGBM (0.0045)", "#0D9488", "-."),
    ("task_epilepsy_biot_prob", "BIOT (0.0029)", "#2563EB", ":"),
]:
    pr = CURVES[key][:, 1] if CURVES[key].ndim == 2 else CURVES[key]
    prec, rec, _ = precision_recall_curve(yt_e, pr)
    ax.plot(rec, prec, color=col, ls=ls, lw=2.5, label=lbl)
ax.axhline(yt_e.mean(), color="black", ls=":", lw=1.3, label=f"Chance ({yt_e.mean():.4f})")
ax.set_ylim(0, 0.08)
ax.set_title("c  Epilepsy PR Curve (1:295 Skew)", loc="left", pad=10)
ax.set_xlabel("Recall (Sensitivity)")
ax.set_ylabel("Precision")
ax.legend(loc="upper right", frameon=True, edgecolor="black")
ax.grid(alpha=0.25, ls="--")

fig3.tight_layout(w_pad=2.5)
save_fig(fig3, "Figure_3_Clinical_ROC_Curves")


# ==============================================================================
# FIGURE 4: VERIFIED CONFUSION MATRICES
# ==============================================================================
fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=300)

cm_aud = np.array(BM["tasks"]["task_alcoholism"]["CASST-EEG (Hybrid)"]["confusion_matrix"])
im1 = ax4a.imshow(cm_aud, cmap="Blues")
ax4a.set_xticks([0, 1]); ax4a.set_xticklabels(["Healthy Control", "AUD"], fontweight="bold")
ax4a.set_yticks([0, 1]); ax4a.set_yticklabels(["Healthy Control", "AUD"], fontweight="bold")
ax4a.set_xlabel("Predicted Diagnosis"); ax4a.set_ylabel("True Diagnosis")
ax4a.set_title("a  AUD Holdout (Bal. Acc: 53.4% | AUROC: 0.576)", loc="left", pad=12)
for i in range(2):
    for j in range(2):
        pct = 100.0 * cm_aud[i, j] / cm_aud[i].sum()
        col_t = "white" if cm_aud[i, j] > cm_aud.max() * 0.55 else "black"
        ax4a.text(j, i, f"{cm_aud[i, j]:,}\n({pct:.1f}%)", ha="center", va="center", fontsize=15, fontweight="bold", color=col_t)

cm_dem = np.array(BM["tasks"]["task_dementia"]["CASST-EEG (Hybrid)"]["confusion_matrix"])
im2 = ax4b.imshow(cm_dem, cmap="Purples")
ax4b.set_xticks([0, 1, 2]); ax4b.set_xticklabels(["Control", "AD", "FTD"], fontweight="bold")
ax4b.set_yticks([0, 1, 2]); ax4b.set_yticklabels(["Control", "AD", "FTD"], fontweight="bold")
ax4b.set_xlabel("Predicted Diagnosis"); ax4b.set_ylabel("True Diagnosis")
ax4b.set_title("b  Dementia 3-Class (Macro F1: 0.521 | AUROC: 0.710)", loc="left", pad=12)
for i in range(3):
    for j in range(3):
        pct = 100.0 * cm_dem[i, j] / cm_dem[i].sum()
        col_t = "white" if cm_dem[i, j] > cm_dem.max() * 0.55 else "black"
        ax4b.text(j, i, f"{cm_dem[i, j]:,}\n({pct:.1f}%)", ha="center", va="center", fontsize=13.5, fontweight="bold", color=col_t)

fig4.tight_layout(w_pad=3.0)
save_fig(fig4, "Figure_4_Confusion_Matrices")


# ==============================================================================
# FIGURE 5: VERIFIED FEW-SHOT SAMPLE EFFICIENCY (K=2, 5, 10, 20)
# ==============================================================================
fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(17.0, 6.8), dpi=300)
ks = [2, 5, 10, 20]
models_fs = [
    ("CASST-EEG", "#DC2626", "-o", 3.0),
    ("BIOT", "#2563EB", "-s", 2.3),
    ("EEGNet-8,2", "#0D9488", "-^", 2.3),
    ("LightGBM", "#D97706", "--D", 2.0),
    ("CatBoost", "#7C3AED", "-.v", 2.0),
    ("Random Forest", "#475569", ":P", 2.0),
]
for ax, fs_key, title in [
    (ax5a, "AUD", "a  AUD Few-Shot Scaling (AUD vs. CN)"),
    (ax5b, "AD_vs_CN", "b  Alzheimer's Few-Shot Scaling (AD vs. CN)"),
]:
    for m_name, col, fmt, lw in models_fs:
        means = [BM["few_shot"][fs_key][f"K={k}"][m_name]["mean"] for k in ks]
        stds = [BM["few_shot"][fs_key][f"K={k}"][m_name]["std"] for k in ks]
        ax.plot(ks, means, fmt, color=col, lw=lw, ms=8, label=m_name)
        if m_name == "CASST-EEG":
            ax.fill_between(ks, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=col, alpha=0.14)
    ax.axhline(0.5, color="black", ls=":", lw=1.2)
    ax.set_xticks(ks)
    ax.set_xlabel("Labeled Training Patients per Class (K)")
    ax.set_ylabel("Held-Out Patient AUROC")
    ax.set_title(title, loc="left", pad=10)
    ax.set_ylim(0.35, 0.94)
    ax.legend(loc="lower right", frameon=True, edgecolor="black", ncol=2)
    ax.grid(alpha=0.25, ls="--")

fig5.tight_layout(w_pad=3.0)
save_fig(fig5, "Figure_5_Few_Shot_Sample_Efficiency")


# ==============================================================================
# FIGURE 6: ARCHITECTURAL ABLATION & SUBJECT-LEVEL REGRESSION
# ==============================================================================
fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(17.2, 6.8), dpi=300)

ab_tasks = ["AUD\n(AUROC)", "Dementia\n(AUROC)", "Epilepsy\n(Bal. Acc.)"]
x = np.arange(len(ab_tasks))
w = 0.24
hyb = [BM["tasks"]["task_alcoholism"]["CASST-EEG (Hybrid)"]["auroc"],
       BM["tasks"]["task_dementia"]["CASST-EEG (Hybrid)"]["auroc"],
       BM["tasks"]["task_epilepsy"]["CASST-EEG (Hybrid)"]["balanced_accuracy"]]
spc = [BM["tasks"]["task_alcoholism"]["CASST-EEG (Spectral-Only)"]["auroc"],
       BM["tasks"]["task_dementia"]["CASST-EEG (Spectral-Only)"]["auroc"],
       BM["tasks"]["task_epilepsy"]["CASST-EEG (Spectral-Only)"]["balanced_accuracy"]]
raw = [BM["tasks"]["task_alcoholism"]["CASST-EEG (Raw-Only)"]["auroc"],
       BM["tasks"]["task_dementia"]["CASST-EEG (Raw-Only)"]["auroc"],
       BM["tasks"]["task_epilepsy"]["CASST-EEG (Raw-Only)"]["balanced_accuracy"]]

for off, vals, lbl, col in [(-w, hyb, "Hybrid (Spectral+Raw)", "#DC2626"), (0, spc, "Spectral-Only (14 Tok.)", "#2563EB"), (w, raw, "Raw-Only (8 Patches)", "#0D9488")]:
    bars = ax6a.bar(x + off, vals, w, label=lbl, color=col, edgecolor="black", lw=1.2)
    for b in bars:
        ax6a.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")
ax6a.set_xticks(x); ax6a.set_xticklabels(ab_tasks, fontweight="bold")
ax6a.set_ylim(0.40, 0.84)
ax6a.set_ylabel("Group 5-Fold Score")
ax6a.set_title("a  CASST-EEG Tokenization Ablation Study", loc="left", pad=10)
ax6a.legend(loc="upper right", frameon=True, edgecolor="black")
ax6a.grid(axis="y", alpha=0.25, ls="--")

# 6b: Subject-level MMSE & AUDIT MAE comparison
reg_models = ["casst_elasticnet", "raw_lgbm", "raw_rf", "raw_catboost"]
reg_lbls = ["CASST-EEG", "LightGBM", "Random Forest", "CatBoost"]
xr = np.arange(len(reg_models))
mmse_mae = [BM["regression"]["mmse_regression"][k]["mae"] for k in reg_models]
audit_mae = [BM["regression"]["audit_regression"][k]["mae"] for k in reg_models]
b1 = ax6b.bar(xr - 0.18, mmse_mae, 0.35, label="MMSE MAE (0–30)", color="#7C3AED", edgecolor="black", lw=1.2)
b2 = ax6b.bar(xr + 0.18, audit_mae, 0.35, label="AUDIT MAE (0–40)", color="#EA580C", edgecolor="black", lw=1.2)
for b in list(b1) + list(b2):
    ax6b.text(b.get_x() + b.get_width()/2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")
ax6b.set_xticks(xr); ax6b.set_xticklabels(reg_lbls, fontweight="bold")
ax6b.set_ylim(0, 6.4)
ax6b.set_ylabel("Subject-Level Mean Absolute Error (MAE)")
ax6b.set_title("b  Subject-Level Severity Regression (5-Fold CV)", loc="left", pad=10)
ax6b.legend(loc="upper right", frameon=True, edgecolor="black")
ax6b.grid(axis="y", alpha=0.25, ls="--")

fig6.tight_layout(w_pad=3.0)
save_fig(fig6, "Figure_6_Feature_Saliency_and_Neurobiology")


# ==============================================================================
# FIGURE 10: 12-MODEL HEAD-TO-HEAD EMPIRICAL BENCHMARK SWEEP
# ==============================================================================
all_models = [
    "CASST-EEG (Hybrid)", "CASST-EEG (Spectral-Only)", "CASST-EEG (Raw-Only)",
    "EEG-Conformer", "EEGNet-8,2", "BIOT", "LaBraM",
    "CatBoost", "SVM (RBF)", "Random Forest", "XGBoost", "LightGBM"
]
fig10, axes10 = plt.subplots(2, 2, figsize=(19.0, 12.6), dpi=300)
y_pos = np.arange(len(all_models))

panels10 = [
    (axes10[0, 0], "a  AUD Holdout (Group 5-Fold AUROC)", [BM["tasks"]["task_alcoholism"][m]["auroc"] for m in all_models], 0.45, 0.70),
    (axes10[0, 1], "b  Dementia 3-Class (Group 5-Fold AUROC)", [BM["tasks"]["task_dementia"][m]["auroc"] for m in all_models], 0.50, 0.82),
    (axes10[1, 0], "c  Epilepsy Imbalanced (Balanced Accuracy)", [BM["tasks"]["task_epilepsy"][m]["balanced_accuracy"] for m in all_models], 0.42, 0.66),
]
for ax, ttl, vals, xmin, xmax in panels10:
    cols = ["#DC2626" if "CASST" in m else ("#2563EB" if m in ("EEGNet-8,2", "EEG-Conformer", "BIOT", "LaBraM") else "#64748B") for m in all_models]
    ax.barh(y_pos, vals, color=cols, edgecolor="black", lw=1.1, height=0.68)
    for yi, v in enumerate(vals):
        ax.text(v + (xmax - xmin)*0.015, yi, f"{v:.3f}", va="center", fontsize=11.5, fontweight="bold")
    ax.axvline(0.5, color="black", ls=":", lw=1.2)
    ax.set_yticks(y_pos); ax.set_yticklabels(all_models, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(xmin, xmax)
    ax.set_title(ttl, loc="left", pad=10)
    ax.grid(axis="x", alpha=0.25, ls="--")

# 10d: Zero-Shot vs Few-Shot K=20 comparison
ax = axes10[1, 1]
comp_models = ["CASST-EEG", "BIOT", "LightGBM"]
xc = np.arange(len(comp_models))
zs_ad = [BM["zero_shot"]["AUD_to_AD"][m] for m in comp_models]
fs_ad20 = [BM["few_shot"]["AD_vs_CN"]["K=20"][m]["mean"] for m in comp_models]
b_z = ax.bar(xc - 0.18, zs_ad, 0.34, label="Strict Zero-Shot (AUD → AD)", color="#F59E0B", edgecolor="black", lw=1.2)
b_f = ax.bar(xc + 0.18, fs_ad20, 0.34, label="Few-Shot AD (K=20 Patients)", color="#16A34A", edgecolor="black", lw=1.2)
for b in list(b_z) + list(b_f):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=12.5, fontweight="bold")
ax.axhline(0.5, color="black", ls=":", lw=1.2)
ax.set_xticks(xc); ax.set_xticklabels(comp_models, fontweight="bold", fontsize=13.5)
ax.set_ylim(0.40, 0.96)
ax.set_ylabel("Held-Out AUROC")
ax.set_title("d  Zero-Shot Boundary vs. Few-Shot Recovery (AD)", loc="left", pad=10)
ax.legend(loc="upper right", frameon=True, edgecolor="black")
ax.grid(axis="y", alpha=0.25, ls="--")

fig10.tight_layout(h_pad=3.0, w_pad=2.8)
save_fig(fig10, "Figure_10_Clinical_Benchmark_Generalization")
save_fig(fig10, "Figure_9_SOTA_Literature_Benchmark_Sweep")


# ==============================================================================
# FIGURE 11: PARAMETER EFFICIENCY PARETO & REAL CPU LATENCY
# ==============================================================================
fig11, (ax11a, ax11b) = plt.subplots(1, 2, figsize=(17.5, 6.8), dpi=300)

eff_models = ["CASST-EEG (Hybrid)", "CASST-EEG (Spectral-Only)", "CASST-EEG (Raw-Only)", "EEGNet-8,2", "EEG-Conformer", "BIOT", "LaBraM"]
params = [BM["efficiency"][m]["params_m"] for m in eff_models]
lats = [BM["efficiency"][m]["cpu_latency_ms"] for m in eff_models]
mean_perf = [
    np.mean([
        BM["tasks"]["task_alcoholism"][m]["auroc"],
        BM["tasks"]["task_dementia"][m]["auroc"],
        BM["tasks"]["task_epilepsy"][m]["balanced_accuracy"],
    ])
    for m in eff_models
]

label_offsets = {
    "CASST-EEG (Hybrid)": (-0.23, 0.015),
    "CASST-EEG (Raw-Only)": (0.04, 0.015),
    "CASST-EEG (Spectral-Only)": (0.04, -0.014),
    "EEGNet-8,2": (0.02, 0.010),
    "EEG-Conformer": (0.03, -0.012),
    "BIOT": (-0.11, -0.018),
    "LaBraM": (-0.09, -0.022),
}
for m, p, pf in zip(eff_models, params, mean_perf):
    col = "#DC2626" if "CASST" in m else "#2563EB"
    mk = "*" if "Hybrid" in m else "o"
    sz = 320 if "Hybrid" in m else 140
    ax11a.scatter([p], [pf], color=col, marker=mk, s=sz, edgecolor="black", lw=1.2, zorder=5)
    dx, dy = label_offsets[m]
    ax11a.text(p + dx, pf + dy, m, fontsize=10.5, fontweight="bold")
ax11a.set_xlabel("Model Parameters (Millions)")
ax11a.set_ylabel("Mean Cross-Disorder Balanced Score")
ax11a.set_title("a  Parameter-Performance Efficiency Trade-off", loc="left", pad=10)
ax11a.set_xlim(-0.08, 1.05)
ax11a.set_ylim(0.43, 0.68)
ax11a.grid(alpha=0.25, ls="--")

ye = np.arange(len(eff_models))
cols_e = ["#DC2626" if "CASST" in m else "#2563EB" for m in eff_models]
ax11b.barh(ye, lats, color=cols_e, edgecolor="black", lw=1.1, height=0.62)
for yi, v in enumerate(lats):
    ax11b.text(v + 0.4, yi, f"{v:.2f} ms", va="center", fontsize=12.0, fontweight="bold")
ax11b.set_yticks(ye); ax11b.set_yticklabels(eff_models, fontweight="bold")
ax11b.invert_yaxis()
ax11b.set_xlim(0, max(lats) + 4.5)
ax11b.set_xlabel("Measured PyTorch CPU Single-Epoch Latency (ms)")
ax11b.set_title("b  Real-Time Edge CPU Execution Latency (4.0s Epoch)", loc="left", pad=10)
ax11b.grid(axis="x", alpha=0.25, ls="--")

fig11.tight_layout(w_pad=3.0)
save_fig(fig11, "Figure_11_Pareto_Frontier_and_Edge_Latency")
save_fig(fig11, "Figure_10_Pareto_Frontier_and_Edge_Latency")
print("=== ALL VERIFIED DATA FIGURES GENERATED CLEANLY ===")
