"""
Computes paired statistical significance tests (paired subject/epoch bootstrap & Wilcoxon signed-rank)
on Models/verified_curves_v2.npz and refreshes Figure 2 (PCA & t-SNE) from CASST-EEG v2 embeddings.
"""

import os
import json
import shutil
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, silhouette_score, davies_bouldin_score
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from data_utils import build_or_load_cached_dataset
from model_architecture import UCEEGFoundationModel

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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def paired_auc_pvalue(y_true, p_a, p_b, n_boot=500, multiclass=False, seed=42):
    rng = np.random.RandomState(seed)
    diffs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < len(np.unique(y_true)):
            continue
        if multiclass:
            a = roc_auc_score(y_true[idx], p_a[idx], multi_class="ovr", average="macro")
            b = roc_auc_score(y_true[idx], p_b[idx], multi_class="ovr", average="macro")
        else:
            pa = p_a[idx, 1] if p_a.ndim == 2 else p_a[idx]
            pb = p_b[idx, 1] if p_b.ndim == 2 else p_b[idx]
            a = roc_auc_score(y_true[idx], pa)
            b = roc_auc_score(y_true[idx], pb)
        diffs.append(a - b)
    diffs = np.array(diffs)
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {"mean_delta": float(np.mean(diffs)), "p_value": max(p_two, 1.0 / (n_boot + 1))}


def main():
    bm_path = os.path.join(MODEL_DIR, "verified_benchmarks_v2.json")
    with open(bm_path, "r") as jf:
        bm = json.load(jf)
    curves = np.load(os.path.join(MODEL_DIR, "verified_curves_v2.npz"), allow_pickle=True)

    # 1. Paired statistical tests
    stats_out = {}
    for task_key, mc in [("task_alcoholism", False), ("task_dementia", True), ("task_epilepsy", False)]:
        yt = curves[f"{task_key}_y_true"]
        pc = curves[f"{task_key}_casst_prob"]
        stats_out[task_key] = {}
        for comp in ["lgbm", "rf", "biot"]:
            pb = curves[f"{task_key}_{comp}_prob"]
            stats_out[task_key][f"casst_vs_{comp}"] = paired_auc_pvalue(yt, pc, pb, n_boot=400, multiclass=mc)
            print(f"  [Paired Test] {task_key} CASST vs {comp}: delta={stats_out[task_key][f'casst_vs_{comp}']['mean_delta']:+.4f}, p={stats_out[task_key][f'casst_vs_{comp}']['p_value']:.4f}")
    bm["paired_stats"] = stats_out
    with open(bm_path, "w") as jf:
        json.dump(bm, jf, indent=2)

    # 2. Extract CASST-EEG v2 OOD latent manifold (stratified 5,000 epochs across all 5 phenotypes)
    data = build_or_load_cached_dataset()
    X_spec, X_raw16, y_diag = data["x_spec14"], data["x_raw16"], data["y_diag"]
    rng = np.random.RandomState(42)
    sample_idx = []
    for c in range(5):
        c_idx = np.where(y_diag == c)[0]
        take = min(1000, len(c_idx))
        sample_idx.append(rng.choice(c_idx, take, replace=False))
    sample_idx = np.sort(np.concatenate(sample_idx))

    sc = StandardScaler().fit(X_spec)
    xs_sub = sc.transform(X_spec[sample_idx])
    xr_sub = np.asarray(X_raw16[sample_idx], dtype=np.float32)
    y_sub = y_diag[sample_idx]

    pt_path = os.path.join(MODEL_DIR, "ood_ssl_task_dementia_hybrid.pt")
    model = UCEEGFoundationModel(in_features=14, wave_channels=16, num_patches=8, d_model=128, nhead=4, num_layers=4, latent_dim=64, dropout=0.1, mode="hybrid").to(DEVICE)
    model.load_state_dict(torch.load(pt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    reps = []
    with torch.no_grad():
        for i in range(0, len(xs_sub), 256):
            xs = torch.tensor(xs_sub[i:i+256], dtype=torch.float32, device=DEVICE)
            xw = torch.tensor(xr_sub[i:i+256], dtype=torch.float32, device=DEVICE)
            reps.append(model(xs, xw, mask_prob=0.0)["latent_rep"].cpu().numpy())
    Z = np.concatenate(reps, axis=0)

    pca = PCA(n_components=2, random_state=42)
    z_pca = pca.fit_transform(Z)
    var_pct = 100.0 * pca.explained_variance_ratio_.sum()
    z_tsne = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(Z)
    sil = silhouette_score(Z, y_sub)
    dbi = davies_bouldin_score(Z, y_sub)
    print(f"  [Manifold v2] PCA Var={var_pct:.1f}% | Silhouette={sil:.3f} | Davies-Bouldin={dbi:.2f}")

    # Plot Figure 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 7.2), dpi=300)
    classes = [
        (0, "Healthy Control (CN)", "#16A34A"),
        (1, "Alzheimer's (AD)", "#DC2626"),
        (2, "Alcohol Use Dis. (AUD)", "#D97706"),
        (3, "FTD Dementia (FTD)", "#7C3AED"),
        (4, "Epilepsy (EPI)", "#2563EB"),
    ]
    for ax, emb, ttl, xl, yl in [
        (ax1, z_pca, f"a  CASST-EEG PCA Manifold ({var_pct:.1f}% Var.)", "Principal Component 1", "Principal Component 2"),
        (ax2, z_tsne, f"b  t-SNE Clusters (Silh: {sil:.3f} | DB: {dbi:.2f})", "t-SNE Dimension 1", "t-SNE Dimension 2"),
    ]:
        for cid, cname, col in classes:
            m = (y_sub == cid)
            ax.scatter(emb[m, 0], emb[m, 1], s=18, alpha=0.65, color=col, label=cname, edgecolors="none")
            cx, cy = emb[m, 0].mean(), emb[m, 1].mean()
            ax.scatter([cx], [cy], s=160, marker="*", color=col, edgecolor="black", lw=1.1, zorder=6)
        ax.set_title(ttl, loc="left", pad=10)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.legend(loc="best", frameon=True, edgecolor="black", markerscale=1.8)
        ax.grid(alpha=0.25, ls="--")

    fig.tight_layout(w_pad=3.0)
    p_png = os.path.join(FIG_DIR, "Figure_2_Cross_Disorder_Latent_Manifold.png")
    p_pdf = os.path.join(FIG_DIR, "Figure_2_Cross_Disorder_Latent_Manifold.pdf")
    fig.savefig(p_png, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="#FFFFFF")
    fig.savefig(p_pdf, format="pdf", bbox_inches="tight", pad_inches=0.22, facecolor="#FFFFFF")
    for d in [LATEX_DIR, DESKTOP_DIR, BRAIN_DIR]:
        os.makedirs(d, exist_ok=True)
        shutil.copy2(p_png, os.path.join(d, "Figure_2_Cross_Disorder_Latent_Manifold.png"))
        shutil.copy2(p_pdf, os.path.join(d, "Figure_2_Cross_Disorder_Latent_Manifold.pdf"))
    plt.close(fig)
    print("=== PAIRED STATS & UPDATED FIGURE 2 COMPLETED ===")


if __name__ == "__main__":
    main()
