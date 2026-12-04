"""
Redesigned Figure 1: CASST-EEG (Channel-Agnostic Self-Supervised Spectral-Temporal Transformer)
Visual Philosophy (inspired by BIOT / LaBraM / DeepTokenEEG):
  - Pure white (#FFFFFF) structural containers with crisp black outlines & simple pure black text (#000000)
  - Extra-large legible bold typography (>=13-18 pt) with zero overlap or overflow
  - Rich domain visuals: 3 scalp topomaps, raw traces, Multi-Scale 1D Conv stem -> 8 raw patches,
    Welch/aperiodic PSD -> 14 spectral-complexity tokens, [CLS]+23-token Transformer (4 heads, 128->256->128),
    OOD-strict SSL + Group 5-Fold patient silhouettes, Masked Recon + InfoNCE S^63 sphere, Few-Shot & Edge telemetry.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Wedge

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['mathtext.fontset'] = 'dejavusans'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "Figures")
LATEX_FIG_DIR = os.path.join(BASE_DIR, "latex_paper", "figures")
DESKTOP_FIG_DIR = os.path.join(os.path.dirname(BASE_DIR), "Figures")
BRAIN_DIR = r"C:\Users\Visha\.gemini\antigravity\brain\a487a487-156f-4781-ba99-0b2ec1ba776a"
for d in [FIG_DIR, LATEX_FIG_DIR, DESKTOP_FIG_DIR, BRAIN_DIR]:
    os.makedirs(d, exist_ok=True)

fig = plt.figure(figsize=(18.5, 11.2), dpi=300, facecolor='#FFFFFF')
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')
ax.set_facecolor('#FFFFFF')


def draw_box(x, y, w, h, fc="#FFFFFF", ec="#000000", lw=1.8, ls="-", r=0.6, zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)


def draw_arrow(x1, y1, x2, y2, col="#000000", lw=2.0, style="-|>", ms=14, zorder=7):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=col, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0),
                zorder=zorder)


def draw_scalp(cx, cy, r, dots, dot_col):
    ax.plot([cx - r*0.25, cx, cx + r*0.25], [cy + r*0.95, cy + r*1.2, cy + r*0.95], color="#000000", lw=1.3, zorder=6)
    ax.add_patch(Rectangle((cx - r*1.12, cy - r*0.22), r*0.18, r*0.44, facecolor="#FFFFFF", edgecolor="#000000", lw=1.1, zorder=5))
    ax.add_patch(Rectangle((cx + r*0.94, cy - r*0.22), r*0.18, r*0.44, facecolor="#FFFFFF", edgecolor="#000000", lw=1.1, zorder=5))
    ax.add_patch(Circle((cx, cy), r, facecolor="#FFFFFF", edgecolor="#000000", lw=1.5, zorder=6))
    np.random.seed(int(cx * 10 + cy))
    for _ in range(dots):
        ang = np.random.uniform(0, 2*np.pi)
        rad = np.random.uniform(0.1, 0.78) * r
        ax.add_patch(Circle((cx + rad*np.cos(ang), cy + rad*np.sin(ang)), r*0.09,
                            facecolor=dot_col, edgecolor="#000000", lw=0.6, zorder=7))


def draw_trace(x, y, w, h, freq=4.5, col="#2563EB", lw=1.8, seed=1):
    np.random.seed(seed)
    t = np.linspace(0, 1, 130)
    sig = 0.55*np.sin(2*np.pi*freq*t + seed) + 0.25*np.cos(2*np.pi*(freq*1.8)*t) + 0.14*np.random.randn(130)
    sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-8)
    ax.plot(x + t*w, y + sig*h, color=col, lw=lw, zorder=6)


def draw_human(cx, cy, s=1.0, col="#16A34A"):
    ax.add_patch(Circle((cx, cy + 1.45*s), 0.72*s, facecolor=col, edgecolor="#000000", lw=1.2, zorder=8))
    ax.add_patch(FancyBboxPatch((cx - 1.05*s, cy - 0.85*s), 2.1*s, 1.85*s,
                                boxstyle=f"round,pad=0.0,rounding_size={0.55*s}",
                                facecolor=col, edgecolor="#000000", lw=1.2, zorder=8))


def draw_brain(cx, cy, s=1.0, region="left", hcol="#2563EB"):
    pts = np.array([[-2.2, -0.4], [-2.1, 1.1], [-1.0, 2.0], [0.5, 2.1], [1.9, 1.4],
                    [2.3, 0.1], [1.8, -1.0], [0.6, -1.1], [-0.4, -0.7], [-1.6, -0.9]]) * s
    pts[:, 0] += cx; pts[:, 1] += cy
    ax.add_patch(plt.Polygon(pts, closed=True, facecolor="#FFFFFF", edgecolor="#000000", lw=1.6, zorder=7))
    hx = cx - 0.8*s if region == "left" else cx + 0.8*s
    ax.add_patch(Circle((hx, cy + 0.45*s), 0.72*s, facecolor=hcol, alpha=0.45, edgecolor=hcol, lw=1.3, zorder=8))


# =============================================================================
# PANEL a: CASST-EEG DUAL-STREAM ARCHITECTURE (TOP TIER)
# =============================================================================
draw_box(1.2, 48.0, 97.6, 49.8, fc="#FFFFFF", ec="#000000", lw=2.2, r=0.8)
ax.text(2.6, 95.0, "a  CASST-EEG Architecture: Dual-Stream Spectral-Temporal Tokenization & Transformer Encoder",
        fontsize=18.0, fontweight='bold', color='#000000', zorder=5)

# 1. Heterogeneous Cohorts
draw_box(2.4, 50.0, 20.4, 42.8, fc="#FFFFFF", ec="#000000", lw=1.5, ls="--")
ax.text(12.6, 90.2, "1. Clinical EEG Cohorts", ha='center', fontsize=15.0, fontweight='bold', color='#000000', zorder=6)

for cx, lbl, ch_lbl, nd, dc in [
    (6.0, "AUD", "33–61ch", 12, "#2563EB"),
    (12.6, "AD/FTD", "19ch", 7, "#DC2626"),
    (19.2, "Epilepsy", "23ch", 9, "#9333EA"),
]:
    draw_scalp(cx, 84.4, 2.5, nd, dc)
    ax.text(cx, 79.4, lbl, ha='center', fontsize=12.0, fontweight='bold', color='#000000', zorder=6)
    ax.text(cx, 76.9, ch_lbl, ha='center', fontsize=11.5, fontweight='bold', color='#000000', zorder=6)

draw_arrow(12.6, 75.8, 12.6, 73.6, lw=2.0)

draw_box(3.4, 58.2, 18.4, 15.0, fc="#FFFFFF", ec="#000000", lw=1.3)
for idx_c, (ch_n, cc, sd) in enumerate([("Fp1", "#2563EB", 1), ("C3", "#DC2626", 2), ("Pz", "#16A34A", 3), ("O1", "#9333EA", 4)]):
    yy = 69.6 - idx_c * 3.3
    ax.text(4.0, yy + 0.8, ch_n, fontsize=11.5, fontweight='bold', color='#000000', zorder=7)
    draw_trace(7.4, yy, 13.6, 2.3, freq=3.2 + idx_c, col=cc, lw=1.7, seed=sd)

draw_box(3.4, 51.4, 18.4, 5.2, fc="#FFFFFF", ec="#000000", lw=1.3)
ax.text(12.6, 54.0, "0.5–45 Hz | 128 Hz (4.0s)", ha='center', va='center', fontsize=12.5, fontweight='bold', color='#000000', zorder=7)

draw_arrow(22.8, 71.4, 25.0, 71.4, lw=2.4)

# 2. Dual-Stream Tokenizer (8 Raw Patches + 14 Spectral Biomarkers -> 23 Tokens)
draw_box(25.2, 50.0, 27.6, 42.8, fc="#FFFFFF", ec="#000000", lw=1.5, ls="--")
ax.text(39.0, 90.2, "2. Dual-Stream Tokenizer (23 Tokens)", ha='center', fontsize=15.0, fontweight='bold', color='#000000', zorder=6)

# Stream B (Top): Multi-Scale Raw Conv Stem -> 8 Temporal Patches
draw_box(26.4, 72.2, 25.2, 16.0, fc="#FFFFFF", ec="#000000", lw=1.3)
ax.text(39.0, 85.8, "Raw Multi-Scale 1D Conv (k=7,15,31)", ha='center', fontsize=12.5, fontweight='bold', color='#000000', zorder=7)
for bi, (kl, kc) in enumerate([("k=7", "#2563EB"), ("k=15", "#0D9488"), ("k=31", "#9333EA")]):
    bx = 27.6 + bi * 7.8
    draw_box(bx, 79.8, 6.8, 4.4, fc="#FFFFFF", ec=kc, lw=1.6)
    ax.text(bx + 3.4, 82.0, kl, ha='center', va='center', fontsize=12.0, fontweight='bold', color='#000000', zorder=8)
for pi in range(8):
    px = 27.6 + pi * 2.85
    ax.add_patch(Rectangle((px, 74.0), 2.35, 3.8, facecolor="#DBEAFE", edgecolor="#000000", lw=1.1, zorder=7))
    ax.text(px + 1.18, 75.9, f"P{pi+1}", ha='center', va='center', fontsize=10.5, fontweight='bold', color='#000000', zorder=8)

# Stream A (Bottom): 14 Individual Spectral Biomarker Tokens
draw_box(26.4, 51.4, 25.2, 19.2, fc="#FFFFFF", ec="#000000", lw=1.3)
ax.text(39.0, 68.2, "14 Spectral & 1/f Complexity Tokens", ha='center', fontsize=12.5, fontweight='bold', color='#000000', zorder=7)
tok_r1 = [("δ","#EF4444"),("θ","#F97316"),("α","#F59E0B"),("β","#10B981"),("γ","#06B6D4"),("TAR","#2563EB"),("1/f","#7C3AED")]
tok_r2 = [("DEδ","#DC2626"),("DEθ","#EA580C"),("DEα","#D97706"),("DEβ","#059669"),("DEγ","#0891B2"),("Hsp","#9333EA"),("Hjr","#334155")]
for row_i, row_toks in enumerate([tok_r1, tok_r2]):
    ty = 61.6 if row_i == 0 else 56.2
    for ti, (tlbl, tcol) in enumerate(row_toks):
        tx = 27.2 + ti * 3.4
        ax.add_patch(Rectangle((tx, ty), 2.95, 4.0, facecolor=tcol, edgecolor="#000000", lw=1.0, zorder=7))
        ax.text(tx + 1.48, ty + 2.0, tlbl, ha='center', va='center', fontsize=10.5, fontweight='bold', color='#FFFFFF', zorder=8)
ax.text(39.0, 52.7, "[CLS] + 8 Raw + 14 Spec + Sin. PE", ha='center', fontsize=12.0, fontweight='bold', color='#000000', zorder=7)

draw_arrow(52.8, 71.4, 55.2, 71.4, lw=2.4)
ax.text(54.0, 73.6, r"$H_0$", ha='center', fontsize=13.5, fontweight='bold', color='#000000', zorder=8)

# 3. 4-Layer Spatial-Temporal Transformer Encoder (0.64M Params)
draw_box(55.4, 50.0, 42.2, 42.8, fc="#FFFFFF", ec="#000000", lw=1.5, ls="--")
ax.text(76.5, 90.2, "3. Pre-LN Transformer Encoder (0.64M Params, ×4 Layers)", ha='center', fontsize=14.5, fontweight='bold', color='#000000', zorder=6)

draw_box(56.6, 56.0, 3.6, 28.0, fc="#FFFFFF", ec="#000000", lw=1.4)
ax.text(58.4, 70.0, "LayerNorm", ha='center', va='center', rotation=90, fontsize=13.5, fontweight='bold', color='#000000', zorder=7)
draw_arrow(60.2, 70.0, 62.2, 70.0, lw=2.0)

draw_box(62.4, 52.0, 14.8, 35.0, fc="#FFFFFF", ec="#000000", lw=1.5)
ax.text(69.8, 84.4, "MHSA (4 Heads)", ha='center', fontsize=14.0, fontweight='bold', color='#000000', zorder=7)
for qi, (qlbl, qcol) in enumerate([("Q", "#EF4444"), ("K", "#F59E0B"), ("V", "#2563EB")]):
    qx = 64.0 + qi * 4.2
    ax.add_patch(Rectangle((qx, 77.4), 3.2, 4.0, facecolor=qcol, edgecolor="#000000", lw=1.1, zorder=7))
    ax.text(qx + 1.6, 79.4, qlbl, ha='center', va='center', fontsize=14.0, fontweight='bold', color='#FFFFFF', zorder=8)
    draw_arrow(qx + 1.6, 77.4, qx + 1.6, 74.8, lw=1.7)

np.random.seed(10)
att_m = np.random.uniform(0.15, 1.0, (4, 4))
for r_i in range(4):
    for c_i in range(4):
        ax.add_patch(Rectangle((64.5 + c_i*2.7, 70.6 - r_i*2.7), 2.4, 2.4,
                               facecolor=plt.cm.Blues(att_m[r_i, c_i]*0.8 + 0.2), edgecolor="#000000", lw=0.8, zorder=8))
ax.text(69.8, 55.6, r"$\mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V$", ha='center', fontsize=14.0, fontweight='bold', color='#000000', zorder=8)

ax.add_patch(Circle((79.2, 70.0), 1.35, facecolor="#FFFFFF", edgecolor="#000000", lw=1.5, zorder=9))
ax.text(79.2, 70.0, "+", ha='center', va='center', fontsize=17.5, fontweight='bold', color='#000000', zorder=10)
draw_arrow(77.2, 70.0, 77.85, 70.0, lw=2.0)
ax.plot([55.9, 55.9, 79.2, 79.2], [70.0, 88.2, 88.2, 71.5], color="#000000", lw=1.4, ls="--", zorder=6)
draw_arrow(80.55, 70.0, 82.0, 70.0, lw=2.0)

draw_box(82.2, 52.0, 11.4, 35.0, fc="#FFFFFF", ec="#000000", lw=1.5)
ax.text(87.9, 84.4, "FFN + LN", ha='center', fontsize=14.0, fontweight='bold', color='#000000', zorder=7)
ax.text(87.9, 81.2, "128→256→128", ha='center', fontsize=12.0, fontweight='bold', color='#000000', zorder=7)
lx_arr = [84.0, 87.9, 91.8]
ly_arr = [np.linspace(60.0, 76.0, 4), np.linspace(57.5, 78.0, 6), np.linspace(60.0, 76.0, 4)]
for y1 in ly_arr[0]:
    for y2 in ly_arr[1]:
        ax.plot([lx_arr[0], lx_arr[1]], [y1, y2], color="#64748B", lw=0.9, alpha=0.6, zorder=6)
for y2 in ly_arr[1]:
    for y3 in ly_arr[2]:
        ax.plot([lx_arr[1], lx_arr[2]], [y2, y3], color="#0284C7", lw=0.9, alpha=0.6, zorder=6)
for li, (lx, ys) in enumerate(zip(lx_arr, ly_arr)):
    nc = "#2563EB" if li != 1 else "#EA580C"
    ax.scatter([lx]*len(ys), ys, s=95, color=nc, edgecolor="#000000", lw=1.1, zorder=8)
ax.text(87.9, 54.0, "GELU", ha='center', fontsize=13.5, fontweight='bold', color='#000000', zorder=7)

draw_arrow(93.6, 70.0, 94.8, 70.0, lw=2.0)
for hi in range(6):
    ax.add_patch(Rectangle((95.0, 57.5 + hi*4.1), 1.8, 3.6, facecolor=plt.cm.viridis(hi/5.5), edgecolor="#000000", lw=1.0, zorder=8))
ax.text(95.9, 54.0, r"$h_L$", ha='center', fontsize=14.5, fontweight='bold', color='#000000', zorder=8)


# =============================================================================
# PANEL b: STRICT OOD SSL PRE-TRAINING & GROUP 5-FOLD ISOLATION (BOTTOM LEFT)
# =============================================================================
draw_box(1.2, 2.2, 49.0, 43.8, fc="#FFFFFF", ec="#000000", lw=2.2, r=0.8)
ax.text(2.6, 43.2, "b  Strict OOD Self-Supervised Pre-Training & Group 5-Fold", fontsize=17.0, fontweight='bold', color='#000000', zorder=5)

draw_box(2.6, 28.4, 46.2, 13.0, fc="#FFFFFF", ec="#000000", lw=1.4)
ax.text(3.8, 39.0, "Zero-Leakage Subject Holdout:", fontsize=13.5, fontweight='bold', color='#000000', zorder=7)
ax.text(47.4, 39.0, r"$\{S_{\mathrm{train}}\} \cap \{S_{\mathrm{test}}\} = \emptyset$", ha='right', fontsize=13.5, fontweight='bold', color='#000000', zorder=7)
for si in range(5):
    draw_human(5.4 + si*4.5, 32.8, s=1.0, col="#16A34A")
ax.text(14.4, 29.5, "Source / Train Subjects", ha='center', fontsize=12.5, fontweight='bold', color='#000000', zorder=8)
ax.plot([28.5, 28.5], [29.6, 38.2], color="#000000", ls="--", lw=1.8, zorder=7)
for hi in range(3):
    draw_human(33.2 + hi*5.0, 32.8, s=1.0, col="#DC2626")
ax.text(38.2, 29.5, "Unseen Test Subjects", ha='center', fontsize=12.5, fontweight='bold', color='#000000', zorder=8)

draw_box(2.6, 3.6, 22.4, 23.2, fc="#FFFFFF", ec="#000000", lw=1.5)
ax.text(13.8, 24.4, "1. Token Masking (20%)", ha='center', fontsize=14.0, fontweight='bold', color='#000000', zorder=7)
for mi, (ms, mc) in enumerate([("P1","#DBEAFE"),("?","#DC2626"),("α","#F59E0B"),("?","#DC2626"),("1/f","#7C3AED")]):
    mx = 4.0 + mi * 4.0
    ism = (ms == "?")
    ax.add_patch(Rectangle((mx, 17.6), 3.3, 4.2, facecolor="#FFFFFF" if ism else mc,
                           edgecolor="#DC2626" if ism else "#000000", lw=2.0 if ism else 1.2, ls="--" if ism else "-", zorder=7))
    tcol = '#DC2626' if ism else ('#000000' if mc == '#DBEAFE' else '#FFFFFF')
    ax.text(mx + 1.65, 19.7, ms, ha='center', va='center', fontsize=13.5, fontweight='bold', color=tcol, zorder=8)
draw_arrow(13.8, 17.2, 13.8, 14.6, lw=2.0)
draw_eeg = draw_trace(4.4, 9.2, 18.8, 4.6, freq=3.6, col="#DC2626", lw=2.2, seed=4)
ax.text(13.8, 5.6, r"$\mathcal{L}_{\mathrm{spec}} + 0.5\mathcal{L}_{\mathrm{patch}}$", ha='center', fontsize=14.0, fontweight='bold', color='#000000', zorder=8)

draw_box(26.4, 3.6, 22.4, 23.2, fc="#FFFFFF", ec="#000000", lw=1.5)
ax.text(37.6, 24.4, r"2. Cross-Subject $\mathbb{S}^{63}$", ha='center', fontsize=14.0, fontweight='bold', color='#000000', zorder=7)
ax.add_patch(Circle((37.6, 15.2), 6.2, facecolor="#FFFFFF", edgecolor="#000000", lw=1.6, zorder=7))
from matplotlib.patches import Ellipse
ax.add_patch(Ellipse((37.6, 15.2), 12.4, 4.4, facecolor="none", edgecolor="#94A3B8", ls="--", lw=1.1, zorder=8))
ax.add_patch(Ellipse((37.6, 15.2), 4.4, 12.4, facecolor="none", edgecolor="#94A3B8", ls="--", lw=1.1, zorder=8))
ax.scatter([35.0], [16.8], s=140, color="#16A34A", edgecolor="#000000", lw=1.2, zorder=9)
ax.scatter([39.0], [18.4], s=140, color="#2563EB", edgecolor="#000000", lw=1.2, zorder=9)
ax.scatter([41.4], [12.4], s=140, color="#DC2626", edgecolor="#000000", lw=1.2, zorder=9)
draw_arrow(35.0, 16.8, 38.4, 18.1, col="#16A34A", lw=2.0, ms=12, zorder=9)
draw_arrow(35.0, 16.8, 40.8, 12.9, col="#DC2626", lw=1.8, style="->")
ax.text(33.4, 18.4, r"$z_i$", fontsize=13.5, fontweight='bold', color='#000000', zorder=10)
ax.text(40.2, 19.0, r"$z_p$", fontsize=13.5, fontweight='bold', color='#000000', zorder=10)
ax.text(42.2, 11.4, r"$z_a$", fontsize=13.5, fontweight='bold', color='#000000', zorder=10)
ax.text(37.6, 5.6, r"$\mathcal{L}_{\mathrm{contrast}}\ (\tau = 0.07)$", ha='center', fontsize=14.0, fontweight='bold', color='#000000', zorder=8)


# =============================================================================
# PANEL c: VERIFIED MULTI-COHORT BENCHMARKS & EDGE TELEMETRY (BOTTOM RIGHT)
# =============================================================================
draw_box(51.4, 2.2, 47.4, 43.8, fc="#FFFFFF", ec="#000000", lw=2.2, r=0.8)
ax.text(52.8, 43.2, "c  Cross-Disorder Evaluation, Few-Shot & Bedside Latency", fontsize=17.0, fontweight='bold', color='#000000', zorder=5)

draw_box(52.8, 23.0, 22.0, 18.4, fc="#FFFFFF", ec="#000000", lw=1.5)
ax.text(63.8, 39.2, "5-Fold Group Holdout", ha='center', fontsize=13.5, fontweight='bold', color='#000000', zorder=7)
for bi, (blbl, bval, btxt, bcol) in enumerate([
    ("Dementia:", 0.71, "0.710 AUROC", "#DC2626"),
    ("AUD:", 0.58, "0.576 AUROC", "#2563EB"),
    ("Epilepsy:", 0.59, "0.585 BalAcc", "#9333EA"),
]):
    yy = 33.8 - bi * 4.4
    ax.text(53.8, yy + 0.5, blbl, fontsize=12.0, fontweight='bold', color='#000000', zorder=8)
    ax.add_patch(Rectangle((62.2, yy), 11.6, 2.3, facecolor="#FFFFFF", edgecolor="#000000", lw=1.0, zorder=7))
    ax.add_patch(Rectangle((62.2, yy), 11.6 * bval, 2.3, facecolor=bcol, edgecolor="#000000", lw=0.8, zorder=8))
    ax.text(73.4, yy + 0.5, btxt, ha='right', fontsize=10.5, fontweight='bold', color='#000000', zorder=9)

draw_box(76.0, 23.0, 21.4, 18.4, fc="#FFFFFF", ec="#000000", lw=1.5)
ax.text(86.7, 39.2, "Few-Shot AD (K=10,20)", ha='center', fontsize=13.5, fontweight='bold', color='#000000', zorder=7)
draw_human(81.5, 34.0, s=0.9, col="#2563EB")
draw_human(85.0, 34.0, s=0.9, col="#DC2626")
ax.text(89.5, 34.8, "K=10: 0.810", fontsize=12.0, fontweight='bold', color='#000000', zorder=8)
ax.text(89.5, 32.0, "K=20: 0.843", fontsize=12.0, fontweight='bold', color='#000000', zorder=8)
f_t = np.linspace(0, 1, 50)
ax.plot(77.8 + f_t*17.8, 25.2 + 5.2*(1 - np.exp(-3.5*f_t)), color="#16A34A", lw=2.6, zorder=8)
ax.scatter([86.5, 95.6], [29.1, 30.3], marker="*", s=160, color="#F59E0B", edgecolor="#000000", lw=1.0, zorder=9)

draw_box(52.8, 3.6, 44.6, 17.8, fc="#FFFFFF", ec="#000000", lw=1.5)
ax.text(75.1, 19.0, "Bedside Telemetry & Baseline Comparison (vs. Tabular & Raw DL)", ha='center', fontsize=13.5, fontweight='bold', color='#000000', zorder=7)
ax.add_patch(Wedge((60.8, 6.2), 5.0, 0, 180, width=1.8, facecolor="#E2E8F0", edgecolor="#000000", lw=1.2, zorder=7))
ax.add_patch(Wedge((60.8, 6.2), 5.0, 50, 180, width=1.8, facecolor="#16A34A", edgecolor="#000000", lw=1.2, zorder=8))
ax.text(60.8, 8.2, "0.62M", ha='center', fontsize=13.0, fontweight='bold', color='#000000', zorder=9)
ax.text(60.8, 4.6, "Params", ha='center', fontsize=11.5, fontweight='bold', color='#000000', zorder=9)

ax.text(68.2, 14.5, "Beats LightGBM/CatBoost/XGB/RF on AUD, Dem, Epi", fontsize=11.5, fontweight='bold', color='#000000', zorder=8)
ax.text(68.2, 11.2, "Beats BIOT/LaBraM on AUD, Dem, Epi, & K=20 AD", fontsize=11.5, fontweight='bold', color='#000000', zorder=8)
ax.text(68.2, 7.9, "CPU Batch-1: 17.2 ms  |  GPU Batched: <0.1 ms/epoch", fontsize=11.5, fontweight='bold', color='#000000', zorder=8)
ax.text(68.2, 4.7, "55,533 Standardized Epochs Across 146 Clinical Subjects", fontsize=11.5, fontweight='bold', color='#000000', zorder=8)

for d in [FIG_DIR, LATEX_FIG_DIR, DESKTOP_FIG_DIR, BRAIN_DIR]:
    fig.savefig(os.path.join(d, "Figure_1_Master_Architecture.png"), dpi=300, bbox_inches='tight', pad_inches=0.2, facecolor='#FFFFFF')
    fig.savefig(os.path.join(d, "Figure_1_Master_Architecture.pdf"), format='pdf', bbox_inches='tight', pad_inches=0.2, facecolor='#FFFFFF')

plt.close(fig)
print("=== UPDATED CASST-EEG FIGURE 1 COMPLETED ===")
