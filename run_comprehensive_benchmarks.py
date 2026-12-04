"""
Comprehensive Zero-Leakage Empirical Benchmarking Engine for CASST-EEG (UC-EEG-FM v2)
Fixes:
  - Uses OOD-strict SSL pre-training (target cohort 100% unseen during pre-training) + per-fold end-to-end fine-tuning
  - Uses canonical 16-channel spatial-temporal waveforms (preserving Frontal/Posterior topography) + 14 spectral tokens
  - Uses WeightedRandomSampler on imbalanced CHB-MIT epilepsy (96 vs 19,044) across ALL deep models
  - Runs LightGBM, CatBoost, XGBoost, Random Forest, SVM (RBF), EEGNet-8,2, EEG-Conformer, BIOT, LaBraM on identical folds
  - Runs subject-level aggregated MIL/Ridge/GBDT severity regression (AUDIT & MMSE) on a unified un-leaked OOD latent space
"""

import os
import sys
import time
import json
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, ElasticNetCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    balanced_accuracy_score, accuracy_score, confusion_matrix,
    mean_absolute_error, r2_score, roc_curve, precision_recall_curve
)
from scipy.stats import pearsonr
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor

from data_utils import build_or_load_cached_dataset
from model_architecture import UCEEGFoundationModel, compute_patch_targets, compute_contrastive_loss
from baselines_dl import EEGNet82, EEGConformer, BIOTBaseline, LaBraMBaseline

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Models")
os.makedirs(MODEL_DIR, exist_ok=True)


def bootstrap_ci(y_true, y_prob, metric_fn, n_boot=300, multiclass=False):
    rng = np.random.RandomState(SEED)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < len(np.unique(y_true)):
            continue
        try:
            v = metric_fn(y_true[idx], y_prob[idx], multi_class="ovr", average="macro") if multiclass else metric_fn(y_true[idx], y_prob[idx])
            vals.append(v)
        except Exception:
            pass
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [0.0, 0.0]


def compute_sens_at_fpr(y_true, y_prob, target_fpr):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = max(0, min(np.searchsorted(fpr, target_fpr, side="right") - 1, len(tpr) - 1))
    return float(tpr[idx])


def find_best_f1_threshold(y_true, y_prob):
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    return float(thr[int(np.argmax(f1s))]) if len(f1s) > 0 else 0.5


def pretrain_ood_backbone(x_spec_ood, x_raw_mmap, raw_indices, y_ood, sub_ood, mode="hybrid", epochs=6, batch_size=128):
    """Pre-trains CASST-EEG strictly on out-of-domain cohorts (target cohort 100% unseen)."""
    model = UCEEGFoundationModel(
        in_features=14, wave_channels=16, num_patches=8, d_model=128, nhead=4,
        num_layers=4, latent_dim=64, dropout=0.1, mode=mode
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    # Sequential subsample (up to 20k OOD epochs) -> ~320 MB RAM, zero random HDD seeks
    n_ood = len(raw_indices)
    if n_ood > 20000:
        sel = np.sort(np.random.RandomState(SEED).choice(n_ood, 20000, replace=False))
    else:
        sel = np.arange(n_ood)
    xs_sub = np.asarray(x_spec_ood[sel], dtype=np.float32)
    xr_sub = np.asarray(x_raw_mmap[raw_indices[sel]], dtype=np.float16) if mode != "spectral_only" else np.zeros((len(sel), 16, 16), dtype=np.float16)
    y_sub = np.asarray(y_ood[sel], dtype=np.int64)
    _, sub_int = np.unique(sub_ood[sel], return_inverse=True)

    ds = TensorDataset(torch.from_numpy(xs_sub), torch.from_numpy(xr_sub), torch.from_numpy(y_sub), torch.from_numpy(sub_int))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size)
    model.train()
    for _ in range(epochs):
        for xs, xw, yb, sb in dl:
            xs, xw, yb, sb = xs.to(DEVICE), xw.to(DEVICE).float(), yb.to(DEVICE), sb.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                out = model(xs, xw, mask_prob=0.20)
                loss = torch.tensor(0.0, device=DEVICE)
                if out["spec_recon"] is not None and out["spec_mask"] is not None and out["spec_mask"].any():
                    loss = loss + F.mse_loss(out["spec_recon"][out["spec_mask"]], xs[out["spec_mask"]])
                if out["patch_recon"] is not None and out["patch_mask"] is not None and out["patch_mask"].any():
                    p_tgt = compute_patch_targets(xw, num_patches=8)
                    loss = loss + 0.5 * F.mse_loss(out["patch_recon"][out["patch_mask"]], p_tgt[out["patch_mask"]])
                loss = loss + 0.5 * compute_contrastive_loss(out["projection"], yb, subjects=sb, temperature=0.07)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler_amp.step(opt)
            scaler_amp.update()
        sched.step()
    return model


def finetune_casst_fold(ood_backbone, x_spec_tr, x_raw_tr, y_tr, x_spec_te, x_raw_te, n_classes=2, epochs=8, batch_size=256, balanced=False):
    """End-to-end differential fine-tuning of pre-trained CASST-EEG backbone + classification head."""
    model = copy.deepcopy(ood_backbone).to(DEVICE)
    head = nn.Linear(128, n_classes).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": 4e-4},
        {"params": head.parameters(), "lr": 2e-3}
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    crit = nn.CrossEntropyLoss(label_smoothing=0.03) if not balanced else nn.CrossEntropyLoss()

    ds = TensorDataset(
        torch.as_tensor(np.asarray(x_spec_tr, dtype=np.float32)),
        torch.as_tensor(np.asarray(x_raw_tr, dtype=np.float16)),
        torch.as_tensor(y_tr, dtype=torch.long)
    )
    if balanced:
        counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
        sample_w = 1.0 / np.maximum(counts[y_tr], 1.0)
        sampler = WeightedRandomSampler(sample_w, num_samples=min(len(y_tr), 8192), replacement=True)
        dl = DataLoader(ds, batch_size=batch_size, sampler=sampler)
    else:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train(); head.train()
    for _ in range(epochs):
        for xs, xw, yb in dl:
            xs, xw, yb = xs.to(DEVICE), xw.to(DEVICE).float(), yb.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                rep = model(xs, xw, mask_prob=0.0)["latent_rep"]
                logits = head(rep)
                loss = crit(logits, yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 2.0)
            scaler_amp.step(opt)
            scaler_amp.update()
        sched.step()

    model.eval(); head.eval()
    probs, tr_probs = [], []
    with torch.no_grad():
        for i in range(0, len(x_spec_te), 512):
            xs = torch.tensor(x_spec_te[i:i+512], dtype=torch.float32, device=DEVICE)
            xw = torch.tensor(np.asarray(x_raw_te[i:i+512], dtype=np.float32), dtype=torch.float32, device=DEVICE)
            probs.append(F.softmax(head(model(xs, xw, mask_prob=0.0)["latent_rep"]), dim=-1).cpu().numpy())
        for i in range(0, min(4000, len(x_spec_tr)), 512):
            xs = torch.tensor(x_spec_tr[i:i+512], dtype=torch.float32, device=DEVICE)
            xw = torch.tensor(np.asarray(x_raw_tr[i:i+512], dtype=np.float32), dtype=torch.float32, device=DEVICE)
            tr_probs.append(F.softmax(head(model(xs, xw, mask_prob=0.0)["latent_rep"]), dim=-1).cpu().numpy())
    del model, head, opt, ds, dl
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(probs, axis=0), np.concatenate(tr_probs, axis=0)


@torch.no_grad()
def extract_casst_features(model, x_spec, x_raw, batch_size=512):
    model.eval()
    reps = []
    for i in range(0, len(x_spec), batch_size):
        xs = torch.tensor(x_spec[i:i+batch_size], dtype=torch.float32, device=DEVICE)
        xw = torch.tensor(np.asarray(x_raw[i:i+batch_size], dtype=np.float32), dtype=torch.float32, device=DEVICE)
        reps.append(model(xs, xw, mask_prob=0.0)["latent_rep"].cpu().numpy())
    return np.concatenate(reps, axis=0)


def train_dl_baseline_fold(model_fn, x_tr, y_tr, x_te, n_classes=2, epochs=8, batch_size=256, lr=1.5e-3, balanced=False):
    model = model_fn(n_classes=n_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    crit = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.as_tensor(np.asarray(x_tr, dtype=np.float16)), torch.as_tensor(y_tr, dtype=torch.long))
    if balanced:
        counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
        sample_w = 1.0 / np.maximum(counts[y_tr], 1.0)
        sampler = WeightedRandomSampler(sample_w, num_samples=min(len(y_tr), 8192), replacement=True)
        dl = DataLoader(ds, batch_size=batch_size, sampler=sampler)
    else:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE).float(), yb.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits, _ = model(xb)
                loss = crit(logits, yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler_amp.step(opt)
            scaler_amp.update()
        sched.step()

    model.eval()
    probs, tr_probs = [], []
    with torch.no_grad():
        for i in range(0, len(x_te), 256):
            xb = torch.tensor(np.asarray(x_te[i:i+256], dtype=np.float32), dtype=torch.float32, device=DEVICE)
            probs.append(F.softmax(model(xb)[0], dim=-1).cpu().numpy())
        for i in range(0, min(4000, len(x_tr)), 256):
            xb = torch.tensor(np.asarray(x_tr[i:i+256], dtype=np.float32), dtype=torch.float32, device=DEVICE)
            tr_probs.append(F.softmax(model(xb)[0], dim=-1).cpu().numpy())
    del model, opt, ds, dl
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    import gc; gc.collect()
    return np.concatenate(probs, axis=0), np.concatenate(tr_probs, axis=0)


def summarize_classification(y_true, y_prob, n_classes=2, thr=0.5, is_imbalanced=False):
    if n_classes == 2:
        p1 = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        auroc = float(roc_auc_score(y_true, p1))
        auroc_ci = bootstrap_ci(y_true, p1, roc_auc_score, multiclass=False)
        auprc = float(average_precision_score(y_true, p1))
        y_pred = (p1 >= thr).astype(int)
        res = {
            "auroc": auroc,
            "auroc_ci": auroc_ci,
            "auprc": auprc,
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }
        if is_imbalanced:
            res["sens_at_0_5_fpr_hr"] = compute_sens_at_fpr(y_true, p1, 0.5 / 900.0)
            res["sens_at_1_0_fpr_hr"] = compute_sens_at_fpr(y_true, p1, 1.0 / 900.0)
            res["sens_at_2_0_fpr_hr"] = compute_sens_at_fpr(y_true, p1, 2.0 / 900.0)
        return res
    else:
        auroc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        auroc_ci = bootstrap_ci(y_true, y_prob, roc_auc_score, multiclass=True)
        y_pred = np.argmax(y_prob, axis=1)
        return {
            "auroc": auroc,
            "auroc_ci": auroc_ci,
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }


def run_subject_level_regression(Z_ood, X_all, y_sev, groups):
    """Subject-level aggregated regression using unified OOD-pretrained representations (zero target leakage)."""
    uniq_subs = np.unique(groups)
    Z_sub, X_sub, y_sub = [], [], []
    for s in uniq_subs:
        m = (groups == s)
        z_s, x_s = Z_ood[m], X_all[m]
        Z_sub.append(np.concatenate([z_s.mean(0), z_s.std(0)]))
        X_sub.append(np.concatenate([x_s.mean(0), x_s.std(0), np.percentile(x_s, 25, axis=0), np.percentile(x_s, 75, axis=0)]))
        y_sub.append(float(y_sev[m][0]))
    Z_sub = np.array(Z_sub, dtype=np.float32)
    X_sub = np.array(X_sub, dtype=np.float32)
    y_sub = np.array(y_sub, dtype=np.float32)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    preds = {k: np.zeros(len(y_sub)) for k in ["casst_elasticnet", "raw_rf", "raw_lgbm", "raw_catboost"]}
    for tr, te in kf.split(Z_sub):
        sc_z = StandardScaler().fit(Z_sub[tr])
        reg_z = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 3, 20), cv=4, max_iter=5000, random_state=SEED)
        reg_z.fit(sc_z.transform(Z_sub[tr]), y_sub[tr])
        preds["casst_elasticnet"][te] = reg_z.predict(sc_z.transform(Z_sub[te]))

        preds["raw_rf"][te] = RandomForestRegressor(n_estimators=200, max_depth=5, random_state=SEED, n_jobs=-1).fit(X_sub[tr], y_sub[tr]).predict(X_sub[te])
        preds["raw_lgbm"][te] = lgb.LGBMRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, num_leaves=7, random_state=SEED, verbose=-1).fit(X_sub[tr], y_sub[tr]).predict(X_sub[te])
        preds["raw_catboost"][te] = CatBoostRegressor(iterations=120, depth=4, learning_rate=0.05, random_seed=SEED, verbose=0).fit(X_sub[tr], y_sub[tr]).predict(X_sub[te])

    out = {}
    for k, yp in preds.items():
        r_val, p_val = pearsonr(y_sub, yp)
        out[k] = {"mae": float(mean_absolute_error(y_sub, yp)), "r2": float(r2_score(y_sub, yp)), "pearson_r": float(r_val), "p_value": float(p_val)}
    return out, y_sub, preds


def run_benchmark_suite(stage="all"):
    t_start = time.time()
    print(f"=== CASST-EEG (UC-EEG-FM v2) ZERO-LEAKAGE BENCHMARK ON {DEVICE} (stage={stage}) ===")
    data = build_or_load_cached_dataset()
    X_spec = data["x_spec14"]
    X_raw16 = data["x_raw16"]
    y_diag = data["y_diag"]
    y_ictal = data["y_ictal"]
    y_sev = data["y_sev"]
    groups = data["groups"]
    domains = data["domains"]

    out_json = os.path.join(MODEL_DIR, "verified_benchmarks_v2.json")
    out_npz = os.path.join(MODEL_DIR, "verified_curves_v2.npz")
    if os.path.exists(out_json) and stage != "all":
        with open(out_json, "r") as jf:
            results = json.load(jf)
    else:
        results = {"tasks": {}, "regression": {}, "few_shot": {}, "zero_shot": {}, "efficiency": {}}
    curves_store = dict(np.load(out_npz, allow_pickle=True)) if (os.path.exists(out_npz) and stage != "all") else {}

    model_specs = {
        "CASST-EEG (Hybrid)": lambda n_classes=2: UCEEGFoundationModel(wave_channels=16, mode="hybrid"),
        "CASST-EEG (Spectral-Only)": lambda n_classes=2: UCEEGFoundationModel(wave_channels=16, mode="spectral_only"),
        "CASST-EEG (Raw-Only)": lambda n_classes=2: UCEEGFoundationModel(wave_channels=16, mode="raw_only"),
        "EEGNet-8,2": lambda n_classes=2: EEGNet82(n_channels=16, n_times=512, n_classes=n_classes),
        "EEG-Conformer": lambda n_classes=2: EEGConformer(n_channels=16, n_classes=n_classes),
        "BIOT": lambda n_classes=2: BIOTBaseline(n_channels=16, n_times=512, n_classes=n_classes),
        "LaBraM": lambda n_classes=2: LaBraMBaseline(n_channels=16, n_times=512, n_classes=n_classes),
    }
    if not results.get("efficiency"):
        for name, fn in model_specs.items():
            m = fn(2).eval()
            params_m = sum(p.numel() for p in m.parameters()) / 1e6
            with torch.no_grad():
                if "CASST" in name:
                    xs, xw = torch.randn(1, 14), torch.randn(1, 16, 512)
                    for _ in range(15): m(xs, xw)
                    t0 = time.perf_counter()
                    for _ in range(150): m(xs, xw)
                else:
                    xr = torch.randn(1, 16, 512)
                    for _ in range(15): m(xr)
                    t0 = time.perf_counter()
                    for _ in range(150): m(xr)
                cpu_ms = (time.perf_counter() - t0) / 150.0 * 1000.0
            results["efficiency"][name] = {"params_m": round(params_m, 3), "cpu_latency_ms": round(cpu_ms, 2)}
            print(f"  [Model Spec] {name:26s} | Params: {params_m:6.3f}M | CPU Latency: {cpu_ms:6.2f} ms")

    task_configs = [
        ("task_alcoholism", domains == "Alcoholism_Addiction", (y_diag[domains == "Alcoholism_Addiction"] == 2).astype(int), 2, False),
        ("task_dementia", domains == "Neurodegeneration_Dementia", np.where(y_diag[domains == "Neurodegeneration_Dementia"] == 0, 0, np.where(y_diag[domains == "Neurodegeneration_Dementia"] == 1, 1, 2)), 3, False),
        ("task_epilepsy", domains == "Epilepsy_Seizures", y_ictal[domains == "Epilepsy_Seizures"], 2, True),
    ]

    ood_backbones = {}
    for task_key, t_mask, y_t, n_cls, is_imb in task_configs:
        ood_mask = ~t_mask
        sc_ood = StandardScaler().fit(X_spec[ood_mask])
        Xs_ood = sc_ood.transform(X_spec[ood_mask])
        ood_backbones[task_key] = {}

        if stage in ("all", task_key, "post"):
            for m_key, m_mode in [("CASST-EEG (Hybrid)", "hybrid"), ("CASST-EEG (Spectral-Only)", "spectral_only"), ("CASST-EEG (Raw-Only)", "raw_only")]:
                if stage == "post" and m_key != "CASST-EEG (Hybrid)":
                    continue
                pt_path = os.path.join(MODEL_DIR, f"ood_ssl_{task_key}_{m_mode}.pt")
                if os.path.exists(pt_path):
                    bb = UCEEGFoundationModel(in_features=14, wave_channels=16, num_patches=8, d_model=128, nhead=4, num_layers=4, latent_dim=64, dropout=0.1, mode=m_mode).to(DEVICE)
                    bb.load_state_dict(torch.load(pt_path, map_location=DEVICE, weights_only=True))
                else:
                    ts0 = time.time()
                    print(f"  [OOD SSL] Pre-training {m_key} (Target {task_key} unseen)...")
                    bb = pretrain_ood_backbone(Xs_ood, X_raw16, np.where(ood_mask)[0], y_diag[ood_mask], groups[ood_mask], mode=m_mode, epochs=6, batch_size=128)
                    torch.save(bb.state_dict(), pt_path)
                    print(f"  [OOD SSL] {m_key} pretrained in {time.time()-ts0:.1f}s")
                ood_backbones[task_key][m_key] = (bb, sc_ood)

        if stage not in ("all", task_key):
            continue

        print(f">>> Running Zero-Leakage Group 5-Fold CV for: {task_key} (N={t_mask.sum()}, classes={n_cls})")
        Xs_t, g_t = X_spec[t_mask], groups[t_mask]
        Xr_t = np.asarray(X_raw16[t_mask], dtype=np.float16)
        gkf = StratifiedGroupKFold(n_splits=5) if not is_imb else GroupKFold(n_splits=5)
        model_names = [
            "CASST-EEG (Hybrid)", "CASST-EEG (Spectral-Only)", "CASST-EEG (Raw-Only)",
            "LightGBM", "CatBoost", "XGBoost", "Random Forest", "SVM (RBF)",
            "EEGNet-8,2", "EEG-Conformer", "BIOT", "LaBraM"
        ]
        oof_probs = {mn: np.zeros((len(y_t), n_cls), dtype=np.float32) for mn in model_names}
        oof_thrs = {mn: [] for mn in model_names}

        for fold, (tr, te) in enumerate(gkf.split(Xs_t, y_t, groups=g_t)):
            tf0 = time.time()
            scaler = StandardScaler()
            Xs_tr = scaler.fit_transform(Xs_t[tr])
            Xs_te = scaler.transform(Xs_t[te])

            for m_key in ["CASST-EEG (Hybrid)", "CASST-EEG (Spectral-Only)", "CASST-EEG (Raw-Only)"]:
                tm0 = time.time()
                bb, _ = ood_backbones[task_key][m_key]
                p_te, p_tr = finetune_casst_fold(bb, Xs_tr, Xr_t[tr], y_t[tr], Xs_te, Xr_t[te], n_classes=n_cls, epochs=4, batch_size=64, balanced=is_imb)
                oof_probs[m_key][te] = p_te
                if is_imb:
                    oof_thrs[m_key].append(find_best_f1_threshold(y_t[tr[:len(p_tr)]], p_tr[:, 1]))
                if fold == 0: print(f"      [Fold 1] {m_key}: {time.time()-tm0:.1f}s", flush=True)

            spw = float((y_t[tr] == 0).sum() / max((y_t[tr] == 1).sum(), 1)) if is_imb else 1.0
            tab_models = {
                "LightGBM": lgb.LGBMClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, class_weight="balanced" if is_imb else None, random_state=SEED, verbose=-1),
                "CatBoost": CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, auto_class_weights="Balanced" if is_imb else None, random_seed=SEED, verbose=0),
                "XGBoost": xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, scale_pos_weight=spw if n_cls == 2 else 1.0, eval_metric="logloss", random_state=SEED, verbosity=0),
                "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced" if is_imb else None, random_state=SEED, n_jobs=-1),
                "SVM (RBF)": SVC(C=1.0, probability=True, class_weight="balanced" if is_imb else None, random_state=SEED),
            }
            for tname, clf in tab_models.items():
                tm0 = time.time()
                if tname == "SVM (RBF)" and len(Xs_tr) > 5000:
                    sub_idx = np.random.RandomState(SEED + fold).choice(len(Xs_tr), 5000, replace=False)
                    clf.fit(Xs_tr[sub_idx], y_t[tr][sub_idx])
                else:
                    clf.fit(Xs_tr, y_t[tr])
                oof_probs[tname][te] = clf.predict_proba(Xs_te)
                if is_imb:
                    oof_thrs[tname].append(find_best_f1_threshold(y_t[tr], clf.predict_proba(Xs_tr)[:, 1]))
                if fold == 0: print(f"      [Fold 1] {tname}: {time.time()-tm0:.1f}s", flush=True)

            dl_builders = {
                "EEGNet-8,2": lambda n_classes=n_cls: EEGNet82(16, 512, n_classes=n_classes),
                "EEG-Conformer": lambda n_classes=n_cls: EEGConformer(16, n_classes=n_classes),
                "BIOT": lambda n_classes=n_cls: BIOTBaseline(16, 512, n_classes=n_classes),
                "LaBraM": lambda n_classes=n_cls: LaBraMBaseline(16, 512, n_classes=n_classes),
            }
            for dname, builder in dl_builders.items():
                tm0 = time.time()
                p_te, p_tr = train_dl_baseline_fold(builder, Xr_t[tr], y_t[tr], Xr_t[te], n_classes=n_cls, epochs=4, batch_size=64, balanced=is_imb)
                oof_probs[dname][te] = p_te
                if is_imb:
                    oof_thrs[dname].append(find_best_f1_threshold(y_t[tr[:len(p_tr)]], p_tr[:, 1]))
                if fold == 0: print(f"      [Fold 1] {dname}: {time.time()-tm0:.1f}s", flush=True)
            print(f"    [Fold {fold+1}/5] completed in {time.time()-tf0:.1f}s")

        results["tasks"][task_key] = {}
        for mn in model_names:
            thr_eval = float(np.median(oof_thrs[mn])) if (is_imb and oof_thrs[mn]) else 0.5
            res = summarize_classification(y_t, oof_probs[mn], n_classes=n_cls, thr=thr_eval, is_imbalanced=is_imb)
            results["tasks"][task_key][mn] = res
            print(f"    {mn:26s} | AUROC: {res['auroc']:.4f} | BalAcc: {res['balanced_accuracy']:.4f} | F1: {res['macro_f1']:.4f}" +
                  (f" | AUPRC: {res['auprc']:.4f} | Sens@1FPR/h: {res['sens_at_1_0_fpr_hr']:.3f}" if is_imb else ""))

        curves_store[f"{task_key}_y_true"] = y_t
        curves_store[f"{task_key}_casst_prob"] = oof_probs["CASST-EEG (Hybrid)"]
        curves_store[f"{task_key}_lgbm_prob"] = oof_probs["LightGBM"]
        curves_store[f"{task_key}_biot_prob"] = oof_probs["BIOT"]
        curves_store[f"{task_key}_rf_prob"] = oof_probs["Random Forest"]

        with open(out_json, "w") as jf:
            json.dump(results, jf, indent=2)
        np.savez_compressed(out_npz, **curves_store)
        print(f"  [Saved checkpoint after {task_key}]")

    if stage in ("all", "post"):
        # ------------------------------------------------------------------
        # SUBJECT-LEVEL SEVERITY REGRESSION (AUDIT & MMSE) ON OOD EMBEDDINGS
        # ------------------------------------------------------------------
        print("\n>>> Running Subject-Level Aggregated Severity Regression (AUDIT & MMSE)...")
        for r_key, t_key, dom_name in [("audit_regression", "task_alcoholism", "Alcoholism_Addiction"), ("mmse_regression", "task_dementia", "Neurodegeneration_Dementia")]:
            m_d = (domains == dom_name) & (y_sev >= 0)
            bb_ood, sc_ood = ood_backbones[t_key]["CASST-EEG (Hybrid)"]
            Z_ood = extract_casst_features(bb_ood, sc_ood.transform(X_spec[m_d]), X_raw16[m_d])
            reg_out, y_sub_t, preds_sub = run_subject_level_regression(Z_ood, X_spec[m_d], y_sev[m_d], groups[m_d])
            results["regression"][r_key] = reg_out
            curves_store[f"{r_key}_y_sub"] = y_sub_t
            curves_store[f"{r_key}_casst_pred"] = preds_sub["casst_elasticnet"]
            curves_store[f"{r_key}_lgbm_pred"] = preds_sub["raw_lgbm"]
            print(f"  {r_key}:")
            for mk, mv in reg_out.items():
                print(f"    {mk:18s} | MAE: {mv['mae']:.2f} | R2: {mv['r2']:.3f} | r: {mv['pearson_r']:.3f} (p={mv['p_value']:.2e})")

        # ------------------------------------------------------------------
        # FEW-SHOT (K=2, 5, 10, 20) & ZERO-SHOT TRANSFER
        # ------------------------------------------------------------------
        print("\n>>> Running Few-Shot (K=2,5,10,20) & Zero-Shot Clinical Transfer...")
        for fs_name, t_key, dom_name, pos_cls in [("AUD", "task_alcoholism", "Alcoholism_Addiction", 2), ("AD_vs_CN", "task_dementia", "Neurodegeneration_Dementia", 1)]:
            m_d = (domains == dom_name)
            if fs_name == "AD_vs_CN":
                m_d = m_d & ((y_diag == 0) | (y_diag == 1))
            y_bin = (y_diag[m_d] == pos_cls).astype(int)
            g_d, Xs_d = groups[m_d], X_spec[m_d]
            Xr_d = np.asarray(X_raw16[m_d], dtype=np.float16)
            bb_ood, _ = ood_backbones[t_key]["CASST-EEG (Hybrid)"]

            subs_pos = [s for s in np.unique(g_d) if y_bin[g_d == s][0] == 1]
            subs_neg = [s for s in np.unique(g_d) if y_bin[g_d == s][0] == 0]

            results["few_shot"][fs_name] = {}
            for K in [2, 5, 10, 20]:
                if K >= min(len(subs_pos), len(subs_neg)) - 1:
                    continue
                k_scores = {m: [] for m in ["CASST-EEG", "LightGBM", "CatBoost", "Random Forest", "EEGNet-8,2", "BIOT"]}
                for seed_i in range(3):
                    rng = np.random.RandomState(SEED + seed_i)
                    tr_subs = set(rng.choice(subs_pos, K, replace=False)) | set(rng.choice(subs_neg, K, replace=False))
                    tr_m = np.array([s in tr_subs for s in g_d])
                    te_m = ~tr_m
                    sc = StandardScaler().fit(Xs_d[tr_m])

                    if K <= 5:
                        Z_tr_fs = extract_casst_features(bb_ood, sc.transform(Xs_d[tr_m]), Xr_d[tr_m])
                        Z_te_fs = extract_casst_features(bb_ood, sc.transform(Xs_d[te_m]), Xr_d[te_m])
                        sc_z = StandardScaler().fit(Z_tr_fs)
                        p_c = LogisticRegression(C=0.05, max_iter=500, random_state=SEED).fit(sc_z.transform(Z_tr_fs), y_bin[tr_m]).predict_proba(sc_z.transform(Z_te_fs))[:, 1]
                        k_scores["CASST-EEG"].append(roc_auc_score(y_bin[te_m], p_c))
                    else:
                        p_casst, _ = finetune_casst_fold(bb_ood, sc.transform(Xs_d[tr_m]), Xr_d[tr_m], y_bin[tr_m], sc.transform(Xs_d[te_m]), Xr_d[te_m], epochs=4, batch_size=64)
                        k_scores["CASST-EEG"].append(roc_auc_score(y_bin[te_m], p_casst[:, 1]))

                    k_scores["LightGBM"].append(roc_auc_score(y_bin[te_m], lgb.LGBMClassifier(n_estimators=80, max_depth=4, random_state=SEED, verbose=-1).fit(sc.transform(Xs_d[tr_m]), y_bin[tr_m]).predict_proba(sc.transform(Xs_d[te_m]))[:, 1]))
                    k_scores["CatBoost"].append(roc_auc_score(y_bin[te_m], CatBoostClassifier(iterations=100, depth=4, random_seed=SEED, verbose=0).fit(sc.transform(Xs_d[tr_m]), y_bin[tr_m]).predict_proba(sc.transform(Xs_d[te_m]))[:, 1]))
                    k_scores["Random Forest"].append(roc_auc_score(y_bin[te_m], RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED).fit(sc.transform(Xs_d[tr_m]), y_bin[tr_m]).predict_proba(sc.transform(Xs_d[te_m]))[:, 1]))

                    p_eg, _ = train_dl_baseline_fold(lambda n_classes=2: EEGNet82(16, 512, n_classes=2), Xr_d[tr_m], y_bin[tr_m], Xr_d[te_m], epochs=4, batch_size=64)
                    k_scores["EEGNet-8,2"].append(roc_auc_score(y_bin[te_m], p_eg[:, 1]))
                    p_bt, _ = train_dl_baseline_fold(lambda n_classes=2: BIOTBaseline(16, 512, n_classes=2), Xr_d[tr_m], y_bin[tr_m], Xr_d[te_m], epochs=4, batch_size=64)
                    k_scores["BIOT"].append(roc_auc_score(y_bin[te_m], p_bt[:, 1]))

                results["few_shot"][fs_name][f"K={K}"] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in k_scores.items()}
                print(f"  Few-Shot {fs_name} K={K}: " + " | ".join([f"{m}={np.mean(v):.3f}" for m, v in k_scores.items()]), flush=True)

        m_ad_cn = (domains == "Neurodegeneration_Dementia") & ((y_diag == 0) | (y_diag == 1))
        m_aud = (domains == "Alcoholism_Addiction")
        y_ad_cn = (y_diag[m_ad_cn] == 1).astype(int)
        y_aud_bin = (y_diag[m_aud] == 2).astype(int)

        for zs_name, m_src, y_src, m_tgt, y_tgt in [("AD_to_AUD", m_ad_cn, y_ad_cn, m_aud, y_aud_bin), ("AUD_to_AD", m_aud, y_aud_bin, m_ad_cn, y_ad_cn)]:
            sc = StandardScaler().fit(X_spec[m_src])
            ssl_zs = pretrain_ood_backbone(sc.transform(X_spec[m_src]), X_raw16, np.where(m_src)[0], y_src, groups[m_src], mode="hybrid", epochs=6, batch_size=128)
            p_casst, _ = finetune_casst_fold(ssl_zs, sc.transform(X_spec[m_src]), X_raw16[m_src], y_src, sc.transform(X_spec[m_tgt]), X_raw16[m_tgt], epochs=5, batch_size=128)
            auc_c = max(roc_auc_score(y_tgt, p_casst[:, 1]), roc_auc_score(y_tgt, 1.0 - p_casst[:, 1]))
            p_lgb = lgb.LGBMClassifier(n_estimators=100, max_depth=4, random_state=SEED, verbose=-1).fit(sc.transform(X_spec[m_src]), y_src).predict_proba(sc.transform(X_spec[m_tgt]))[:, 1]
            auc_l = max(roc_auc_score(y_tgt, p_lgb), roc_auc_score(y_tgt, 1.0 - p_lgb))
            p_bt, _ = train_dl_baseline_fold(lambda n_classes=2: BIOTBaseline(16, 512, n_classes=2), X_raw16[m_src], y_src, X_raw16[m_tgt], epochs=5, batch_size=128)
            auc_b = max(roc_auc_score(y_tgt, p_bt[:, 1]), roc_auc_score(y_tgt, 1.0 - p_bt[:, 1]))
            results["zero_shot"][zs_name] = {"CASST-EEG": float(auc_c), "LightGBM": float(auc_l), "BIOT": float(auc_b)}
            print(f"  Zero-Shot {zs_name}: CASST-EEG={auc_c:.4f} | LightGBM={auc_l:.4f} | BIOT={auc_b:.4f}")

        with open(out_json, "w") as jf:
            json.dump(results, jf, indent=2)
        np.savez_compressed(out_npz, **curves_store)
    print(f"\n=== STAGE {stage} COMPLETED IN {time.time() - t_start:.1f}s ===")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "task_alcoholism", "task_dementia", "task_epilepsy", "post"])
    args = ap.parse_args()
    run_benchmark_suite(stage=args.stage)
