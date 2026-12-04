"""
Portable Dataset Loader & Multi-Scale Feature Extractor for CASST-EEG (UC-EEG-FM v2).
Reads standardized HDF5 cohorts from EEG_DATA_DIR (no hardcoded user drive paths)
and extracts:
  1. 14 channel-agnostic spectral-complexity biomarkers (11 existing + 1/f slope, spectral entropy, Hjorth mobility)
  2. 3-channel montage-invariant virtual raw waveforms (mean, spatial std, spatial RMS) @ 128 Hz (512 samples / 4.0s)
  3. Cohort-specific fixed-channel raw EEG tensors (for EEGNet, EEG-Conformer, BIOT, LaBraM baselines)
"""

import os
import glob
import h5py
import numpy as np
import pandas as pd
import scipy.signal

DIAGNOSIS_MAP = {
    'HealthyControl': 0,
    'AlzheimersDisease': 1,
    'AlcoholUseDisorder': 2,
    'FrontotemporalDementia': 3,
    'PediatricEpilepsy': 4
}

FEATURE_NAMES_14 = [
    "delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power",
    "delta_de", "theta_de", "alpha_de", "beta_de", "gamma_de",
    "slowing_ratio", "spectral_entropy", "aperiodic_slope", "hjorth_mobility"
]


def resolve_data_dir():
    env_dir = os.environ.get("EEG_DATA_DIR", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Processed_Features")
    if os.path.isdir(local_dir):
        return local_dir
    raise FileNotFoundError(
        "Processed_Features directory not found. Set EEG_DATA_DIR environment variable "
        "to the directory containing cohort HDF5 folders."
    )


def compute_extra_biomarkers_batch(epochs_256hz: np.ndarray, chunk_size: int = 64) -> np.ndarray:
    """
    Computes 3 channel-agnostic neurophysiological biomarkers per epoch from raw (N, C, 1024) @ 256 Hz
    in memory-safe chunks:
      - spectral_entropy: normalized Shannon entropy of Welch PSD (0.5-45 Hz)
      - aperiodic_slope: log-log PSD linear regression slope over 2-40 Hz (E/I balance proxy)
      - hjorth_mobility: sqrt(var(dx/dt) / var(x)) averaged across channels
    Returns shape (N, 3) float32.
    """
    outs = []
    for i in range(0, len(epochs_256hz), chunk_size):
        ep = epochs_256hz[i:i+chunk_size]
        freqs, psd = scipy.signal.welch(ep, fs=256.0, nperseg=256, axis=-1)
        mask_band = (freqs >= 0.5) & (freqs <= 45.0)
        psd_band = np.maximum(psd[..., mask_band], 1e-12)
        p_norm = psd_band / np.sum(psd_band, axis=-1, keepdims=True)
        spec_ent = -np.sum(p_norm * np.log2(p_norm), axis=-1) / np.log2(psd_band.shape[-1])
        spec_ent_mean = np.mean(spec_ent, axis=1)

        mask_ap = (freqs >= 2.0) & (freqs <= 40.0)
        log_f = np.log10(freqs[mask_ap])
        log_f_c = log_f - np.mean(log_f)
        denom = np.sum(log_f_c ** 2) + 1e-12
        log_psd = np.log10(np.maximum(psd[..., mask_ap], 1e-12))
        log_psd_mean_c = np.mean(log_psd, axis=1)
        slope = np.sum((log_psd_mean_c - np.mean(log_psd_mean_c, axis=-1, keepdims=True)) * log_f_c, axis=-1) / denom

        dx = np.diff(ep, axis=-1)
        var_x = np.var(ep, axis=-1) + 1e-12
        var_dx = np.var(dx, axis=-1)
        mobility = np.mean(np.sqrt(var_dx / var_x), axis=1)
        outs.append(np.stack([spec_ent_mean, slope, mobility], axis=-1).astype(np.float32))
    return np.concatenate(outs, axis=0)


def compute_virtual_waveforms_128hz(epochs_256hz: np.ndarray) -> np.ndarray:
    """
    Builds montage-invariant 3-channel raw temporal tensor (N, 3, 512) @ 128 Hz:
      ch0 = spatial mean waveform (CAR global field)
      ch1 = spatial cross-channel standard deviation envelope
      ch2 = spatial RMS temporal envelope
    Each channel is standardized per-epoch to prevent amplitude scale artifacts.
    """
    # Decimate 256 Hz -> 128 Hz cleanly via anti-aliased resample_poly / slice after 0.5-45 Hz BPF
    x_128 = epochs_256hz[:, :, ::2]  # already 0.5-45 Hz filtered; Nyquist at 128 Hz = 64 Hz
    ch_mean = np.mean(x_128, axis=1)
    ch_std = np.std(x_128, axis=1)
    ch_rms = np.sqrt(np.mean(x_128 ** 2, axis=1) + 1e-12)
    stack = np.stack([ch_mean, ch_std, ch_rms], axis=1).astype(np.float32)
    # Per-epoch, per-virtual-channel z-score
    mu = np.mean(stack, axis=-1, keepdims=True)
    sd = np.std(stack, axis=-1, keepdims=True) + 1e-6
    return ((stack - mu) / sd).astype(np.float16)


def compute_canonical_spatial_16ch(epochs_256hz: np.ndarray) -> np.ndarray:
    """
    Produces a fixed 16-channel 128 Hz representation (N, 16, 512) across heterogeneous
    19ch, 23ch, and 33-61ch recordings by deterministic spatial channel resampling/binning
    and per-epoch normalization so raw-EEG deep models (EEGNet, Conformer, BIOT, LaBraM)
    can also be evaluated uniformly across cohorts and in zero-shot cross-disorder tests.
    """
    x_128 = epochs_256hz[:, :, ::2]  # (N, C, 512)
    n, c, t = x_128.shape
    if c == 16:
        out = x_128
    elif c > 16:
        # Uniform spatial bin averaging into 16 canonical regions
        bins = np.array_split(np.arange(c), 16)
        out = np.stack([np.mean(x_128[:, b, :], axis=1) for b in bins], axis=1)
    else:
        # Pad by repeating channels cleanly if <16 (none in our cohorts: min is 19)
        idx = np.linspace(0, c - 1, 16).astype(int)
        out = x_128[:, idx, :]
    mu = np.mean(out, axis=-1, keepdims=True)
    sd = np.std(out, axis=-1, keepdims=True) + 1e-6
    return ((out - mu) / sd).astype(np.float16)


def build_or_load_cached_dataset(data_dir=None, meta_tsv_path=None, force_rebuild=False):
    import gc
    if data_dir is None:
        data_dir = resolve_data_dir()
    meta_cache = os.path.join(data_dir, "cached_casst_meta.npz")
    wave_cache = os.path.join(data_dir, "cached_wave3.npy")
    raw16_cache = os.path.join(data_dir, "cached_raw16.npy")
    if os.path.exists(meta_cache) and os.path.exists(wave_cache) and os.path.exists(raw16_cache) and not force_rebuild:
        print(f"Loading cached multi-scale dataset (memmap) from: {data_dir}")
        d = np.load(meta_cache, allow_pickle=True)
        out = {k: d[k] for k in d.files}
        out["x_wave3"] = np.load(wave_cache, mmap_mode="r")
        out["x_raw16"] = np.load(raw16_cache, mmap_mode="r")
        return out

    if meta_tsv_path is None:
        meta_tsv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "master_cohort_metadata.tsv")
    meta_df = pd.read_csv(meta_tsv_path, sep="\t")
    sub_to_sev = {}
    for _, row in meta_df.iterrows():
        if pd.notnull(row.get("severity_score", np.nan)):
            sub_to_sev[str(row["subject_id"])] = float(row["severity_score"])

    cohort_dirs = [
        ("openneuro_ds004504_dementia", "Neurodegeneration_Dementia"),
        ("openneuro_ds005907_alcohol", "Alcoholism_Addiction"),
        ("chbmit_epilepsy", "Epilepsy_Seizures")
    ]

    # Pass 1: count total epochs cleanly so we can allocate disk-backed memmaps (zero RAM spike)
    file_entries = []
    total_epochs = 0
    for folder, domain in cohort_dirs:
        dir_path = os.path.join(data_dir, folder)
        for fpath in sorted(glob.glob(os.path.join(dir_path, "*.h5"))):
            with h5py.File(fpath, "r") as h5f:
                n_ep = h5f["features_mean"].shape[0]
            file_entries.append((fpath, domain, n_ep))
            total_epochs += n_ep

    print(f"Extracting {total_epochs} epochs across {len(file_entries)} HDF5 files into disk-backed memmaps...")
    wave_mm = np.lib.format.open_memmap(wave_cache, mode="w+", dtype=np.float16, shape=(total_epochs, 3, 512))
    raw16_mm = np.lib.format.open_memmap(raw16_cache, mode="w+", dtype=np.float16, shape=(total_epochs, 16, 512))

    x_spec_list, y_diag_list, y_ictal_list, y_sev_list, grp_list, dom_list = [], [], [], [], [], []
    cursor = 0
    for fpath, domain, n_ep in file_entries:
        with h5py.File(fpath, "r") as h5f:
            feats11 = np.array(h5f["features_mean"], dtype=np.float32)
            epochs = np.array(h5f["epochs_data"], dtype=np.float32)
            extra3 = compute_extra_biomarkers_batch(epochs, chunk_size=32)
            feats14 = np.concatenate([feats11, extra3], axis=-1).astype(np.float32)

            wave_mm[cursor:cursor + n_ep] = compute_virtual_waveforms_128hz(epochs)
            raw16_mm[cursor:cursor + n_ep] = compute_canonical_spatial_16ch(epochs)
            cursor += n_ep

            sub_id = str(h5f.attrs["subject_id"])
            diag = str(h5f.attrs["diagnosis"])
            diag_lbl = DIAGNOSIS_MAP.get(diag, 0)
            ictal = np.array(h5f["labels_ictal"], dtype=np.int64) if "labels_ictal" in h5f else np.zeros(n_ep, dtype=np.int64)
            sev = sub_to_sev.get(sub_id, float(h5f.attrs.get("severity_score", -1.0)))

            x_spec_list.append(feats14)
            y_diag_list.append(np.full(n_ep, diag_lbl, dtype=np.int64))
            y_ictal_list.append(ictal)
            y_sev_list.append(np.full(n_ep, sev, dtype=np.float32))
            grp_list.append(np.full(n_ep, sub_id, dtype=object))
            dom_list.append(np.full(n_ep, domain, dtype=object))
            del epochs
        gc.collect()

    wave_mm.flush()
    raw16_mm.flush()
    del wave_mm, raw16_mm

    meta_out = {
        "x_spec14": np.concatenate(x_spec_list, axis=0),
        "y_diag": np.concatenate(y_diag_list, axis=0),
        "y_ictal": np.concatenate(y_ictal_list, axis=0),
        "y_sev": np.concatenate(y_sev_list, axis=0),
        "groups": np.concatenate(grp_list, axis=0),
        "domains": np.concatenate(dom_list, axis=0),
    }
    np.savez(meta_cache, **meta_out)
    meta_out["x_wave3"] = np.load(wave_cache, mmap_mode="r")
    meta_out["x_raw16"] = np.load(raw16_cache, mmap_mode="r")
    print(f"Cached {total_epochs} epochs cleanly into {data_dir}")
    return meta_out
