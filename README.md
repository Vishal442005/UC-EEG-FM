# CASST-EEG: Channel-Agnostic Self-Supervised Spectral-Temporal Transformer for Cross-Disorder Clinical EEG Transfer

Target Venues: *IEEE Journal of Biomedical and Health Informatics (IEEE JBHI)* & *Computers in Biology and Medicine (CBM)*  
Author: **Vishal Chandela** (Department of ECE, JNGEC Sundernagar)

## Architecture & Methodological Upgrades (`v2`)
- **Dual-Stream 23-Token Transformer (`model_architecture.py`):** Replaces single-vector pooling with `[CLS]` + **8 multi-scale 1D convolutional raw temporal patches** (`k=7, 15, 31`) + **14 individual spectral-complexity tokens** (Welch bandpowers, differential entropies, slowing ratio, spectral entropy, 1/f aperiodic slope, Hjorth mobility) in a `0.62M–0.64M` parameter Pre-LN Transformer.
- **Zero-Leakage OOD Pre-Training & Group 5-Fold CV (`run_comprehensive_benchmarks.py`):** Self-supervised pre-training (`20%` token masking + cross-subject InfoNCE on $\mathbb{S}^{63}$) executes strictly out-of-domain with target-cohort subjects 100% unseen, and downstream Z-score scaling + fine-tuning execute inside each Subject-Stratified Group 5-Fold split.
- **Head-to-Head Empirical Benchmarks (`Models/verified_benchmarks_v2.json`):** Evaluates all 12 models locally across identical splits: `CASST-EEG` (`Hybrid`, `Spectral-Only`, `Raw-Only`), 5 tabular ML models (`LightGBM`, `CatBoost`, `XGBoost`, `Random Forest`, `SVM-RBF`), and 4 raw-EEG deep models (`EEGNet-8,2`, `EEG-Conformer`, `BIOT`, `LaBraM`).
- **Imbalance-Aware Seizure & Subject Regression Metrics:** Reports `AUPRC`, `Balanced Accuracy`, `Sensitivity @ 0.5 / 1.0 / 2.0 FPR/hr` on CHB-MIT (`1:295` skew) and subject-level aggregated regression for MMSE and AUDIT.

## Portable Execution
```bash
export EEG_DATA_DIR="/path/to/Processed_Features"   # PowerShell: $env:EEG_DATA_DIR="E:\UC_EEG_Data\Processed_Features"
python run_comprehensive_benchmarks.py --stage all
python build_verified_data_figures_v2.py
python build_dual_submissions_v2.py
```

## Dual Submission Packages
- **IEEE JBHI:** `submission_ieee_jbhi/CASST_EEG_IEEE_JBHI_Manuscript.docx` & `casst_eeg_ieee_jbhi_submission.zip`
- **Computers in Biology and Medicine:** `submission_docx/UC_EEG_FM_Manuscript.docx` & `uc_eeg_fm_cbm_submission_docx.zip`
