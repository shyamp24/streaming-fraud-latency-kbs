# When Does History Help? Verification Latency, Training Embargo Recency Loss, and Risk-Targeted Triage in E-Commerce Streaming Fraud Detection

Reproduction code, zero-leakage unit tests, and saved experimental outputs for the manuscript:
**"When Does History Help? Verification Latency, Training Embargo Recency Loss, and Risk-Targeted Triage in E-Commerce Streaming Fraud Detection"** (*Electronic Commerce Research and Applications*, Elsevier).

## Overview
This repository evaluates the effect of ground-truth verification delay ($D$) and positional lag ($k$) on longitudinal account features in streaming payment fraud detection using the IEEE-CIS benchmark (590,540 chronological transactions; 70% train, 10% validation, 20% test), alongside three-way training-set embargo controls, multi-model checks (XGBoost, LightGBM, CatBoost), Risk-Targeted Dual-Channel Triage (RT-DCT) with fast-channel cost grids, and a synthetic PaySim negative control.

## Environment & Package Versions
All experiments were run under:
- **Python:** `3.12.4`
- **Pinned packages (`requirements.txt`):** `numpy==1.26.4`, `pandas==2.1.4`, `scikit-learn==1.4.2`, `xgboost==2.1.0`, `lightgbm==4.4.0`, `catboost==1.2.7`, `scipy==1.11.4`, `matplotlib==3.7.5`, `joblib==1.3.2`

Install dependencies with:
```bash
pip install -r requirements.txt
```

## Repository Layout
```text
├── LICENSE                                  # MIT License
├── README.md
├── requirements.txt                         # Pinned package versions
├── code/
│   ├── cost_eval.py                         # 7-tier FP cost schedule & validation tau* tuning
│   ├── run_fine_grained_latency_sweep.py    # Table 1: Continuous delay sweep (0s to 30d, XGBoost)
│   ├── run_bootstrap_10k_unified.py         # Table 1: 10,000-replicate clustered bootstrap
│   ├── run_embargo_controls.py              # Table 2: 3-way training-set embargo & random-drop controls
│   ├── run_multimodel_393.py                # Table 3: LightGBM & CatBoost generalization
│   ├── run_risk_targeted_triage.py          # Tables 4 & 5: RT-DCT triage & $0-$10 fast-channel cost grid
│   ├── run_noisy_channel_sensitivity.py     # Table 4: Noisy/incomplete fast-channel sensitivity (70% resp, 5% noise)
│   ├── compute_holm_families.py             # Holm-Bonferroni adjustment across Families A-D
│   ├── run_paysim_latency_validation.py     # Appendix Table A.1: Synthetic PaySim negative control
│   ├── test_leakage_unit_test.py            # Zero-leakage assertion suite (Gate 1 & Gate 2)
│   ├── test_new_pipeline_leakage.py         # Leakage & determinism checks for embargo & RT-DCT scripts
│   ├── test_synthetic_boundary_builder.py   # Synthetic boundary verification
│   ├── run_unified_393_pipeline.py          # 393-feature baseline & anchor predictions
│   ├── run_clustered_bootstrap_1k.py        # 1,000-replicate bootstrap helper
│   ├── run_canonical_experiments.py         # Cost-schedule sensitivity & mixture delay checks
│   ├── run_constructive_features.py         # Label-free behavioral feature checks
│   ├── run_composite_account_check.py       # Composite account identifier check
│   ├── run_density_sweep_393.py             # Account linkability & density sweep
│   ├── run_label_propagation_diagnostics.py # Intra-burst metadata & behavioral profile
│   ├── regenerate_all_tables.py             # Canonical summary table regeneration
│   └── generate_manuscript_figures.py       # Figures 1-3 & intra-burst interval statistics
└── out/
    └── results/                             # Saved CSV, JSON, and log outputs for all tables
```

## Data Access & Prediction Caches
Raw datasets and intermediate prediction caches (`out/predictions/*.npz`) are excluded from git via `.gitignore`. Download the public benchmarks from Kaggle:
- **IEEE-CIS Fraud Detection:** https://www.kaggle.com/c/ieee-fraud-detection
- **PaySim Mobile Money (Appendix A):** https://www.kaggle.com/datasets/ealaxi/paysim1

Place the CSVs in `data/` or set environment variables before running:
```bash
export IEEE_CIS_TX_PATH="/path/to/train_transaction.csv"
export IEEE_CIS_ID_PATH="/path/to/train_identity.csv"
export PAYSIM_PATH="/path/to/PS_20174392719_1491204439457_log.csv"
```

Note on prediction files (`out/predictions/*.npz`): `code/run_bootstrap_10k_unified.py` reads `out/predictions/unified_393_test_predictions.npz` and `out/predictions/fine_grained_predictions.npz`, which are not stored in this repository. Running the full pipeline from raw CSVs takes several hours on a multi-core laptop. All saved outputs in `out/results/` can be inspected directly.

## Mapping: Manuscript Tables to Scripts & Result Files

| Manuscript Table / Section | Script | Saved Output File(s) in `out/results/` |
| :--- | :--- | :--- |
| **Zero-Leakage Unit Tests** | `code/test_synthetic_boundary_builder.py`, `code/test_leakage_unit_test.py`, `code/test_new_pipeline_leakage.py` | `synthetic_boundary_test.log`, `leakage_unit_test.log`, `step2_leakage_unit_test.log` |
| **Table 1 (Continuous Latency Decay, XGBoost)** | `code/run_fine_grained_latency_sweep.py`, `code/run_bootstrap_10k_unified.py` | `fine_grained_latency_summary_unified.csv`, `fine_grained_latency_bootstrap_10k_unified.csv` |
| **Table 2 (3-Way Embargo & Random-Drop Controls)** | `code/run_embargo_controls.py` | `embargo_controls_summary.csv`, `embargo_controls_results.csv`, `embargo_controls_bootstrap_10k.csv` |
| **Table 3 (LightGBM & CatBoost Generalization)** | `code/run_multimodel_393.py` | `multimodel_393_summary.csv`, `multimodel_393_results.csv`, `multimodel_393_bootstrap_10k.csv` |
| **Table 4 (RT-DCT Triage & Baselines)** | `code/run_risk_targeted_triage.py`, `code/run_noisy_channel_sensitivity.py` | `risk_targeted_triage_summary.csv`, `risk_targeted_triage_results.csv`, `risk_targeted_triage_bootstrap_10k.csv`, `noisy_channel_sensitivity_summary.csv`, `noisy_channel_sensitivity_bootstrap_10k.csv` |
| **Table 5 (Fast-Channel Cost Grid & Break-Even)** | `code/run_risk_targeted_triage.py` | `risk_targeted_triage_cost_grid.csv` |
| **Holm-Bonferroni Families A-D** | `code/compute_holm_families.py` | `holm_bonferroni_all_families.csv` |
| **Appendix Table A.1 (PaySim Negative Control)** | `code/run_paysim_latency_validation.py` | `paysim_latency_summary.csv`, `paysim_latency_results.csv`, `paysim_latency_bootstrap_1k.csv` |
| **Figures 1-3 & Burst Statistics** | `code/generate_manuscript_figures.py` | Figures and `card1` inter-burst statistics |

## Execution Order
Run all commands from the repository root:

```bash
# 1. Zero-leakage and pipeline determinism tests
python code/test_synthetic_boundary_builder.py
python code/test_leakage_unit_test.py
python code/test_new_pipeline_leakage.py

# 2. Baseline, continuous delay sweep, and 10k bootstrap (Table 1)
python code/run_unified_393_pipeline.py
python code/run_fine_grained_latency_sweep.py
python code/run_bootstrap_10k_unified.py

# 3. Three-way training-set embargo controls (Table 2)
python code/run_embargo_controls.py

# 4. Multi-model generalization across LightGBM and CatBoost (Table 3)
python code/run_multimodel_393.py

# 5. Risk-Targeted Dual-Channel Triage, noisy-channel check & cost grid (Tables 4 & 5)
python code/run_risk_targeted_triage.py
python code/run_noisy_channel_sensitivity.py

# 6. Holm-Bonferroni adjustment across experimental families A-D
python code/compute_holm_families.py

# 7. PaySim negative-control validation (Appendix Table A.1) & figures
python code/run_paysim_latency_validation.py
python code/generate_manuscript_figures.py
```

## License
Released under the [MIT License](LICENSE).
