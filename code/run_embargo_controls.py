#!/usr/bin/env python3
"""
Experiment 1 (Full Controlled Version): Training-Set Label Embargo & Recency Controls.

Evaluates 9 conditions across seeds 42, 43, 44 (27 XGBoost fits on IEEE-CIS 393-feature pipeline):
  1. No-Fraud-Hist (Full)             [100% of D_train = 413,378 rows]
  2. No-Fraud-Hist (7d Embargoed)     [94.8% of D_train = 391,716 rows, trailing 7d removed]
  3. No-Fraud-Hist (7d Random-Drop)   [94.8% of D_train = 391,716 rows, random subset per seed]
  4. D=7d (Embargoed)                 [94.8% of D_train = 391,716 rows, trailing 7d removed]
  5. D=7d (Random-Drop)               [94.8% of D_train = 391,716 rows, random subset per seed]
  6. No-Fraud-Hist (30d Embargoed)    [76.2% of D_train = 314,882 rows, trailing 30d removed]
  7. No-Fraud-Hist (30d Random-Drop)  [76.2% of D_train = 314,882 rows, random subset per seed]
  8. D=30d (Embargoed)                [76.2% of D_train = 314,882 rows, trailing 30d removed]
  9. D=30d (Random-Drop)              [76.2% of D_train = 314,882 rows, random subset per seed]

Saves:
  - out/predictions/embargo_controls_predictions.npz
  - out/predictions/embargo_random_drop_indices.npz
  - out/predictions/embargo_bootstrap_deltas_10k.npz
  - out/results/embargo_controls_results.csv
  - out/results/embargo_controls_summary.csv  (both per-seed mean AND ensemble Cost(p_bar, tau_bar))
  - out/results/embargo_controls_bootstrap_10k.csv
"""

import os
import sys
import gc
import time
import hashlib
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cost_eval import evaluate_all_metrics, tune_tau_validation, evaluate_cost

warnings.filterwarnings("ignore")

TRANSACTION_PATH = os.environ.get("IEEE_CIS_TX_PATH", "data/train_transaction.csv")

SEEDS = [42, 43, 44]
XGB_BASE = dict(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=10,
    eval_metric="logloss",
    enable_categorical=True,
    tree_method="hist",
    subsample=0.8,
    colsample_bytree=0.8,
)


def numeric_to_int_string(series):
    rounded = series.round()
    out = rounded.astype(object)
    mask = rounded.notna()
    out[mask] = rounded[mask].astype(np.int64).astype(str)
    out[~mask] = None
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    os.makedirs("out/results", exist_ok=True)
    os.makedirs("out/predictions", exist_ok=True)
    print("=" * 80)
    print("TRAINING-SET EMBARGO & RANDOM-DROP CONTROLS (IEEE-CIS 393 PIPELINE)")
    print("=" * 80)

    tx = pd.read_csv(TRANSACTION_PATH)
    assert len(tx) == 590540
    tx = tx.rename(columns={"TransactionAmt": "amount"}).drop(columns=["TransactionID"])

    num_cat = ["card1", "card2", "card3", "card5", "addr1", "addr2"]
    str_cat = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [
        f"M{i}" for i in range(1, 10)
    ]
    cat_cols = [c for c in str_cat + num_cat if c in tx.columns]
    for col in num_cat:
        tx[col] = numeric_to_int_string(tx[col])
    for col in cat_cols:
        tx[col] = tx[col].astype("category")

    tx["hour_of_day"] = ((tx["TransactionDT"] // 3600) % 24).astype("int32")
    tx["day_of_week_index"] = ((tx["TransactionDT"] // 86400) % 7).astype("int32")
    for col in tx.columns:
        if col not in cat_cols and tx[col].dtype == "float64":
            tx[col] = tx[col].astype("float32")
        elif col not in cat_cols and tx[col].dtype == "int64":
            tx[col] = tx[col].astype("int32")

    tx = tx.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    tx["account_id"] = tx["card1"].cat.codes.astype("int32")

    n_total = len(tx)
    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.80)

    Y = tx["isFraud"].astype("int8").values
    amounts = tx["amount"].values
    tx_dts = tx["TransactionDT"].values.astype("float64")
    acc_ids = tx["account_id"].values
    card1_te = tx["card1"].astype(str).values[val_end:]

    base_features = [
        c for c in tx.columns
        if c not in ("isFraud", "TransactionDT", "account_id") and not c.startswith("hist_")
    ]
    assert len(base_features) == 393

    # Precompute label-free longitudinal history (k=1)
    tmp = pd.DataFrame({"account_id": acc_ids, "amount": amounts, "TransactionDT": tx_dts})
    g = tmp.groupby("account_id", sort=False)
    tmp["_cnt"] = g.cumcount()
    tmp["_sum"] = g["amount"].cumsum().astype("float32")
    tmp["_max"] = g["amount"].cummax().astype("float32")
    tmp["_amt2"] = amounts.astype("float64") ** 2
    tmp["_sumsq"] = tmp.groupby("account_id", sort=False)["_amt2"].cumsum().astype("float64")
    first_dt = g["TransactionDT"].transform("first")
    account_age_days = ((tx_dts - first_dt) / 86400.0).astype("float32")

    hist_cnt = g["_cnt"].shift(1).fillna(0.0)
    hist_sum = g["_sum"].shift(1).fillna(0.0)
    hist_sumsq = g["_sumsq"].shift(1).fillna(0.0)
    hist_max = g["_max"].shift(1)
    dt_last = g["TransactionDT"].shift(1)
    amt_last = g["amount"].shift(1)
    mean = (hist_sum / hist_cnt.clip(lower=1)).fillna(0.0)
    n_c = hist_cnt.clip(lower=0)
    var = (hist_sumsq - n_c * mean.astype("float64") ** 2) / (n_c - 1).clip(lower=1)

    hf_base = pd.DataFrame(index=tx.index)
    hf_base["hist_tx_count"] = hist_cnt.astype("float32")
    hf_base["hist_amt_sum"] = hist_sum.astype("float32")
    hf_base["hist_amt_mean"] = mean.astype("float32")
    hf_base["hist_amt_std"] = pd.Series(
        np.where(n_c > 1, np.sqrt(var.clip(lower=0)), np.nan), index=tx.index
    ).astype("float32")
    hf_base["hist_amt_max"] = hist_max.astype("float32")
    hf_base["hist_amt_last"] = amt_last.astype("float32")
    hf_base["hist_time_since_last"] = (tx_dts - dt_last).astype("float32")
    hf_base["hist_account_age_days"] = account_age_days
    hf_base["hist_tx_per_day"] = (hf_base["hist_tx_count"] / (account_age_days + 1e-6)).astype("float32")

    account_frauds = {}
    for ac, dt, is_fr in zip(acc_ids, tx_dts, Y):
        if is_fr == 1:
            account_frauds.setdefault(ac, []).append(dt)
    account_frauds = {ac: np.array(v, dtype=np.float64) for ac, v in account_frauds.items()}

    acc_indices = {}
    for idx, ac in enumerate(acc_ids):
        acc_indices.setdefault(ac, []).append(idx)

    def build_delayed_X(delay_days):
        hf = hf_base.copy()
        if delay_days is None:
            hf["hist_fraud_count"] = np.float32(0.0)
            hf["hist_fraud_rate"] = np.float32(0.0)
            hf["hist_fraud_time_since"] = np.float32(np.nan)
        else:
            delay_sec = float(delay_days) * 86400.0
            fr_cnt_arr = np.zeros(n_total, dtype=np.float32)
            fr_time_arr = np.full(n_total, np.nan, dtype=np.float32)
            for ac, idxs in acc_indices.items():
                if ac not in account_frauds or len(idxs) <= 1:
                    continue
                fr_arr = account_frauds[ac]
                for pos in range(1, len(idxs)):
                    row_idx = idxs[pos]
                    eval_dt = tx_dts[row_idx]
                    effective_cutoff = min(eval_dt - delay_sec, tx_dts[idxs[pos - 1]])
                    n_fr = np.searchsorted(fr_arr, effective_cutoff, side="right")
                    fr_cnt_arr[row_idx] = float(n_fr)
                    if n_fr > 0:
                        fr_time_arr[row_idx] = float(eval_dt - fr_arr[n_fr - 1])
            hf["hist_fraud_count"] = fr_cnt_arr
            hf["hist_fraud_rate"] = (hf["hist_fraud_count"] / hf["hist_tx_count"].clip(lower=1)).astype("float32")
            hf["hist_fraud_time_since"] = fr_time_arr
        return pd.concat([tx[base_features], hf], axis=1)

    t_train_end = tx_dts[train_end - 1]
    y_tr_all = Y[:train_end]
    y_va = Y[train_end:val_end]
    y_te = Y[val_end:]
    amts_va = amounts[train_end:val_end]
    amts_te = amounts[val_end:]

    # Build deterministic embargo masks & per-seed random-drop indices
    emb_7_mask = tx_dts[:train_end] <= (t_train_end - 7.0 * 86400.0)
    emb_30_mask = tx_dts[:train_end] <= (t_train_end - 30.0 * 86400.0)
    n_keep_7 = int(emb_7_mask.sum())
    n_keep_30 = int(emb_30_mask.sum())

    rd_masks = {}
    rd_indices_save = {"emb_7_mask": emb_7_mask, "emb_30_mask": emb_30_mask}
    for s in SEEDS:
        rng_s = np.random.RandomState(1000 + s)
        idx_7 = np.sort(rng_s.choice(train_end, size=n_keep_7, replace=False))
        idx_30 = np.sort(rng_s.choice(train_end, size=n_keep_30, replace=False))
        m7 = np.zeros(train_end, dtype=bool)
        m7[idx_7] = True
        m30 = np.zeros(train_end, dtype=bool)
        m30[idx_30] = True
        rd_masks[(7, s)] = m7
        rd_masks[(30, s)] = m30
        rd_indices_save[f"rd_7_seed_{s}"] = idx_7
        rd_indices_save[f"rd_30_seed_{s}"] = idx_30

    np.savez_compressed("out/predictions/embargo_random_drop_indices.npz", **rd_indices_save)

    # Group by feature matrix (None, 7, 30) so each X_full is built once
    feature_groups = [
        (None, [
            ("No-Fraud-Hist (Full)", "full", 0),
            ("No-Fraud-Hist (7d Embargoed)", "embargo", 7),
            ("No-Fraud-Hist (7d Random-Drop)", "random_drop", 7),
            ("No-Fraud-Hist (30d Embargoed)", "embargo", 30),
            ("No-Fraud-Hist (30d Random-Drop)", "random_drop", 30),
        ]),
        (7, [
            ("D=7d (Embargoed)", "embargo", 7),
            ("D=7d (Random-Drop)", "random_drop", 7),
        ]),
        (30, [
            ("D=30d (Embargoed)", "embargo", 30),
            ("D=30d (Random-Drop)", "random_drop", 30),
        ]),
    ]

    results = []
    summary_rows = []
    pred_save = {
        "y_val": y_va,
        "y_test": y_te,
        "amounts_val": amts_va,
        "amounts_test": amts_te,
        "card1_test": card1_te,
    }
    avg_preds = {}
    avg_taus = {}

    for d_feat, cond_list in feature_groups:
        print(f"\nBuilding feature matrix for delay={d_feat}...")
        X_full = build_delayed_X(d_feat)
        X_va = X_full.iloc[train_end:val_end]
        X_te = X_full.iloc[val_end:]

        for label, mask_type, d_horizon in cond_list:
            print(f"\n--- Running {label} ---")
            seed_preds_te, seed_preds_va, seed_taus = [], [], []
            for s in SEEDS:
                if mask_type == "full":
                    tr_mask = np.ones(train_end, dtype=bool)
                elif mask_type == "embargo":
                    tr_mask = emb_7_mask if d_horizon == 7 else emb_30_mask
                else:
                    tr_mask = rd_masks[(d_horizon, s)]

                X_tr = X_full.iloc[:train_end].loc[tr_mask]
                y_tr = y_tr_all[tr_mask]
                clf = XGBClassifier(**dict(XGB_BASE, random_state=s))
                clf.fit(X_tr, y_tr)
                p_va = clf.predict_proba(X_va)[:, 1]
                p_te = clf.predict_proba(X_te)[:, 1]
                tau, _ = tune_tau_validation(y_va, p_va, amts_va)
                m = evaluate_all_metrics(y_te, p_te, amts_te, tau)
                results.append({
                    "condition": label,
                    "delay_days": -1 if d_feat is None else d_feat,
                    "mask_type": mask_type,
                    "horizon_days": d_horizon,
                    "train_rows": int(tr_mask.sum()),
                    "train_frauds": int(y_tr.sum()),
                    "seed": s,
                    **m,
                })
                seed_preds_te.append(p_te)
                seed_preds_va.append(p_va)
                seed_taus.append(tau)
                safe_key = label.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
                pred_save[f"{safe_key}_seed_{s}"] = p_te.astype(np.float32)
                pred_save[f"{safe_key}_tau_seed_{s}"] = np.float64(tau)
                print(f"  Seed {s} (rows={int(tr_mask.sum()):,}, frauds={int(y_tr.sum()):,}): "
                      f"AUC={m['roc_auc']:.4f}, PR={m['pr_auc']:.4f}, Cost=${m['total_cost']:,.0f}, tau*={tau:.4f}")

            p_bar = np.mean(seed_preds_te, axis=0)
            p_bar_va = np.mean(seed_preds_va, axis=0)
            tau_bar = float(np.mean(seed_taus))
            avg_preds[label] = p_bar
            avg_taus[label] = tau_bar

            safe_key = label.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
            pred_save[f"{safe_key}_ens_p_te"] = p_bar.astype(np.float32)
            pred_save[f"{safe_key}_ens_p_va"] = p_bar_va.astype(np.float32)
            pred_save[f"{safe_key}_ens_tau_bar"] = np.float64(tau_bar)

            # Compute BOTH estimators side-by-side
            cond_rows = [r for r in results[-3:]]
            _, _, ens_cost = evaluate_cost(y_te, p_bar, amts_te, tau_bar)
            ens_auc = float(roc_auc_score(y_te, p_bar))
            ens_pr = float(average_precision_score(y_te, p_bar))
            summary_rows.append({
                "condition": label,
                "train_rows": int(np.mean([r["train_rows"] for r in cond_rows])),
                "train_frauds_mean": float(np.mean([r["train_frauds"] for r in cond_rows])),
                "per_seed_auc_mean": float(np.mean([r["roc_auc"] for r in cond_rows])),
                "per_seed_auc_std": float(np.std([r["roc_auc"] for r in cond_rows], ddof=1)),
                "per_seed_pr_mean": float(np.mean([r["pr_auc"] for r in cond_rows])),
                "per_seed_cost_mean": float(np.mean([r["total_cost"] for r in cond_rows])),
                "per_seed_cost_std": float(np.std([r["total_cost"] for r in cond_rows], ddof=1)),
                "tau_bar": tau_bar,
                "tau_std": float(np.std(seed_taus, ddof=1)),
                "ensemble_auc": ens_auc,
                "ensemble_pr": ens_pr,
                "ensemble_cost": float(ens_cost),
            })

        del X_full, X_va, X_te
        gc.collect()

    np.savez_compressed("out/predictions/embargo_controls_predictions.npz", **pred_save)
    df_res = pd.DataFrame(results)
    df_sum = pd.DataFrame(summary_rows)
    df_res.to_csv("out/results/embargo_controls_results.csv", index=False)
    df_sum.to_csv("out/results/embargo_controls_summary.csv", index=False)

    # Deterministic paired bootstrap (B=10,000) with B=20 sequential vs parallel check
    unique_cards = np.unique(card1_te)
    c_to_idx = {c: [] for c in unique_cards}
    for i, c in enumerate(card1_te):
        c_to_idx[c].append(i)
    c_idx_arr = [np.array(c_to_idx[c], dtype=np.int32) for c in unique_cards]
    n_clusters = len(unique_cards)

    # Pre-specified Family B comparisons (3-way comparisons explicit)
    comparisons = [
        ("No-Fraud-Hist (7d Embargoed)", "No-Fraud-Hist (Full)"),
        ("No-Fraud-Hist (7d Random-Drop)", "No-Fraud-Hist (Full)"),
        ("No-Fraud-Hist (7d Embargoed)", "No-Fraud-Hist (7d Random-Drop)"),
        ("D=7d (Embargoed)", "D=7d (Random-Drop)"),
        ("D=7d (Embargoed)", "No-Fraud-Hist (7d Embargoed)"),
        ("No-Fraud-Hist (30d Embargoed)", "No-Fraud-Hist (Full)"),
        ("No-Fraud-Hist (30d Random-Drop)", "No-Fraud-Hist (Full)"),
        ("No-Fraud-Hist (30d Embargoed)", "No-Fraud-Hist (30d Random-Drop)"),
        ("D=30d (Embargoed)", "D=30d (Random-Drop)"),
        ("D=30d (Embargoed)", "No-Fraud-Hist (30d Embargoed)"),
    ]

    def eval_replicate(b):
        rng_b = np.random.RandomState(2026 + b)
        chosen = rng_b.randint(0, n_clusters, size=n_clusters)
        idx = np.concatenate([c_idx_arr[j] for j in chosen])
        yb = y_te[idx]
        ab = amts_te[idx]
        # Precompute per-model metrics once per replicate
        aucs_m, prs_m, costs_m = {}, {}, {}
        for lbl in avg_preds:
            pb = avg_preds[lbl][idx]
            tb = avg_taus[lbl]
            aucs_m[lbl] = float(roc_auc_score(yb, pb))
            prs_m[lbl] = float(average_precision_score(yb, pb))
            _, _, costs_m[lbl] = evaluate_cost(yb, pb, ab, tb)
        out_auc = np.array([aucs_m[m1] - aucs_m[m2] for m1, m2 in comparisons], dtype=np.float64)
        out_pr = np.array([prs_m[m1] - prs_m[m2] for m1, m2 in comparisons], dtype=np.float64)
        out_cost = np.array([costs_m[m1] - costs_m[m2] for m1, m2 in comparisons], dtype=np.float64)
        return out_auc, out_pr, out_cost

    # B=20 sequential vs parallel equality verification
    print("\nVerifying B=20 sequential vs. joblib parallel paired bootstrap determinism...")
    seq20 = [eval_replicate(b) for b in range(20)]
    par20 = Parallel(n_jobs=-1)(delayed(eval_replicate)(b) for b in range(20))
    for b in range(20):
        for k in range(3):
            assert np.array_equal(seq20[b][k], par20[b][k]), f"Determinism check failed at b={b}, k={k}"
    print("[PASS] B=20 sequential vs. parallel bitwise identical across all 10 paired comparisons.")

    print("\nRunning full B=10,000 paired clustered bootstrap...")
    B = 10000
    all_reps = Parallel(n_jobs=-1, batch_size=50)(delayed(eval_replicate)(b) for b in range(B))
    d_aucs_mat = np.vstack([r[0] for r in all_reps])
    d_prs_mat = np.vstack([r[1] for r in all_reps])
    d_costs_mat = np.vstack([r[2] for r in all_reps])

    np.savez_compressed(
        "out/predictions/embargo_bootstrap_deltas_10k.npz",
        comparisons=np.array([f"{m1} vs {m2}" for m1, m2 in comparisons]),
        d_aucs=d_aucs_mat,
        d_prs=d_prs_mat,
        d_costs=d_costs_mat,
    )

    boot_rows = []
    ens_map = {r["condition"]: r for r in summary_rows}
    for ci, (m1, m2) in enumerate(comparisons):
        pt_auc = ens_map[m1]["ensemble_auc"] - ens_map[m2]["ensemble_auc"]
        pt_pr = ens_map[m1]["ensemble_pr"] - ens_map[m2]["ensemble_pr"]
        pt_cost = ens_map[m1]["ensemble_cost"] - ens_map[m2]["ensemble_cost"]
        da = d_aucs_mat[:, ci]
        dc = d_costs_mat[:, ci]
        p_auc = min(1.0, float(2.0 * min(np.mean(da <= 0), np.mean(da >= 0))))
        p_cost = min(1.0, float(2.0 * min(np.mean(dc <= 0), np.mean(dc >= 0))))
        boot_rows.append({
            "comparison": f"{m1} vs {m2}",
            "d_auc_pt": pt_auc,
            "d_auc_ci_low": float(np.percentile(da, 2.5)),
            "d_auc_ci_high": float(np.percentile(da, 97.5)),
            "p_val_auc": p_auc,
            "d_pr_pt": pt_pr,
            "d_cost_pt": pt_cost,
            "d_cost_ci_low": float(np.percentile(dc, 2.5)),
            "d_cost_ci_high": float(np.percentile(dc, 97.5)),
            "p_val_cost": p_cost,
            "per_seed_cost_diff": ens_map[m1]["per_seed_cost_mean"] - ens_map[m2]["per_seed_cost_mean"],
        })

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv("out/results/embargo_controls_bootstrap_10k.csv", index=False)

    # Save SHA256 checksums
    ckpt_files = [
        "out/predictions/embargo_controls_predictions.npz",
        "out/predictions/embargo_random_drop_indices.npz",
        "out/predictions/embargo_bootstrap_deltas_10k.npz",
    ]
    with open("out/predictions/checksums_embargo.sha256", "w") as f:
        for p in ckpt_files:
            f.write(f"{sha256_file(p)}  {p}\n")

    print("\n=== SIDE-BY-SIDE ESTIMATOR SUMMARY (PER-SEED MEAN vs ENSEMBLE) ===")
    print(df_sum[["condition", "train_rows", "per_seed_cost_mean", "per_seed_cost_std", "ensemble_cost", "ensemble_auc"]].to_string(index=False))
    print("\n=== 10K PAIRED BOOTSTRAP (ENSEMBLE ESTIMATOR) ===")
    print(df_boot.to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
