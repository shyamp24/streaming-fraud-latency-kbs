#!/usr/bin/env python3
"""
Experiment 2 (Full Reproducible Version with .npz Export & Extended Fast-Channel Cost Grid):
Risk-Targeted Dual-Channel Triage (RT-DCT) & Mitigation Comparison.

Compares causal rapid-verification routing policies under a fixed rapid-confirmation
budget q in {0.10, 0.25, 0.50, 0.75} (D_fast = 1h = 3600s, D_slow = 30d = 2592000s):
  1. Random Triage (baseline random assignment)
  2. Amount-Prioritized Triage (route top-q% highest TransactionAmt, threshold from D_train)
  3. Uncertainty-Prioritized Triage (route top-q% closest to tau* under Stage-1 NFH score)
  4. Expected-Loss Risk-Targeted Triage (RT-DCT: route top-q% by p_NFH * amount)
Plus:
  5. Delay-Aware Sample Weighting (D=30d with exponential recency weighting on D_train)

Saves:
  - out/predictions/risk_targeted_triage_predictions.npz (all seed + ensemble predictions + masks)
  - out/predictions/risk_targeted_triage_deltas_10k.npz (full B=10,000 paired delta arrays)
  - out/predictions/checksums_triage.sha256
  - out/results/risk_targeted_triage_results.csv
  - out/results/risk_targeted_triage_summary.csv (both per-seed mean AND ensemble Cost(p_bar, tau_bar))
  - out/results/risk_targeted_triage_bootstrap_10k.csv
  - out/results/risk_targeted_triage_cost_grid.csv ($0 to $10 per verification + break-even 95% CI)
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
from sklearn.model_selection import StratifiedKFold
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

D_FAST = 3600.0
D_SLOW = 30.0 * 86400.0
Q_LEVELS = [0.10, 0.25, 0.50, 0.75]
FAST_COST_GRID = [0.0, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0]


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
    print("RISK-TARGETED DUAL-CHANNEL TRIAGE (RT-DCT) WITH .NPZ & COST GRID")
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

    # Precompute label-free longitudinal features (k=1)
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

    # Stage 1: Out-of-fold NFH risk scores on D_train + full-train NFH scores on D_val/D_test
    print("Computing Stage-1 No-Fraud-Hist routing scores (5-fold OOF on train)...")
    hf_nfh = hf_base.copy()
    hf_nfh["hist_fraud_count"] = np.float32(0.0)
    hf_nfh["hist_fraud_rate"] = np.float32(0.0)
    hf_nfh["hist_fraud_time_since"] = np.float32(np.nan)
    X_nfh = pd.concat([tx[base_features], hf_nfh], axis=1)

    nfh_scores = np.zeros(n_total, dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_tr_nfh = X_nfh.iloc[:train_end]
    y_tr = Y[:train_end]
    for fold, (tr_idx, oof_idx) in enumerate(skf.split(X_tr_nfh, y_tr)):
        clf_f = XGBClassifier(**dict(XGB_BASE, random_state=42 + fold))
        clf_f.fit(X_tr_nfh.iloc[tr_idx], y_tr[tr_idx])
        nfh_scores[oof_idx] = clf_f.predict_proba(X_tr_nfh.iloc[oof_idx])[:, 1]

    clf_nfh_full = XGBClassifier(**dict(XGB_BASE, random_state=42))
    clf_nfh_full.fit(X_tr_nfh, y_tr)
    nfh_scores[train_end:val_end] = clf_nfh_full.predict_proba(X_nfh.iloc[train_end:val_end])[:, 1]
    nfh_scores[val_end:] = clf_nfh_full.predict_proba(X_nfh.iloc[val_end:])[:, 1]

    y_va = Y[train_end:val_end]
    y_te = Y[val_end:]
    amts_va = amounts[train_end:val_end]
    amts_te = amounts[val_end:]
    tau_nfh, _ = tune_tau_validation(y_va, nfh_scores[train_end:val_end], amts_va)
    print(f"Stage-1 NFH Val tau*={tau_nfh:.4f}, Test AUC={roc_auc_score(y_te, nfh_scores[val_end:]):.4f}")

    acc_indices = {}
    for idx, ac in enumerate(acc_ids):
        acc_indices.setdefault(ac, []).append(idx)

    account_frauds_idx = {}
    for idx, (ac, is_fr) in enumerate(zip(acc_ids, Y)):
        if is_fr == 1:
            account_frauds_idx.setdefault(ac, []).append(idx)

    def build_mixture_X(fast_mask):
        fr_cnt_arr = np.zeros(n_total, dtype=np.float32)
        fr_time_arr = np.full(n_total, np.nan, dtype=np.float32)

        for ac, idxs in acc_indices.items():
            if ac not in account_frauds_idx or len(idxs) <= 1:
                continue
            fr_rows = account_frauds_idx[ac]
            fr_dts = tx_dts[fr_rows]
            fr_delays = np.where(fast_mask[fr_rows], D_FAST, D_SLOW)
            avail_dts = fr_dts + fr_delays

            for pos in range(1, len(idxs)):
                row_idx = idxs[pos]
                eval_dt = tx_dts[row_idx]
                pos_k_dt = tx_dts[idxs[pos - 1]]
                vis = (fr_dts <= pos_k_dt) & (avail_dts <= eval_dt)
                n_vis = int(np.sum(vis))
                fr_cnt_arr[row_idx] = float(n_vis)
                if n_vis > 0:
                    last_vis_dt = np.max(fr_dts[vis])
                    fr_time_arr[row_idx] = float(eval_dt - last_vis_dt)

        hf = hf_base.copy()
        hf["hist_fraud_count"] = fr_cnt_arr
        hf["hist_fraud_rate"] = (hf["hist_fraud_count"] / hf["hist_tx_count"].clip(lower=1)).astype("float32")
        hf["hist_fraud_time_since"] = fr_time_arr
        return pd.concat([tx[base_features], hf], axis=1)

    exp_loss_scores = nfh_scores * amounts
    uncert_scores = -np.abs(nfh_scores - tau_nfh)

    results = []
    summary_rows = []
    pred_save = {
        "y_val": y_va,
        "y_test": y_te,
        "amounts_val": amts_va,
        "amounts_test": amts_te,
        "card1_test": card1_te,
        "nfh_stage1_scores": nfh_scores.astype(np.float32),
    }
    avg_preds = {}
    avg_taus = {}
    n_fast_test_map = {}

    def run_condition(cond_name, X_full, sample_weight_tr=None, n_fast_te=0):
        X_tr = X_full.iloc[:train_end]
        X_va = X_full.iloc[train_end:val_end]
        X_te = X_full.iloc[val_end:]
        seed_preds, seed_taus = [], []
        safe_key = (
            cond_name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("=", "")
            .replace(".", "p")
        )
        for s in SEEDS:
            clf = XGBClassifier(**dict(XGB_BASE, random_state=s))
            clf.fit(X_tr, y_tr, sample_weight=sample_weight_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
            p_te = clf.predict_proba(X_te)[:, 1]
            tau, _ = tune_tau_validation(y_va, p_va, amts_va)
            m = evaluate_all_metrics(y_te, p_te, amts_te, tau)
            results.append({"condition": cond_name, "n_fast_test": n_fast_te, "seed": s, **m})
            seed_preds.append(p_te)
            seed_taus.append(tau)
            pred_save[f"{safe_key}_seed_{s}"] = p_te.astype(np.float32)
            pred_save[f"{safe_key}_tau_seed_{s}"] = np.float64(tau)

        p_bar = np.mean(seed_preds, axis=0)
        tau_bar = float(np.mean(seed_taus))
        avg_preds[cond_name] = p_bar
        avg_taus[cond_name] = tau_bar
        n_fast_test_map[cond_name] = int(n_fast_te)

        pred_save[f"{safe_key}_ens_p_te"] = p_bar.astype(np.float32)
        pred_save[f"{safe_key}_ens_tau_bar"] = np.float64(tau_bar)

        cond_rows = results[-3:]
        _, _, ens_cost = evaluate_cost(y_te, p_bar, amts_te, tau_bar)
        ens_auc = float(roc_auc_score(y_te, p_bar))
        ens_pr = float(average_precision_score(y_te, p_bar))
        summary_rows.append({
            "condition": cond_name,
            "n_fast_test": int(n_fast_te),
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
        print(
            f"  [{cond_name}] Per-seed Cost=${summary_rows[-1]['per_seed_cost_mean']:,.0f}, "
            f"Ensemble Cost=${ens_cost:,.0f}, Ensemble AUC={ens_auc:.4f}"
        )

    print("\n--- Running Anchor: No-Fraud-Hist ---")
    run_condition("No-Fraud-Hist", X_nfh, n_fast_te=0)

    print("\n--- Running Delay-Aware Sample Weighting (D=30d) ---")
    X_30d = build_mixture_X(np.zeros(n_total, dtype=bool))
    run_condition("D=30d (Standard)", X_30d, n_fast_te=0)
    t_tr_end = tx_dts[train_end - 1]
    age_days_tr = (t_tr_end - tx_dts[:train_end]) / 86400.0
    recency_w = np.exp(-age_days_tr / 60.0)
    recency_w = recency_w / np.mean(recency_w)
    run_condition("D=30d (Recency-Weighted)", X_30d, sample_weight_tr=recency_w, n_fast_te=0)
    del X_30d
    gc.collect()

    rng_triage = np.random.RandomState(42)
    rand_u = rng_triage.rand(n_total)

    for q in Q_LEVELS:
        print(f"\n=== Triage Budget q = {int(q*100)}% ===")
        amt_thr = np.quantile(amounts[:train_end], 1.0 - q)
        unc_thr = np.quantile(uncert_scores[:train_end], 1.0 - q)
        exp_thr = np.quantile(exp_loss_scores[:train_end], 1.0 - q)

        policies = [
            (f"Random (q={q:.2f})", rand_u < q),
            (f"Amount-Top (q={q:.2f})", amounts >= amt_thr),
            (f"Uncertainty-Top (q={q:.2f})", uncert_scores >= unc_thr),
            (f"RT-DCT Expected-Loss (q={q:.2f})", exp_loss_scores >= exp_thr),
        ]
        for pname, mask in policies:
            n_fast_te = int(mask[val_end:].sum())
            fast_frac_te = float(mask[val_end:].mean())
            fast_fraud_cov_te = float(mask[val_end:][y_te == 1].mean())
            safe_m = (
                pname.replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("=", "")
                .replace(".", "p")
            )
            pred_save[f"mask_te_{safe_m}"] = mask[val_end:]
            print(f"  Policy {pname}: test fast N={n_fast_te:,} ({fast_frac_te:.3f}), fraud capture={fast_fraud_cov_te:.3f}")
            X_mix = build_mixture_X(mask)
            run_condition(pname, X_mix, n_fast_te=n_fast_te)
            del X_mix
            gc.collect()

    np.savez_compressed("out/predictions/risk_targeted_triage_predictions.npz", **pred_save)
    df_res = pd.DataFrame(results)
    df_sum = pd.DataFrame(summary_rows)
    df_res.to_csv("out/results/risk_targeted_triage_results.csv", index=False)
    df_sum.to_csv("out/results/risk_targeted_triage_summary.csv", index=False)

    # Deterministic paired bootstrap (B=10,000) with B=20 equality check
    unique_cards = np.unique(card1_te)
    c_to_idx = {c: [] for c in unique_cards}
    for i, c in enumerate(card1_te):
        c_to_idx[c].append(i)
    c_idx_arr = [np.array(c_to_idx[c], dtype=np.int32) for c in unique_cards]
    n_clusters = len(unique_cards)

    comparisons = []
    for q in Q_LEVELS:
        comparisons.append((f"RT-DCT Expected-Loss (q={q:.2f})", f"Random (q={q:.2f})"))
        comparisons.append((f"RT-DCT Expected-Loss (q={q:.2f})", "No-Fraud-Hist"))
        comparisons.append((f"Amount-Top (q={q:.2f})", "No-Fraud-Hist"))
        comparisons.append((f"Uncertainty-Top (q={q:.2f})", "No-Fraud-Hist"))
    comparisons.append(("D=30d (Recency-Weighted)", "D=30d (Standard)"))
    comparisons.append(("D=30d (Recency-Weighted)", "No-Fraud-Hist"))

    def eval_replicate(b):
        rng_b = np.random.RandomState(2026 + b)
        chosen = rng_b.randint(0, n_clusters, size=n_clusters)
        idx = np.concatenate([c_idx_arr[j] for j in chosen])
        yb = y_te[idx]
        ab = amts_te[idx]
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

    print("\nVerifying B=20 sequential vs. joblib parallel paired bootstrap determinism...")
    seq20 = [eval_replicate(b) for b in range(20)]
    par20 = Parallel(n_jobs=-1)(delayed(eval_replicate)(b) for b in range(20))
    for b in range(20):
        for k in range(3):
            assert np.array_equal(seq20[b][k], par20[b][k]), f"Determinism failed at b={b}, k={k}"
    print("[PASS] B=20 sequential vs. parallel bitwise identical.")

    print("\nRunning B=10,000 paired clustered bootstrap...")
    B = 10000
    all_reps = Parallel(n_jobs=-1, batch_size=50)(delayed(eval_replicate)(b) for b in range(B))
    d_aucs_mat = np.vstack([r[0] for r in all_reps])
    d_prs_mat = np.vstack([r[1] for r in all_reps])
    d_costs_mat = np.vstack([r[2] for r in all_reps])

    np.savez_compressed(
        "out/predictions/risk_targeted_triage_deltas_10k.npz",
        comparisons=np.array([f"{m1} vs {m2}" for m1, m2 in comparisons]),
        d_aucs=d_aucs_mat,
        d_prs=d_prs_mat,
        d_costs=d_costs_mat,
    )

    ens_map = {r["condition"]: r for r in summary_rows}
    boot_rows = []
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
    df_boot.to_csv("out/results/risk_targeted_triage_bootstrap_10k.csv", index=False)

    # Extended Fast-Channel Verification Cost Grid ($0 to $10) + Break-Even 95% CI
    cost_grid_rows = []
    for ci, (m1, m2) in enumerate(comparisons):
        if "RT-DCT Expected-Loss" not in m1:
            continue
        n_fast_1 = n_fast_test_map[m1]
        n_fast_2 = n_fast_test_map[m2]
        delta_n_fast = n_fast_1 - n_fast_2  # extra fast verifications required by m1 over m2
        pt_save = -(ens_map[m1]["ensemble_cost"] - ens_map[m2]["ensemble_cost"])  # positive = gross savings
        rep_saves = -d_costs_mat[:, ci]  # positive = gross savings per replicate
        ci_low_save = float(np.percentile(rep_saves, 2.5))
        ci_high_save = float(np.percentile(rep_saves, 97.5))

        if delta_n_fast > 0:
            be_pt = pt_save / delta_n_fast
            be_ci_low = ci_low_save / delta_n_fast
            be_ci_high = ci_high_save / delta_n_fast
        else:
            be_pt, be_ci_low, be_ci_high = np.nan, np.nan, np.nan

        row = {
            "comparison": f"{m1} vs {m2}",
            "n_fast_m1": n_fast_1,
            "n_fast_m2": n_fast_2,
            "delta_n_fast": delta_n_fast,
            "gross_saving_pt": pt_save,
            "gross_saving_ci_low": ci_low_save,
            "gross_saving_ci_high": ci_high_save,
            "breakeven_c_fast_pt": be_pt,
            "breakeven_c_fast_ci_low": be_ci_low,
            "breakeven_c_fast_ci_high": be_ci_high,
        }
        for c_fast in FAST_COST_GRID:
            net_pt = pt_save - c_fast * delta_n_fast
            row[f"net_saving_c_{c_fast:.2f}"] = net_pt
        cost_grid_rows.append(row)

    df_grid = pd.DataFrame(cost_grid_rows)
    df_grid.to_csv("out/results/risk_targeted_triage_cost_grid.csv", index=False)

    ckpt_files = [
        "out/predictions/risk_targeted_triage_predictions.npz",
        "out/predictions/risk_targeted_triage_deltas_10k.npz",
    ]
    with open("out/predictions/checksums_triage.sha256", "w") as f:
        for p in ckpt_files:
            f.write(f"{sha256_file(p)}  {p}\n")

    print("\n=== SIDE-BY-SIDE ESTIMATOR SUMMARY ===")
    print(df_sum[["condition", "n_fast_test", "per_seed_cost_mean", "ensemble_cost", "ensemble_auc"]].to_string(index=False))
    print("\n=== 10K PAIRED BOOTSTRAP (ENSEMBLE ESTIMATOR) ===")
    print(df_boot.to_string(index=False))
    print("\n=== FAST-CHANNEL COST GRID & BREAK-EVEN ($0 to $10) ===")
    print(df_grid.to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
