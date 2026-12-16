#!/usr/bin/env python3
"""
Experiment 4: Cross-Dataset Boundary Validation on PaySim Mobile-Money Stream (6.36M Rows).

Tests the necessary structural condition for verification-latency collapse:
Unlike IEEE-CIS (37.65% intra-burst fraud on card1), PaySim has 0.00% intra-burst fraud
on nameOrig and 0.15% (12/8,213) on nameDest.
Evaluates Baseline, No-Fraud-Hist, D=0h, D=1h, D=24h, D=7d, and D=30d across seeds 42-44
with 1,000-replicate entity-clustered bootstrap on D_test.
"""

import os
import sys
import gc
import time
import warnings
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")

PAYSIM_PATH = os.environ.get("PAYSIM_PATH", "data/PS_20174392719_1491204439457_log.csv")

SEEDS = [42, 43, 44]
THRESH_GRID = np.linspace(0.01, 0.90, 100)


def fp_cost_vec(fp_amts, cutpoints, tier_costs):
    if len(fp_amts) == 0:
        return 0.0
    idx = np.searchsorted(cutpoints, fp_amts, side="left")
    return float(np.sum(tier_costs[idx]))


def tune_tau(y_val, proba_val, amts_val, cutpoints, tier_costs):
    best_c = float("inf")
    best_tau = 0.5
    for tau in THRESH_GRID:
        pred = (proba_val >= tau).astype(int)
        fn = float(np.sum(amts_val[(y_val == 1) & (pred == 0)]))
        fp = fp_cost_vec(amts_val[(y_val == 0) & (pred == 1)], cutpoints, tier_costs)
        tot = fn + fp
        if tot < best_c:
            best_c = tot
            best_tau = tau
    return float(best_tau), float(best_c)


def eval_cost(y_true, proba, amts, tau, cutpoints, tier_costs):
    pred = (proba >= tau).astype(int)
    fn = float(np.sum(amts[(y_true == 1) & (pred == 0)]))
    fp = fp_cost_vec(amts[(y_true == 0) & (pred == 1)], cutpoints, tier_costs)
    return fn, fp, fn + fp


def main():
    t0 = time.time()
    os.makedirs("out/results", exist_ok=True)
    print("=" * 80)
    print("CROSS-DATASET BOUNDARY VALIDATION: PAYSIM (6.36M MOBILE-MONEY TRANSACTIONS)")
    print("=" * 80)

    df = pd.read_csv(
        PAYSIM_PATH,
        usecols=[
            "step", "type", "amount", "nameOrig",
            "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud",
        ],
    )
    n_total = len(df)
    assert n_total == 6362620, f"Expected 6,362,620 rows, got {n_total}"
    df = df.sort_values("step", kind="stable").reset_index(drop=True)

    df["type"] = df["type"].astype("category")
    df["hour_of_day"] = (df["step"] % 24).astype("int32")
    df["errorBalanceOrig"] = (df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]).astype("float32")
    df["errorBalanceDest"] = (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).astype("float32")

    for c in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        df[c] = df[c].astype("float32")

    dest_codes = df["nameDest"].astype("category").cat.codes.values.astype("int32")
    orig_codes = df["nameOrig"].astype("category").cat.codes.values.astype("int32")
    steps = df["step"].values.astype("float64")
    amounts = df["amount"].values.astype("float64")
    Y = df["isFraud"].values.astype("int8")

    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.80)

    # Canonical 7-tier quantile schedule on PaySim training partition
    cutpoints = np.quantile(amounts[:train_end], [0.50, 0.75, 0.90, 0.97, 0.995, 0.999])
    tier_costs = np.array([10.0, 20.0, 30.0, 40.0, 60.0, 100.0, 200.0], dtype=np.float64)
    print(f"PaySim 7-tier cutpoints: {np.round(cutpoints, 2).tolist()}")
    print(
        f"Splits: train={train_end:,} (frauds={int(Y[:train_end].sum()):,}), "
        f"val={val_end - train_end:,} (frauds={int(Y[train_end:val_end].sum()):,}), "
        f"test={n_total - val_end:,} (frauds={int(Y[val_end:].sum()):,})"
    )

    base_cols = [
        "step", "hour_of_day", "type", "amount",
        "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
        "errorBalanceOrig", "errorBalanceDest",
    ]

    # Precompute label-free longitudinal history (k=1)
    tmp = pd.DataFrame({"dest": dest_codes, "orig": orig_codes, "amt": amounts, "step": steps})
    g_d = tmp.groupby("dest", sort=False)
    g_o = tmp.groupby("orig", sort=False)

    df["hist_orig_tx_count"] = g_o.cumcount().astype("float32")
    tmp["_dcnt"] = g_d.cumcount()
    tmp["_dsum"] = g_d["amt"].cumsum().astype("float64")
    hf_base = pd.DataFrame(index=df.index)
    hf_base["hist_orig_tx_count"] = df["hist_orig_tx_count"]
    hf_base["hist_dest_tx_count"] = g_d["_dcnt"].shift(1).fillna(0.0).astype("float32")
    hf_base["hist_dest_amt_sum"] = g_d["_dsum"].shift(1).fillna(0.0).astype("float32")
    hf_base["hist_dest_amt_mean"] = (
        hf_base["hist_dest_amt_sum"] / hf_base["hist_dest_tx_count"].clip(lower=1)
    ).astype("float32")
    hf_base["hist_dest_time_since_last"] = (steps - g_d["step"].shift(1).values).astype("float32")

    # Index fraud events on nameDest for fast delay computation
    dest_frauds = {}
    for d_id, st, is_fr in zip(dest_codes, steps, Y):
        if is_fr == 1:
            dest_frauds.setdefault(d_id, []).append(st)
    dest_frauds = {k: np.array(v, dtype=np.float64) for k, v in dest_frauds.items()}

    dest_indices = {}
    for idx, d_id in enumerate(dest_codes):
        if d_id in dest_frauds:
            dest_indices.setdefault(d_id, []).append(idx)

    def build_X(cond):
        if cond == "Baseline":
            return df[base_cols].copy()
        hf = hf_base.copy()
        if cond == "No-Fraud-Hist":
            hf["hist_dest_fraud_count"] = np.float32(0.0)
            hf["hist_dest_fraud_rate"] = np.float32(0.0)
            hf["hist_dest_fraud_time_since"] = np.float32(np.nan)
        else:
            delay_h = {"D=0h": 0.0, "D=1h": 1.0, "D=24h": 24.0, "D=7d": 168.0, "D=30d": 720.0}[cond]
            fr_cnt = np.zeros(n_total, dtype=np.float32)
            fr_time = np.full(n_total, np.nan, dtype=np.float32)
            for d_id, idxs in dest_indices.items():
                fr_arr = dest_frauds[d_id]
                if len(idxs) <= 1:
                    continue
                for pos in range(1, len(idxs)):
                    row_idx = idxs[pos]
                    eval_st = steps[row_idx]
                    eff_cut = min(eval_st - delay_h, steps[idxs[pos - 1]])
                    n_fr = np.searchsorted(fr_arr, eff_cut, side="right")
                    fr_cnt[row_idx] = float(n_fr)
                    if n_fr > 0:
                        fr_time[row_idx] = float(eval_st - fr_arr[n_fr - 1])
            hf["hist_dest_fraud_count"] = fr_cnt
            hf["hist_dest_fraud_rate"] = (hf["hist_dest_fraud_count"] / hf["hist_dest_tx_count"].clip(lower=1)).astype("float32")
            hf["hist_dest_fraud_time_since"] = fr_time
        return pd.concat([df[base_cols], hf], axis=1)

    y_tr = Y[:train_end]
    y_va = Y[train_end:val_end]
    y_te = Y[val_end:]
    amts_va = amounts[train_end:val_end]
    amts_te = amounts[val_end:]
    dest_te = dest_codes[val_end:]

    conditions = ["Baseline", "No-Fraud-Hist", "D=0h", "D=1h", "D=24h", "D=7d", "D=30d"]
    results = []
    avg_preds = {}
    avg_taus = {}

    for cond in conditions:
        print(f"\n--- Running {cond} ---")
        X_full = build_X(cond)
        X_tr = X_full.iloc[:train_end]
        X_va = X_full.iloc[train_end:val_end]
        X_te = X_full.iloc[val_end:]
        seed_preds, seed_taus = [], []
        for s in SEEDS:
            clf = XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                scale_pos_weight=10.0,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                enable_categorical=True,
                tree_method="hist",
                random_state=s,
                n_jobs=-1,
            )
            clf.fit(X_tr, y_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
            p_te = clf.predict_proba(X_te)[:, 1]
            tau, _ = tune_tau(y_va, p_va, amts_va, cutpoints, tier_costs)
            _, _, tot_c = eval_cost(y_te, p_te, amts_te, tau, cutpoints, tier_costs)
            auc = float(roc_auc_score(y_te, p_te))
            pr = float(average_precision_score(y_te, p_te))
            results.append({"condition": cond, "seed": s, "roc_auc": auc, "pr_auc": pr, "total_cost": tot_c, "tau": tau})
            seed_preds.append(p_te)
            seed_taus.append(tau)
        avg_preds[cond] = np.mean(seed_preds, axis=0)
        avg_taus[cond] = float(np.mean(seed_taus))
        print(
            f"  [{cond}] Mean AUC={np.mean([r['roc_auc'] for r in results[-3:]]):.4f}, "
            f"PR={np.mean([r['pr_auc'] for r in results[-3:]]):.4f}, "
            f"Cost=${np.mean([r['total_cost'] for r in results[-3:]]):,.0f}"
        )
        del X_full, X_tr, X_va, X_te
        gc.collect()

    df_res = pd.DataFrame(results)
    df_sum = df_res.groupby("condition", sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        cost_mean=("total_cost", "mean"), cost_std=("total_cost", "std"),
        tau_mean=("tau", "mean"), tau_std=("tau", "std"),
    ).reset_index()

    df_res.to_csv("out/results/paysim_latency_results.csv", index=False)
    df_sum.to_csv("out/results/paysim_latency_summary.csv", index=False)

    # 1,000-replicate entity-clustered bootstrap on PaySim D_test (grouped by dest_te)
    print("\nRunning 1,000-replicate entity-clustered bootstrap on PaySim...")
    # Vectorized index grouping via argsort
    order = np.argsort(dest_te, kind="mergesort")
    sorted_d = dest_te[order]
    splits = np.flatnonzero(np.diff(sorted_d)) + 1
    cluster_idx = np.split(order, splits)
    n_clusters = len(cluster_idx)
    print(f"PaySim test clusters (unique nameDest): {n_clusters:,}")

    rng = np.random.RandomState(2026)
    B = 1000
    boot_rows = []
    comparisons = [
        ("D=0h", "Baseline"),
        ("D=0h", "No-Fraud-Hist"),
        ("D=24h", "No-Fraud-Hist"),
        ("D=30d", "No-Fraud-Hist"),
        ("D=30d", "Baseline"),
    ]
    boot_idx_list = [
        np.concatenate([cluster_idx[j] for j in rng.randint(0, n_clusters, size=n_clusters)])
        for _ in range(B)
    ]

    for m1, m2 in comparisons:
        p1, t1 = avg_preds[m1], avg_taus[m1]
        p2, t2 = avg_preds[m2], avg_taus[m2]
        pt_auc = roc_auc_score(y_te, p1) - roc_auc_score(y_te, p2)
        pt_pr = average_precision_score(y_te, p1) - average_precision_score(y_te, p2)
        _, _, c1 = eval_cost(y_te, p1, amts_te, t1, cutpoints, tier_costs)
        _, _, c2 = eval_cost(y_te, p2, amts_te, t2, cutpoints, tier_costs)
        pt_cost = c1 - c2

        d_aucs, d_costs = [], []
        for idx in boot_idx_list:
            yb = y_te[idx]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            ab = amts_te[idx]
            p1b, p2b = p1[idx], p2[idx]
            d_aucs.append(roc_auc_score(yb, p1b) - roc_auc_score(yb, p2b))
            _, _, cb1 = eval_cost(yb, p1b, ab, t1, cutpoints, tier_costs)
            _, _, cb2 = eval_cost(yb, p2b, ab, t2, cutpoints, tier_costs)
            d_costs.append(cb1 - cb2)

        d_aucs, d_costs = np.array(d_aucs), np.array(d_costs)
        p_auc = 2.0 * min(np.mean(d_aucs <= 0), np.mean(d_aucs >= 0))
        p_cost = 2.0 * min(np.mean(d_costs <= 0), np.mean(d_costs >= 0))
        boot_rows.append({
            "comparison": f"{m1} vs {m2}",
            "d_auc_pt": pt_auc,
            "d_auc_ci_low": float(np.percentile(d_aucs, 2.5)),
            "d_auc_ci_high": float(np.percentile(d_aucs, 97.5)),
            "p_val_auc": float(min(1.0, p_auc)),
            "d_pr_pt": pt_pr,
            "d_cost_pt": pt_cost,
            "d_cost_ci_low": float(np.percentile(d_costs, 2.5)),
            "d_cost_ci_high": float(np.percentile(d_costs, 97.5)),
            "p_val_cost": float(min(1.0, p_cost)),
        })

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv("out/results/paysim_latency_bootstrap_1k.csv", index=False)

    print("\n=== PAYSIM SUMMARY ===")
    print(df_sum.to_string(index=False))
    print("\n=== PAYSIM 1K BOOTSTRAP ===")
    print(df_boot.to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
