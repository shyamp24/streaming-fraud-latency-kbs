#!/usr/bin/env python3
"""
Experiment 3: Multi-Model Generalization (LightGBM & CatBoost on IEEE-CIS 393-Feature Pipeline).

Evaluates whether the instantaneous oracle illusion (D=0s) and verification-latency collapse
(D=24h, D=30d vs. No-Fraud-Hist and Baseline) generalize beyond XGBoost across:
  - LightGBM (LGBMClassifier)
  - CatBoost (CatBoostClassifier)
across 5 conditions: Baseline, No-Fraud-Hist, D=0s, D=24h, D=30d (seeds 42, 43, 44),
with 10,000-replicate account-clustered bootstrap CIs and p-values.
"""

import os
import sys
import gc
import time
import warnings
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cost_eval import evaluate_all_metrics, tune_tau_validation, evaluate_cost

warnings.filterwarnings("ignore")

TRANSACTION_PATH = os.environ.get("IEEE_CIS_TX_PATH", "data/train_transaction.csv")

SEEDS = [42, 43, 44]


def numeric_to_int_string(series):
    rounded = series.round()
    out = rounded.astype(object)
    mask = rounded.notna()
    out[mask] = rounded[mask].astype(np.int64).astype(str)
    out[~mask] = None
    return out


def main():
    t0 = time.time()
    os.makedirs("out/results", exist_ok=True)
    print("=" * 80)
    print("MULTI-MODEL GENERALIZATION (LIGHTGBM & CATBOOST ON IEEE-CIS 393 PIPELINE)")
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

    account_frauds = {}
    for ac, dt, is_fr in zip(acc_ids, tx_dts, Y):
        if is_fr == 1:
            account_frauds.setdefault(ac, []).append(dt)
    account_frauds = {ac: np.array(v, dtype=np.float64) for ac, v in account_frauds.items()}

    acc_indices = {}
    for idx, ac in enumerate(acc_ids):
        acc_indices.setdefault(ac, []).append(idx)

    def build_X(cond_type):
        if cond_type == "Baseline":
            return tx[base_features].copy()
        hf = hf_base.copy()
        if cond_type == "No-Fraud-Hist":
            hf["hist_fraud_count"] = np.float32(0.0)
            hf["hist_fraud_rate"] = np.float32(0.0)
            hf["hist_fraud_time_since"] = np.float32(np.nan)
        else:
            delay_sec = {"D=0s": 0.0, "D=24h": 86400.0, "D=30d": 30.0 * 86400.0}[cond_type]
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

    y_tr = Y[:train_end]
    y_va = Y[train_end:val_end]
    y_te = Y[val_end:]
    amts_va = amounts[train_end:val_end]
    amts_te = amounts[val_end:]

    conditions = ["Baseline", "No-Fraud-Hist", "D=0s", "D=24h", "D=30d"]
    results = []
    avg_preds = {"LightGBM": {}, "CatBoost": {}}
    avg_taus = {"LightGBM": {}, "CatBoost": {}}

    for cond in conditions:
        print(f"\n=== Condition: {cond} ===")
        X_lgb = build_X(cond)
        X_tr_lgb = X_lgb.iloc[:train_end]
        X_va_lgb = X_lgb.iloc[train_end:val_end]
        X_te_lgb = X_lgb.iloc[val_end:]

        # LightGBM
        lgb_preds, lgb_taus = [], []
        for s in SEEDS:
            clf = LGBMClassifier(
                n_estimators=500,
                max_depth=5,
                num_leaves=31,
                learning_rate=0.05,
                scale_pos_weight=10.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=s,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(X_tr_lgb, y_tr)
            p_va = clf.predict_proba(X_va_lgb)[:, 1]
            p_te = clf.predict_proba(X_te_lgb)[:, 1]
            tau, _ = tune_tau_validation(y_va, p_va, amts_va)
            m = evaluate_all_metrics(y_te, p_te, amts_te, tau)
            results.append({"model_family": "LightGBM", "condition": cond, "seed": s, **m})
            lgb_preds.append(p_te)
            lgb_taus.append(tau)
        avg_preds["LightGBM"][cond] = np.mean(lgb_preds, axis=0)
        avg_taus["LightGBM"][cond] = float(np.mean(lgb_taus))
        print(
            f"  [LightGBM - {cond}] Mean AUC={np.mean([r['roc_auc'] for r in results[-3:]]):.4f}, "
            f"PR={np.mean([r['pr_auc'] for r in results[-3:]]):.4f}, "
            f"Cost=${np.mean([r['total_cost'] for r in results[-3:]]):,.0f}"
        )

        # Prepare CatBoost categorical strings (fill NaN with 'MISSING')
        X_cb = X_lgb.copy()
        for col in cat_cols:
            X_cb[col] = X_cb[col].astype(object).fillna("MISSING").astype(str)
        X_tr_cb = X_cb.iloc[:train_end]
        X_va_cb = X_cb.iloc[train_end:val_end]
        X_te_cb = X_cb.iloc[val_end:]

        cb_preds, cb_taus = [], []
        for s in SEEDS:
            clf = CatBoostClassifier(
                iterations=500,
                depth=5,
                learning_rate=0.05,
                scale_pos_weight=10.0,
                random_seed=s,
                cat_features=cat_cols,
                thread_count=-1,
                verbose=0,
            )
            clf.fit(X_tr_cb, y_tr)
            p_va = clf.predict_proba(X_va_cb)[:, 1]
            p_te = clf.predict_proba(X_te_cb)[:, 1]
            tau, _ = tune_tau_validation(y_va, p_va, amts_va)
            m = evaluate_all_metrics(y_te, p_te, amts_te, tau)
            results.append({"model_family": "CatBoost", "condition": cond, "seed": s, **m})
            cb_preds.append(p_te)
            cb_taus.append(tau)
        avg_preds["CatBoost"][cond] = np.mean(cb_preds, axis=0)
        avg_taus["CatBoost"][cond] = float(np.mean(cb_taus))
        print(
            f"  [CatBoost - {cond}] Mean AUC={np.mean([r['roc_auc'] for r in results[-3:]]):.4f}, "
            f"PR={np.mean([r['pr_auc'] for r in results[-3:]]):.4f}, "
            f"Cost=${np.mean([r['total_cost'] for r in results[-3:]]):,.0f}"
        )

        del X_lgb, X_cb, X_tr_lgb, X_va_lgb, X_te_lgb, X_tr_cb, X_va_cb, X_te_cb
        gc.collect()

    df_res = pd.DataFrame(results)
    df_sum = df_res.groupby(["model_family", "condition"], sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        cost_mean=("total_cost", "mean"), cost_std=("total_cost", "std"),
        tau_mean=("tau", "mean"), tau_std=("tau", "std"),
    ).reset_index()

    df_res.to_csv("out/results/multimodel_393_results.csv", index=False)
    df_sum.to_csv("out/results/multimodel_393_summary.csv", index=False)

    # 10,000-replicate clustered bootstrap per model family
    unique_cards = np.unique(card1_te)
    c_to_idx = {c: [] for c in unique_cards}
    for i, c in enumerate(card1_te):
        c_to_idx[c].append(i)
    c_idx_arr = [np.array(c_to_idx[c], dtype=np.int32) for c in unique_cards]
    n_clusters = len(unique_cards)

    rng = np.random.RandomState(2026)
    B = 10000
    boot_indices = [np.concatenate([c_idx_arr[j] for j in rng.randint(0, n_clusters, size=n_clusters)]) for _ in range(B)]

    boot_rows = []
    for fam in ["LightGBM", "CatBoost"]:
        for m1, m2 in [
            ("D=0s", "Baseline"),
            ("D=0s", "No-Fraud-Hist"),
            ("D=24h", "No-Fraud-Hist"),
            ("D=30d", "No-Fraud-Hist"),
            ("D=30d", "Baseline"),
        ]:
            p1, t1 = avg_preds[fam][m1], avg_taus[fam][m1]
            p2, t2 = avg_preds[fam][m2], avg_taus[fam][m2]
            pt_auc = roc_auc_score(y_te, p1) - roc_auc_score(y_te, p2)
            pt_pr = average_precision_score(y_te, p1) - average_precision_score(y_te, p2)
            _, _, c1 = evaluate_cost(y_te, p1, amts_te, t1)
            _, _, c2 = evaluate_cost(y_te, p2, amts_te, t2)
            pt_cost = c1 - c2

            d_aucs, d_prs, d_costs = [], [], []
            for idx in boot_indices:
                yb = y_te[idx]
                if yb.sum() == 0 or yb.sum() == len(yb):
                    continue
                ab = amts_te[idx]
                p1b, p2b = p1[idx], p2[idx]
                d_aucs.append(roc_auc_score(yb, p1b) - roc_auc_score(yb, p2b))
                d_prs.append(average_precision_score(yb, p1b) - average_precision_score(yb, p2b))
                _, _, cb1 = evaluate_cost(yb, p1b, ab, t1)
                _, _, cb2 = evaluate_cost(yb, p2b, ab, t2)
                d_costs.append(cb1 - cb2)

            d_aucs, d_prs, d_costs = np.array(d_aucs), np.array(d_prs), np.array(d_costs)
            p_auc = 2.0 * min(np.mean(d_aucs <= 0), np.mean(d_aucs >= 0))
            p_cost = 2.0 * min(np.mean(d_costs <= 0), np.mean(d_costs >= 0))
            boot_rows.append({
                "model_family": fam,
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
    df_boot.to_csv("out/results/multimodel_393_bootstrap_10k.csv", index=False)

    print("\n=== MULTI-MODEL SUMMARY ===")
    print(df_sum.to_string(index=False))
    print("\n=== 10K BOOTSTRAP ===")
    print(df_boot.to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
