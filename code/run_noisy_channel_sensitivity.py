#!/usr/bin/env python3
"""
Noisy and incomplete fast-channel sensitivity experiment for RT-DCT (q = 10%).
Matches run_risk_targeted_triage.py preprocessing, hyperparameters, and
10,000-replicate card1-clustered bootstrap (seed = 2026 + b) line-for-line,
reusing saved Stage-1 No-Fraud-Hist scores from
out/predictions/risk_targeted_triage_predictions.npz.
"""

import os
import sys
import time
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
    n_jobs=-1,
)

D_FAST = 3600.0
D_SLOW = 30.0 * 86400.0
Q = 0.10
RESPONSE_RATE = 0.70
NOISE_RATE = 0.05


def numeric_to_int_string(series):
    rounded = series.round()
    out = rounded.astype(object)
    mask = rounded.notna()
    out[mask] = rounded[mask].astype(np.int64).astype(str)
    out[~mask] = None
    return out


def main():
    sanity_perfect = "--sanity-perfect" in sys.argv
    resp_rate = 1.0 if sanity_perfect else RESPONSE_RATE
    noise_rate = 0.0 if sanity_perfect else NOISE_RATE

    t0 = time.time()
    os.makedirs("out/results", exist_ok=True)
    os.makedirs("out/predictions", exist_ok=True)

    npz = np.load("out/predictions/risk_targeted_triage_predictions.npz", allow_pickle=True)
    nfh_scores = npz["nfh_stage1_scores"].astype(np.float64)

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

    assert np.array_equal(Y[val_end:], npz["y_test"]), "y_test row alignment mismatch!"
    assert np.allclose(amounts[val_end:], npz["amounts_test"]), "amounts_test alignment mismatch!"

    base_features = [
        c for c in tx.columns
        if c not in ("isFraud", "TransactionDT", "account_id") and not c.startswith("hist_")
    ]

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

    exp_loss_scores = nfh_scores * amounts
    exp_thr = np.quantile(exp_loss_scores[:train_end], 1.0 - Q)
    routed_mask = exp_loss_scores >= exp_thr
    assert np.array_equal(routed_mask[val_end:], npz["mask_te_RT-DCT_Expected-Loss_q0p10"]), "routing mask mismatch!"

    rng = np.random.RandomState(2026)
    responded = routed_mask if sanity_perfect else (routed_mask & (rng.rand(n_total) < resp_rate))
    flipped = np.zeros(n_total, dtype=bool) if sanity_perfect else (responded & (rng.rand(n_total) < noise_rate))

    Y_obs = Y.copy()
    Y_obs[flipped] = 1 - Y_obs[flipped]

    print(
        f"Routed fast test N={int(routed_mask[val_end:].sum()):,}, "
        f"responded (70%) N={int(responded[val_end:].sum()):,}, "
        f"flipped (5%) N={int(flipped[val_end:].sum()):,}"
    )

    acc_indices = {}
    for idx, ac in enumerate(acc_ids):
        acc_indices.setdefault(ac, []).append(idx)

    account_obs_frauds_idx = {}
    for idx, (ac, is_fr) in enumerate(zip(acc_ids, Y_obs)):
        if is_fr == 1:
            account_obs_frauds_idx.setdefault(ac, []).append(idx)

    fr_cnt_arr = np.zeros(n_total, dtype=np.float32)
    fr_time_arr = np.full(n_total, np.nan, dtype=np.float32)

    for ac, idxs in acc_indices.items():
        if ac not in account_obs_frauds_idx or len(idxs) <= 1:
            continue
        fr_rows = account_obs_frauds_idx[ac]
        fr_dts = tx_dts[fr_rows]
        fr_delays = np.where(responded[fr_rows], D_FAST, D_SLOW)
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
    X_noisy = pd.concat([tx[base_features], hf], axis=1)

    y_tr, y_va, y_te = Y[:train_end], Y[train_end:val_end], Y[val_end:]
    amts_va, amts_te = amounts[train_end:val_end], amounts[val_end:]
    X_tr, X_va, X_te = X_noisy.iloc[:train_end], X_noisy.iloc[train_end:val_end], X_noisy.iloc[val_end:]

    results = []
    seed_preds, seed_taus = [], []
    pred_save = {}
    for s in SEEDS:
        clf = XGBClassifier(**dict(XGB_BASE, random_state=s))
        clf.fit(X_tr, y_tr)
        p_va = clf.predict_proba(X_va)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
        tau, _ = tune_tau_validation(y_va, p_va, amts_va)
        m = evaluate_all_metrics(y_te, p_te, amts_te, tau)
        results.append({"condition": "RT-DCT (q=0.10, 70% Resp / 5% Noise)", "seed": s, **m})
        seed_preds.append(p_te)
        seed_taus.append(tau)
        pred_save[f"noisy_rtdct_q10_seed_{s}"] = p_te.astype(np.float32)
        pred_save[f"noisy_rtdct_q10_tau_{s}"] = np.float64(tau)

    p_bar = np.mean(seed_preds, axis=0)
    tau_bar = float(np.mean(seed_taus))
    if sanity_perfect:
        _, _, ens_cost = evaluate_cost(y_te, p_bar, amts_te, tau_bar)
        ens_auc = float(roc_auc_score(y_te, p_bar))
        print(f"SANITY (100% Resp / 0% Noise): Ensemble Cost=${ens_cost:,.2f}, Ensemble AUC={ens_auc:.6f}")
        return
    pred_save["noisy_rtdct_q10_ens_p_te"] = p_bar.astype(np.float32)
    pred_save["noisy_rtdct_q10_ens_tau_bar"] = np.float64(tau_bar)
    np.savez_compressed("out/predictions/noisy_channel_sensitivity_predictions.npz", **pred_save)

    _, _, ens_cost = evaluate_cost(y_te, p_bar, amts_te, tau_bar)
    ens_auc = float(roc_auc_score(y_te, p_bar))
    ens_pr = float(average_precision_score(y_te, p_bar))

    df_res = pd.DataFrame(results)
    df_sum = pd.DataFrame([{
        "condition": "RT-DCT (q=0.10, 70% Resp / 5% Noise)",
        "n_routed_test": int(routed_mask[val_end:].sum()),
        "n_responded_test": int(responded[val_end:].sum()),
        "n_flipped_test": int(flipped[val_end:].sum()),
        "per_seed_auc_mean": float(df_res["roc_auc"].mean()),
        "per_seed_auc_std": float(df_res["roc_auc"].std(ddof=1)),
        "per_seed_cost_mean": float(df_res["total_cost"].mean()),
        "per_seed_cost_std": float(df_res["total_cost"].std(ddof=1)),
        "tau_bar": tau_bar,
        "ensemble_auc": ens_auc,
        "ensemble_pr": ens_pr,
        "ensemble_cost": float(ens_cost),
    }])
    df_res.to_csv("out/results/noisy_channel_sensitivity_results.csv", index=False)
    df_sum.to_csv("out/results/noisy_channel_sensitivity_summary.csv", index=False)

    print(
        f"Noisy RT-DCT (q=0.10, 70% Resp / 5% Noise): "
        f"Per-seed Cost=${df_sum['per_seed_cost_mean'].iloc[0]:,.0f} +/- {df_sum['per_seed_cost_std'].iloc[0]:,.0f}, "
        f"Ensemble Cost=${ens_cost:,.0f}, Ensemble AUC={ens_auc:.4f}"
    )

    unique_cards = np.unique(card1_te)
    c_to_idx = {c: [] for c in unique_cards}
    for i, c in enumerate(card1_te):
        c_to_idx[c].append(i)
    c_idx_arr = [np.array(c_to_idx[c], dtype=np.int32) for c in unique_cards]
    n_clusters = len(unique_cards)

    ref_models = {
        "No-Fraud-Hist": (npz["No-Fraud-Hist_ens_p_te"].astype(np.float64), float(npz["No-Fraud-Hist_ens_tau_bar"])),
        "Random (q=0.10)": (npz["Random_q0p10_ens_p_te"].astype(np.float64), float(npz["Random_q0p10_ens_tau_bar"])),
        "RT-DCT (q=0.10, Perfect)": (npz["RT-DCT_Expected-Loss_q0p10_ens_p_te"].astype(np.float64), float(npz["RT-DCT_Expected-Loss_q0p10_ens_tau_bar"])),
    }

    def eval_replicate(b):
        rng_b = np.random.RandomState(2026 + b)
        chosen = rng_b.randint(0, n_clusters, size=n_clusters)
        idx = np.concatenate([c_idx_arr[j] for j in chosen])
        yb, ab = y_te[idx], amts_te[idx]
        pb_noisy = p_bar[idx]
        _, _, cb_noisy = evaluate_cost(yb, pb_noisy, ab, tau_bar)
        aucb_noisy = roc_auc_score(yb, pb_noisy)
        row_c, row_a = {}, {}
        for k, (pref, tref) in ref_models.items():
            _, _, cb_ref = evaluate_cost(yb, pref[idx], ab, tref)
            row_c[k] = cb_noisy - cb_ref
            row_a[k] = aucb_noisy - roc_auc_score(yb, pref[idx])
        return row_c, row_a

    # Parallel deterministic bootstrap (identical to sequential seed 2026+b)
    boot_out = Parallel(n_jobs=-1)(delayed(eval_replicate)(b) for b in range(10000))
    deltas_cost = {k: np.array([r[0][k] for r in boot_out], dtype=np.float64) for k in ref_models}
    deltas_auc = {k: np.array([r[1][k] for r in boot_out], dtype=np.float64) for k in ref_models}

    boot_rows = []
    for k, (pref, tref) in ref_models.items():
        _, _, cref = evaluate_cost(y_te, pref, amts_te, tref)
        d_cost_pt = float(ens_cost - cref)
        d_auc_pt = float(ens_auc - roc_auc_score(y_te, pref))
        dc = deltas_cost[k]
        da = deltas_auc[k]
        p_cost = float(min(1.0, 2.0 * min(np.mean(dc <= 0), np.mean(dc >= 0))))
        p_auc = float(min(1.0, 2.0 * min(np.mean(da <= 0), np.mean(da >= 0))))
        boot_rows.append({
            "comparison": f"Noisy RT-DCT (q=0.10) vs {k}",
            "d_auc_pt": d_auc_pt,
            "d_auc_ci_low": float(np.percentile(da, 2.5)),
            "d_auc_ci_high": float(np.percentile(da, 97.5)),
            "p_val_auc": p_auc,
            "d_cost_pt": d_cost_pt,
            "d_cost_ci_low": float(np.percentile(dc, 2.5)),
            "d_cost_ci_high": float(np.percentile(dc, 97.5)),
            "p_val_cost": p_cost,
        })
        print(
            f"  vs {k}: dCost=${d_cost_pt:,.0f} [${boot_rows[-1]['d_cost_ci_low']:,.0f}, "
            f"${boot_rows[-1]['d_cost_ci_high']:,.0f}], p={p_cost:.4f}"
        )

    pd.DataFrame(boot_rows).to_csv("out/results/noisy_channel_sensitivity_bootstrap_10k.csv", index=False)
    print(f"Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
