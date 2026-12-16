#!/usr/bin/env python3
"""
Paired 10,000-replicate card1-clustered bootstrap comparing
RT-DCT Expected-Loss vs Uncertainty-Top at q = 10%, 25%, 50%, 75%
using saved ensemble predictions in out/predictions/risk_targeted_triage_predictions.npz.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cost_eval import evaluate_cost


def main():
    t0 = time.time()
    npz = np.load("out/predictions/risk_targeted_triage_predictions.npz", allow_pickle=True)
    y_te = npz["y_test"]
    amts_te = npz["amounts_test"]
    card1_te = npz["card1_test"]

    unique_cards = np.unique(card1_te)
    c_to_idx = {c: [] for c in unique_cards}
    for i, c in enumerate(card1_te):
        c_to_idx[c].append(i)
    c_idx_arr = [np.array(c_to_idx[c], dtype=np.int32) for c in unique_cards]
    n_clusters = len(unique_cards)

    pairs = []
    for q in ["0p10", "0p25", "0p50", "0p75"]:
        q_lbl = q.replace("0p", "0.")
        p1 = npz[f"RT-DCT_Expected-Loss_q{q}_ens_p_te"].astype(np.float64)
        t1 = float(npz[f"RT-DCT_Expected-Loss_q{q}_ens_tau_bar"])
        p2 = npz[f"Uncertainty-Top_q{q}_ens_p_te"].astype(np.float64)
        t2 = float(npz[f"Uncertainty-Top_q{q}_ens_tau_bar"])
        pairs.append((f"RT-DCT Expected-Loss (q={q_lbl}) vs Uncertainty-Top (q={q_lbl})", p1, t1, p2, t2))

    def eval_replicate(b):
        rng_b = np.random.RandomState(2026 + b)
        chosen = rng_b.randint(0, n_clusters, size=n_clusters)
        idx = np.concatenate([c_idx_arr[j] for j in chosen])
        yb, ab = y_te[idx], amts_te[idx]
        row_c, row_a = [], []
        for _, p1, t1, p2, t2 in pairs:
            _, _, c1 = evaluate_cost(yb, p1[idx], ab, t1)
            _, _, c2 = evaluate_cost(yb, p2[idx], ab, t2)
            a1 = roc_auc_score(yb, p1[idx])
            a2 = roc_auc_score(yb, p2[idx])
            row_c.append(c1 - c2)
            row_a.append(a1 - a2)
        return row_c, row_a

    boot_out = Parallel(n_jobs=-1)(delayed(eval_replicate)(b) for b in range(10000))
    rows = []
    for i, (comp, p1, t1, p2, t2) in enumerate(pairs):
        _, _, c1_pt = evaluate_cost(y_te, p1, amts_te, t1)
        _, _, c2_pt = evaluate_cost(y_te, p2, amts_te, t2)
        d_cost_pt = float(c1_pt - c2_pt)
        d_auc_pt = float(roc_auc_score(y_te, p1) - roc_auc_score(y_te, p2))
        dc = np.array([r[0][i] for r in boot_out], dtype=np.float64)
        da = np.array([r[1][i] for r in boot_out], dtype=np.float64)
        p_cost = float(min(1.0, 2.0 * min(np.mean(dc <= 0), np.mean(dc >= 0))))
        p_auc = float(min(1.0, 2.0 * min(np.mean(da <= 0), np.mean(da >= 0))))
        rows.append({
            "comparison": comp,
            "d_auc_pt": d_auc_pt,
            "d_auc_ci_low": float(np.percentile(da, 2.5)),
            "d_auc_ci_high": float(np.percentile(da, 97.5)),
            "p_val_auc": p_auc,
            "d_cost_pt": d_cost_pt,
            "d_cost_ci_low": float(np.percentile(dc, 2.5)),
            "d_cost_ci_high": float(np.percentile(dc, 97.5)),
            "p_val_cost": p_cost,
        })
        print(f"{comp}: dCost=${d_cost_pt:,.0f} [${rows[-1]['d_cost_ci_low']:,.0f}, ${rows[-1]['d_cost_ci_high']:,.0f}], p={p_cost:.4f}")

    pd.DataFrame(rows).to_csv("out/results/rtdct_vs_uncertainty_bootstrap_10k.csv", index=False)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
