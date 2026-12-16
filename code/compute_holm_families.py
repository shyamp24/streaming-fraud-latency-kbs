#!/usr/bin/env python3
"""
Code-Derived Holm-Bonferroni Multiple-Testing Adjustment Across All Experimental Families.

Counts exact family sizes directly from the saved 10,000-replicate bootstrap CSVs:
  - Family A (Pre-specified): Latency Decay vs. Baseline & No-Fraud-Hist
  - Family B (Pre-specified): Embargo & Recency Controls (3-way)
  - Family C (Post-hoc after exploratory runs): RT-DCT Triage & Recency Weighting
  - Family D (Post-hoc after exploratory runs): Multi-Model Generalization (LightGBM & CatBoost)

Saves: out/results/holm_bonferroni_all_families.csv
"""

import os
import numpy as np
import pandas as pd


def holm_bonferroni(p_vals):
    """Standard Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    sorted_p = np.asarray(p_vals, dtype=np.float64)[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, p in enumerate(sorted_p):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj_sorted[rank] = running_max
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def format_p_floor(p):
    return "< 0.0002 (bootstrap floor)" if p == 0.0 else f"{p:.4f}"


def main():
    families = [
        ("Family A: Latency Decay", "Fixed in earlier version", ["out/results/fine_grained_latency_bootstrap_10k_unified.csv"], None),
        ("Family B: Embargo & Recency Controls", "Defined during revision (exploratory)", ["out/results/embargo_controls_bootstrap_10k.csv"], None),
        ("Family C: RT-DCT Triage, Baselines & Noisy Channel", "Defined during revision (exploratory)", [
            "out/results/risk_targeted_triage_bootstrap_10k.csv",
            "out/results/rtdct_vs_uncertainty_bootstrap_10k.csv",
            "out/results/noisy_channel_sensitivity_bootstrap_10k.csv",
        ], None),
        ("Family D: Multi-Model (LightGBM & CatBoost)", "Defined during revision (exploratory)", ["out/results/multimodel_393_bootstrap_10k.csv"], "model_family"),
    ]

    all_rows = []
    print("=" * 80)
    print("CODE-DERIVED HOLM-BONFERRONI ADJUSTMENT ACROSS ALL FAMILIES")
    print("=" * 80)

    for fam_name, origin, csv_paths, prefix_col in families:
        df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
        n_comparisons = len(df)
        m_tests = n_comparisons * 2  # ROC-AUC + Operational Cost per comparison
        print(f"\n{fam_name} [{origin}]")
        print(f"  Source: {', '.join(csv_paths)} -> {n_comparisons} comparisons x 2 metrics = {m_tests} tests")

        raw_p = []
        meta = []
        for _, r in df.iterrows():
            comp = f"{r[prefix_col]}: {r['comparison']}" if prefix_col else r["comparison"]
            raw_p.append(float(r["p_val_auc"]))
            meta.append((comp, "ROC-AUC", float(r["d_auc_pt"])))
            raw_p.append(float(r["p_val_cost"]))
            meta.append((comp, "Operational Cost ($)", float(r["d_cost_pt"])))

        adj_p = holm_bonferroni(raw_p)
        n_sig_05 = int(np.sum(adj_p < 0.05))
        print(f"  Significant after Holm (p_adj < 0.05): {n_sig_05}/{m_tests}")

        for (comp, metric, est), rp, ap in zip(meta, raw_p, adj_p):
            all_rows.append({
                "family": fam_name,
                "family_origin": origin,
                "family_size_m": m_tests,
                "comparison": comp,
                "metric": metric,
                "point_estimate": est,
                "p_raw": rp,
                "p_raw_display": format_p_floor(rp),
                "p_holm": ap,
                "p_holm_display": "< 0.0002 (bootstrap floor)" if rp == 0.0 and ap < 0.0002 else f"{ap:.4f}",
                "significant_05": bool(ap < 0.05),
            })

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv("out/results/holm_bonferroni_all_families.csv", index=False)
    print(f"\nSaved {len(out_df)} total adjusted test rows to out/results/holm_bonferroni_all_families.csv")


if __name__ == "__main__":
    main()
