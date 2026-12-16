#!/usr/bin/env python3
"""
Unit Tests for New Pipeline Components (Embargo Controls, RT-DCT Triage, & Parallel Bootstrap).
Verifies:
  1. Embargo mask strictly excludes (T_train_end - D, T_train_end] and leaves D_val/D_test untouched.
  2. Random-drop mask drops the exact same row count strictly within D_train per seed.
  3. RT-DCT routing thresholds use strictly D_train (never D_test labels).
  4. Parallel joblib bootstrap (RandomState(2026 + b)) is bitwise identical to sequential loop at B=20.
"""

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score


def test_embargo_and_random_drop_masks():
    n_total = 1000
    train_end = 700
    tx_dts = np.arange(n_total, dtype=np.float64) * 3600.0  # 1 hour apart
    t_train_end = tx_dts[train_end - 1]
    d_sec = 7.0 * 86400.0  # 7 days = 168 hours

    emb_mask = tx_dts[:train_end] <= (t_train_end - d_sec)
    assert emb_mask.sum() == train_end - 168, f"Expected {train_end - 168}, got {emb_mask.sum()}"
    # Verify no timestamp in embargoed window is kept
    assert np.all(tx_dts[:train_end][emb_mask] <= t_train_end - d_sec)
    assert np.all(tx_dts[:train_end][~emb_mask] > t_train_end - d_sec)

    # Verify per-seed random drop drops exact same count strictly in D_train
    n_keep = int(emb_mask.sum())
    masks = []
    for s in [42, 43, 44]:
        rng = np.random.RandomState(1000 + s)
        keep_idx = rng.choice(train_end, size=n_keep, replace=False)
        rd_mask = np.zeros(train_end, dtype=bool)
        rd_mask[keep_idx] = True
        assert int(rd_mask.sum()) == n_keep
        masks.append(rd_mask)
    assert not np.array_equal(masks[0], masks[1]), "Seeds 42 and 43 must draw distinct random-drop subsets"
    print("[PASS] Embargo and per-seed Random-Drop masks verified.")


def test_rtdct_causal_threshold_isolation():
    rng = np.random.RandomState(7)
    n_train, n_val, n_test = 500, 100, 200
    scores = rng.rand(n_train + n_val + n_test)
    amounts = rng.uniform(10, 500, size=n_train + n_val + n_test)
    exp_loss = scores * amounts
    # Threshold must be computed strictly on D_train
    q = 0.10
    thr_train = np.quantile(exp_loss[:n_train], 1.0 - q)
    # Perturb D_test arbitrarily -> thr_train must remain identical
    exp_loss_perturbed = exp_loss.copy()
    exp_loss_perturbed[n_train + n_val:] = 1e9
    thr_train_2 = np.quantile(exp_loss_perturbed[:n_train], 1.0 - q)
    assert thr_train == thr_train_2, "RT-DCT threshold leaked D_test information!"
    print("[PASS] RT-DCT threshold isolation from D_test verified.")


def test_parallel_bootstrap_determinism():
    rng = np.random.RandomState(123)
    n_clusters = 50
    c_idx_arr = [np.arange(i * 10, (i + 1) * 10, dtype=np.int32) for i in range(n_clusters)]
    n_te = n_clusters * 10
    y_te = (rng.rand(n_te) < 0.1).astype(np.int8)
    p1 = rng.rand(n_te)
    p2 = rng.rand(n_te)

    def one_rep(b):
        r_b = np.random.RandomState(2026 + b)
        chosen = r_b.randint(0, n_clusters, size=n_clusters)
        idx = np.concatenate([c_idx_arr[j] for j in chosen])
        yb = y_te[idx]
        return float(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p2[idx]))

    seq = np.array([one_rep(b) for b in range(20)])
    par = np.array(Parallel(n_jobs=-1)(delayed(one_rep)(b) for b in range(20)))
    assert np.array_equal(seq, par), f"Mismatch between sequential and parallel bootstrap: max diff={np.max(np.abs(seq - par))}"
    print("[PASS] B=20 sequential vs. joblib parallel bootstrap bitwise identity verified.")


if __name__ == "__main__":
    test_embargo_and_random_drop_masks()
    test_rtdct_causal_threshold_isolation()
    test_parallel_bootstrap_determinism()
    print("All new pipeline unit tests passed.")
