"""Paired bootstrap confidence interval for the main comparison.

Both systems are scored on the SAME test complaints. In each iteration we draw
n complaint indices with replacement and compute
    mean(score_A[idx]) - mean(score_B[idx]).
The 2.5th and 97.5th percentiles of these differences form the 95% CI.
Pairing matters: an easy complaint is easy for both systems, so resampling
the same indices for both removes that shared variation from the interval.

With `groups` (e.g. several complaints by the same author), whole groups are
resampled instead of single complaints (cluster bootstrap), because complaints
of one group are not independent.
"""

import numpy as np


def paired_bootstrap(scores_a, scores_b, n_boot=10000, seed=0, alpha=0.05, groups=None):
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    assert a.shape == b.shape, "both systems must be scored on the same items"
    rng = np.random.default_rng(seed)
    n = len(a)
    if groups is None:
        groups = np.arange(n)
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = g.max() + 1
    # per-group sums and sizes; a resample draws n_groups groups with replacement
    sum_a = np.bincount(g, weights=a, minlength=n_groups)
    sum_b = np.bincount(g, weights=b, minlength=n_groups)
    size = np.bincount(g, minlength=n_groups).astype(float)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))
    count = size[idx].sum(axis=1)
    diffs = sum_a[idx].sum(axis=1) / count - sum_b[idx].sum(axis=1) / count
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "diff": float(a.mean() - b.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_le_0": float((diffs <= 0).mean()),  # share of resamples where A is not better
        "n_items": n,
        "n_groups": int(n_groups),
        "n_boot": n_boot,
    }
