"""Statistical significance tests (paired bootstrap)."""
import numpy as np


def paired_bootstrap(a, b, n: int = 1000, seed: int = 2026):
    """Mean difference a - b over users with 95% percentile CI."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    d = a - b
    rng = np.random.default_rng(seed)
    n_u = len(d)
    means = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = rng.integers(0, n_u, size=n_u)
        means[i] = d[idx].mean()
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

