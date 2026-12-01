"""Validation splitting and degree-quantile group assignment."""
import numpy as np
import scipy.sparse as sp


def to_binary_csr(users, items, shape):
    M = sp.coo_matrix(
        (np.ones(len(users), dtype=np.float32), (users, items)),
        shape=shape,
        dtype=np.float32,
    ).tocsr()
    M.sum_duplicates()
    M.data[:] = 1.0
    return M


def make_val_split(R: sp.csr_matrix, frac: float = 0.1, seed: int = 2026, min_deg: int = 3):
    """Hold out max(1, round(frac*deg)) train items per user with deg >= min_deg.
    Returns (R_sub, V) with R_sub + V == R and R_sub * V == 0.
    """
    R = sp.csr_matrix(R)
    rng = np.random.default_rng(seed)
    keep_r, keep_c, val_r, val_c = [], [], [], []
    for u in range(R.shape[0]):
        cols = R.indices[R.indptr[u] : R.indptr[u + 1]]
        if len(cols) >= min_deg:
            k = max(1, int(round(frac * len(cols))))
            pick = rng.choice(len(cols), size=k, replace=False)
            m = np.zeros(len(cols), dtype=bool)
            m[pick] = True
            val_r.extend([u] * k)
            val_c.extend(cols[m].tolist())
            cols = cols[~m]
        keep_r.extend([u] * len(cols))
        keep_c.extend(cols.tolist())
    return (
        to_binary_csr(np.asarray(keep_r, dtype=np.int64), np.asarray(keep_c, dtype=np.int64), R.shape),
        to_binary_csr(np.asarray(val_r, dtype=np.int64), np.asarray(val_c, dtype=np.int64), R.shape),
    )


def assign_groups(deg: np.ndarray, G: int) -> np.ndarray:
    """Quantile-rank groups 0..G-1 (0 = lowest degree), near-equal sizes.
    Ties are broken by index (stable), so group sizes differ by at most 1.
    """
    deg = np.asarray(deg)
    if G <= 1:
        return np.zeros(len(deg), dtype=np.int64)
    ranks = np.argsort(np.argsort(deg, kind="stable"), kind="stable")
    return (ranks * G // len(deg)).astype(np.int64)

