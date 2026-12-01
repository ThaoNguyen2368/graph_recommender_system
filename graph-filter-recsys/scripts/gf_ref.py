"""CPU reference implementation (numpy/scipy) of the degree-group-adaptive
training-free graph filter and of the shared evaluator.

Purpose: ground truth for unit tests. The GPU (PyTorch) version you write for
real experiments must reproduce these numbers (see selftest.py). It is not
meant to be fast; it is meant to be obviously correct.
"""
import numpy as np
import scipy.sparse as sp


# ----------------------------------------------------------------- data utils
def read_interactions_txt(path):
    """LightGCN format: each line 'user item1 item2 ...'. Returns (users, items)."""
    users, items = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            u = int(parts[0])
            for it in parts[1:]:
                users.append(u)
                items.append(int(it))
    return np.asarray(users), np.asarray(items)


def to_binary_csr(users, items, shape):
    M = sp.coo_matrix((np.ones(len(users)), (users, items)), shape=shape).tocsr()
    M.sum_duplicates()
    M.data[:] = 1.0
    return M


def make_val_split(R, frac=0.1, seed=0, min_deg=3):
    """Hold out max(1, round(frac*deg)) train items per user with deg >= min_deg.
    Returns (R_sub, V) with R_sub + V == R and R_sub * V == 0."""
    R = sp.csr_matrix(R)
    rng = np.random.default_rng(seed)
    keep_r, keep_c, val_r, val_c = [], [], [], []
    for u in range(R.shape[0]):
        cols = R.indices[R.indptr[u]:R.indptr[u + 1]]
        if len(cols) >= min_deg:
            k = max(1, int(round(frac * len(cols))))
            pick = rng.choice(len(cols), size=k, replace=False)
            m = np.zeros(len(cols), bool)
            m[pick] = True
            val_r += [u] * k
            val_c += list(cols[m])
            cols = cols[~m]
        keep_r += [u] * len(cols)
        keep_c += list(cols)
    return (to_binary_csr(np.array(keep_r, int), np.array(keep_c, int), R.shape),
            to_binary_csr(np.array(val_r, int), np.array(val_c, int), R.shape))


def assign_groups(deg, G):
    """Quantile-rank groups 0..G-1 (0 = lowest degree), near-equal sizes.
    Ties are broken by index (stable), so group sizes differ by at most 1."""
    deg = np.asarray(deg)
    ranks = np.argsort(np.argsort(deg, kind="stable"), kind="stable")
    return (ranks * G // len(deg)).astype(int)


# --------------------------------------------------------------------- filter
class PolyFilterRef:
    """Builds Rn = Du^-a R Di^-(1-a); P = Rn^T Rn is never materialised."""

    def __init__(self, R, alpha, rescale=True, n_iter=200, seed=0):
        R = sp.csr_matrix(R, dtype=np.float64)
        du = np.asarray(R.sum(1)).ravel().clip(min=1)
        di = np.asarray(R.sum(0)).ravel().clip(min=1)
        self.Rn = (sp.diags(du ** -alpha) @ R @ sp.diags(di ** -(1.0 - alpha))).tocsr()
        self.RnT = self.Rn.T.tocsr()
        self.lam = self._power_iter(n_iter, seed) if rescale else 1.0

    def _power_iter(self, n_iter, seed):
        v = np.random.default_rng(seed).standard_normal(self.Rn.shape[1])
        lam = 1.0
        for _ in range(n_iter):
            v = v / np.linalg.norm(v)
            w = self.RnT @ (self.Rn @ v)
            lam = np.linalg.norm(w)
            v = w
        return lam

    def prop(self, X):
        """X: (B x I) dense -> X @ P / lam, via two sparse-dense products."""
        return (self.RnT @ (self.Rn @ X.T)).T / self.lam


class GroupedScorerRef:
    """params = {"user": {g: {"alpha","c2","c3"}}, "item": {h: {"gamma"}}}"""

    def __init__(self, R, user_groups, item_groups, params, rescale=True):
        self.R = sp.csr_matrix(R)
        self.ug, self.ig, self.params, self.rescale = user_groups, item_groups, params, rescale
        di = np.asarray(self.R.sum(0)).ravel().clip(min=1)
        gam = np.array([params["item"][h]["gamma"] for h in sorted(params["item"])])
        self.w = di ** -gam[item_groups]
        self._eng = {}

    def _engine(self, alpha):
        if alpha not in self._eng:
            self._eng[alpha] = PolyFilterRef(self.R, alpha, self.rescale)
        return self._eng[alpha]

    def score_batch(self, users):
        users = np.asarray(users)
        X = self.R[users].toarray()
        out = np.zeros_like(X, dtype=np.float64)
        ug = self.ug[users]
        for g in np.unique(ug):
            m = ug == g
            p = self.params["user"][int(g)]
            eng = self._engine(p["alpha"])
            x1 = eng.prop(X[m])
            x2 = eng.prop(x1) if (p["c2"] or p["c3"]) else np.zeros_like(x1)
            x3 = eng.prop(x2) if p["c3"] else np.zeros_like(x1)
            out[m] = x1 + p["c2"] * x2 + p["c3"] * x3
        return out * self.w[None, :]


# ------------------------------------------------------------------- evaluator
def eval_batch(scores, train_mask, test_rel, K=20):
    """scores/train_mask/test_rel: (B x I). Returns recall, ndcg, valid, topk."""
    s = np.where(train_mask.astype(bool), -np.inf, scores)
    idx = np.argpartition(-s, K - 1, axis=1)[:, :K]
    order = np.argsort(-np.take_along_axis(s, idx, 1), axis=1, kind="stable")
    topk = np.take_along_axis(idx, order, 1)
    hit = np.take_along_axis(test_rel, topk, 1).astype(float)
    n_rel = test_rel.sum(1)
    recall = hit.sum(1) / np.maximum(n_rel, 1)
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    dcg = (hit * disc).sum(1)
    idcg = np.cumsum(disc)[np.maximum(np.minimum(n_rel, K).astype(int) - 1, 0)]
    return recall, dcg / idcg, n_rel > 0, topk


def item_group_recall(topk, test_rel, item_groups, G):
    """Per-user recall restricted to each item group. Returns (recall BxG, valid BxG).
    Ranking is over all items; only the hit counting is restricted."""
    B = topk.shape[0]
    rec, valid = np.zeros((B, G)), np.zeros((B, G), bool)
    hit = np.take_along_axis(test_rel, topk, 1).astype(float)
    ig_top = item_groups[topk]
    for h in range(G):
        n_h = (test_rel * (item_groups == h)[None, :]).sum(1)
        rec[:, h] = (hit * (ig_top == h)).sum(1) / np.maximum(n_h, 1)
        valid[:, h] = n_h > 0
    return rec, valid


def arp(topk, item_deg):
    """Average recommendation popularity: mean item degree over recommended items."""
    return float(item_deg[topk].mean())


def coverage(topk_all, n_items):
    return len(np.unique(topk_all)) / n_items


def paired_bootstrap(a, b, n=1000, seed=0):
    """Mean difference a-b over users with 95% percentile CI."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
