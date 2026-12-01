"""Run: python scripts/selftest.py   (must pass before any long experiment).

Also the template for validating the PyTorch/GPU implementation: feed the same
small inputs to both and assert allclose against gf_ref.
"""
import numpy as np
from gf_ref import (PolyFilterRef, GroupedScorerRef, assign_groups, eval_batch,
                    make_val_split, paired_bootstrap, to_binary_csr)


def synth(U=60, I=90, seed=0):
    rng = np.random.default_rng(seed)
    pop = 1.0 / np.arange(1, I + 1) ** 0.8
    pop /= pop.sum()
    rows, cols = [], []
    for u in range(U):
        k = rng.integers(4, 25)
        c = rng.choice(I, size=k, replace=False, p=pop)
        rows += [u] * k
        cols += list(c)
    return to_binary_csr(np.array(rows), np.array(cols), (U, I))


def test_metric_by_hand():
    test = np.array([[0, 1, 0, 1, 0, 0]])
    scores = np.array([[0.1, 0.5, 0.2, 0.9, 0.0, 0.3]])      # top-3 = [3, 1, 5]
    r, n, _, top = eval_batch(scores, np.zeros_like(test), test, K=3)
    assert list(top[0]) == [3, 1, 5]
    assert np.isclose(r[0], 1.0) and np.isclose(n[0], 1.0)    # DCG == IDCG
    scores2 = np.array([[0.1, 0.5, 0.2, 0.9, 0.0, 0.7]])      # top-3 = [3, 5, 1]
    r2, n2, _, _ = eval_batch(scores2, np.zeros_like(test), test, K=3)
    assert np.isclose(r2[0], 1.0)
    assert np.isclose(n2[0], (1 + 0.5) / (1 + 1 / np.log2(3)))


def test_mask():
    X = synth()[:10].toarray()
    scores = np.random.default_rng(1).random(X.shape)
    _, _, _, top = eval_batch(scores, X, np.zeros_like(X), K=20)
    assert X[np.arange(10)[:, None], top].sum() == 0


def test_dense_vs_sparse():
    R = synth()
    for a in (0.0, 0.5, 0.8, 1.0):
        eng = PolyFilterRef(R, a, rescale=False)
        P = eng.Rn.T.toarray() @ eng.Rn.toarray()           # dense I x I: tiny graph only
        X = np.random.default_rng(2).random((7, R.shape[1]))
        assert np.allclose(eng.prop(X), X @ P)


def test_spectrum():
    R = synth()
    lam = PolyFilterRef(R, 0.5, rescale=False)._power_iter(500, 0)
    assert abs(lam - 1.0) < 1e-2, lam                         # symmetric norm => lambda_max = 1
    raw = PolyFilterRef(R, 0.2, rescale=False)._power_iter(500, 0)
    scaled = PolyFilterRef(R, 0.2, rescale=True, n_iter=500)
    assert abs(raw / scaled.lam - 1.0) < 1e-2                 # rescale divides by lambda_max


def test_groups():
    deg = np.random.default_rng(3).integers(0, 50, 101)
    g = assign_groups(deg, 3)
    sizes = np.bincount(g)
    assert sizes.sum() == 101 and sizes.max() - sizes.min() <= 1
    assert deg[g == 0].max() <= deg[g == 2].min()             # monotone in degree


def test_split_no_leak():
    R = synth()
    Rs, V = make_val_split(R, 0.1, seed=0)
    assert Rs.multiply(V).nnz == 0
    assert abs(Rs + V - R).sum() == 0


def test_grouped_equals_global_when_params_equal():
    R = synth()
    U, _ = R.shape
    ug = assign_groups(np.asarray(R.sum(1)).ravel(), 3)
    ig = assign_groups(np.asarray(R.sum(0)).ravel(), 3)
    p = {"alpha": 0.6, "c2": 0.3, "c3": 0.1}
    params = {"user": {g: dict(p) for g in range(3)}, "item": {h: {"gamma": 0.2} for h in range(3)}}
    s = GroupedScorerRef(R, ug, ig, params).score_batch(np.arange(U))
    eng = PolyFilterRef(R, 0.6)
    X = R.toarray()
    x1 = eng.prop(X)
    x2 = eng.prop(x1)
    x3 = eng.prop(x2)
    di = np.asarray(R.sum(0)).ravel().clip(min=1)
    assert np.allclose(s, (x1 + 0.3 * x2 + 0.1 * x3) * di ** -0.2)


def test_bootstrap_sanity():
    a = np.random.default_rng(0).random(500) + 0.05
    b = np.random.default_rng(1).random(500)
    m, lo, hi = paired_bootstrap(a, b, n=200)
    assert lo <= m <= hi and lo > 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
