"""Mandatory D3 tests: dense/sparse equivalence, spectrum, determinism, and gf_ref parity."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gf_ref import GroupedScorerRef, PolyFilterRef, assign_groups, to_binary_csr

from src.models.poly_filter import GroupedScorer, PolyFilterEngine


def _synth(U=50, I=80, seed=0):
    rng = np.random.default_rng(seed)
    pop = 1.0 / np.arange(1, I + 1) ** 0.8
    pop /= pop.sum()
    rows, cols = [], []
    for u in range(U):
        k = int(rng.integers(4, 25))
        c = rng.choice(I, size=k, replace=False, p=pop)
        rows.extend([u] * k)
        cols.extend(c.tolist())
    return to_binary_csr(np.asarray(rows), np.asarray(cols), (U, I))


def test_dense_vs_sparse_poly_engine():
    R = _synth()
    X_np = np.random.default_rng(2).random((7, R.shape[1]), dtype=np.float32)
    X_t = torch.from_numpy(X_np)
    for alpha in (0.0, 0.5, 0.8, 1.0):
        eng_ref = PolyFilterRef(R, alpha, rescale=False)
        P_dense = eng_ref.Rn.T.toarray() @ eng_ref.Rn.toarray()
        eng_pt = PolyFilterEngine(R, alpha, rescale=False, device="cpu")
        out_pt = eng_pt.prop(X_t).numpy()
        assert np.allclose(out_pt, X_np @ P_dense, atol=1e-5, rtol=1e-4)


def test_spectrum_bounds():
    R = _synth()
    eng_sym = PolyFilterEngine(R, 0.5, rescale=False, device="cpu", iters=300)
    lam_sym = eng_sym._power_iter(iters=300, seed=0)
    assert abs(lam_sym - 1.0) < 1e-3, f"Expected lambda_max ~ 1.0 for alpha=0.5, got {lam_sym}"

    eng_raw = PolyFilterEngine(R, 0.2, rescale=False, device="cpu", iters=300)
    raw_lam = eng_raw._power_iter(iters=300, seed=0)
    eng_scaled = PolyFilterEngine(R, 0.2, rescale=True, device="cpu", iters=300)
    assert abs(raw_lam / eng_scaled.lam - 1.0) < 1e-3


def test_grouped_scorer_matches_gf_ref():
    R = _synth()
    U, _ = R.shape
    ug = assign_groups(np.asarray(R.sum(1)).ravel(), 3)
    ig = assign_groups(np.asarray(R.sum(0)).ravel(), 3)
    params = {
        "user": {
            0: {"alpha": 0.2, "c2": 0.5, "c3": 0.1},
            1: {"alpha": 0.5, "c2": 0.3, "c3": 0.0},
            2: {"alpha": 0.8, "c2": 0.0, "c3": 0.2},
        },
        "item": {
            0: {"gamma": 0.1},
            1: {"gamma": 0.3},
            2: {"gamma": 0.5},
        },
    }
    ref = GroupedScorerRef(R, ug, ig, params, rescale=True)
    pt = GroupedScorer(R, ug, ig, params, device="cpu", rescale=True)
    users = np.arange(U)
    s_ref = ref.score_batch(users)
    s_pt = pt.score_batch(users).numpy()
    assert np.allclose(s_pt, s_ref, atol=1e-4, rtol=1e-3)


def test_determinism():
    R = _synth()
    U, _ = R.shape
    ug = assign_groups(np.asarray(R.sum(1)).ravel(), 3)
    ig = assign_groups(np.asarray(R.sum(0)).ravel(), 3)
    params = {
        "user": {g: {"alpha": 0.5, "c2": 0.3, "c3": 0.1} for g in range(3)},
        "item": {h: {"gamma": 0.2} for h in range(3)},
    }
    s1 = GroupedScorer(R, ug, ig, params, device="cpu").score_batch(np.arange(U)).numpy()
    s2 = GroupedScorer(R, ug, ig, params, device="cpu").score_batch(np.arange(U)).numpy()
    assert np.allclose(s1, s2, atol=1e-6)

