"""Mandatory D1 unit tests (metric, mask, groups, split no-leakage)."""
import numpy as np
import scipy.sparse as sp
import torch

from src.data.splits import assign_groups, make_val_split, to_binary_csr
from src.eval.metrics import eval_batch, evaluate


def _synth(U=40, I=60, seed=0):
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for u in range(U):
        k = int(rng.integers(4, 20))
        c = rng.choice(I, size=k, replace=False)
        rows.extend([u] * k)
        cols.extend(c.tolist())
    return to_binary_csr(np.asarray(rows), np.asarray(cols), (U, I))


def test_metric_by_hand():
    test = torch.tensor([[0, 1, 0, 1, 0, 0]], dtype=torch.float32)
    scores = torch.tensor([[0.1, 0.5, 0.2, 0.9, 0.0, 0.3]], dtype=torch.float32)
    r, n, valid, top = eval_batch(scores, torch.zeros_like(test), test, K=3)
    assert top[0].tolist() == [3, 1, 5]
    assert bool(valid[0]) is True
    assert np.isclose(r[0].item(), 1.0)
    assert np.isclose(n[0].item(), 1.0)

    scores2 = torch.tensor([[0.1, 0.5, 0.2, 0.9, 0.0, 0.7]], dtype=torch.float32)
    r2, n2, _, _ = eval_batch(scores2, torch.zeros_like(test), test, K=3)
    assert np.isclose(r2[0].item(), 1.0)
    assert np.isclose(n2[0].item(), (1.0 + 0.5) / (1.0 + 1.0 / np.log2(3)))


def test_mask_no_train_items():
    R = _synth()
    train_dense = torch.from_numpy(R[:10].toarray())
    scores = torch.rand_like(train_dense)
    _, _, _, topk = eval_batch(scores, train_dense, torch.zeros_like(train_dense), K=20)
    picked = train_dense[torch.arange(10)[:, None], topk]
    assert picked.sum().item() == 0.0


def test_groups_partition_and_monotone():
    deg = np.random.default_rng(7).integers(0, 100, size=101)
    g = assign_groups(deg, 3)
    sizes = np.bincount(g)
    assert len(sizes) == 3
    assert sizes.sum() == 101
    assert sizes.max() - sizes.min() <= 1
    assert deg[g == 0].max() <= deg[g == 1].min()
    assert deg[g == 1].max() <= deg[g == 2].min()


def test_split_no_leakage():
    R = _synth()
    R_sub, V = make_val_split(R, frac=0.1, seed=42, min_deg=3)
    assert R_sub.multiply(V).nnz == 0
    assert abs(R_sub + V - R).sum() == 0


def test_evaluate_pipeline_consistency():
    R = _synth(U=30, I=50, seed=1)
    R_sub, V = make_val_split(R, frac=0.2, seed=1, min_deg=3)
    ug = assign_groups(np.asarray(R_sub.sum(1)).ravel(), 3)
    ig = assign_groups(np.asarray(R_sub.sum(0)).ravel(), 3)

    class _DummyScorer:
        def __init__(self, n_items):
            self.rng = np.random.default_rng(99)
            self.n_items = n_items

        def score_batch(self, users):
            return self.rng.random((len(users), self.n_items), dtype=np.float32)

    res = evaluate(_DummyScorer(R.shape[1]), R_sub, V, K=10, user_groups=ug, item_groups=ig, batch_size=8, extra_ks=(20,))
    assert 0.0 <= res["Recall@10"] <= 1.0
    assert 0.0 <= res["NDCG@10"] <= 1.0
    assert 0.0 <= res["ItemCoverage@10"] <= 1.0
    assert res["_per_user"]["ndcg"].shape == (30,)

