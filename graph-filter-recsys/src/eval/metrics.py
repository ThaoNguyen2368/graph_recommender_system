"""Shared evaluator for all recommendation methods."""
import numpy as np
import scipy.sparse as sp
import torch


def eval_batch(scores: torch.Tensor, train_mask: torch.Tensor, test_rel: torch.Tensor, K: int = 20):
    """Reference PyTorch batch evaluator.
    scores, train_mask, test_rel: (B, I) tensors; test_rel dense {0, 1}.
    Returns recall (B,), ndcg (B,), valid (B,), topk (B, K).
    """
    scores = scores.masked_fill(train_mask.bool(), float("-inf"))
    topk = scores.topk(K, dim=1).indices
    hit = test_rel.gather(1, topk).float()
    n_rel = test_rel.sum(1)
    recall = hit.sum(1) / n_rel.clamp(min=1)
    disc = 1.0 / torch.log2(torch.arange(2, K + 2, device=scores.device).float())
    dcg = (hit * disc).sum(1)
    idcg_tab = torch.cumsum(disc, 0)
    idcg = idcg_tab[(n_rel.clamp(max=K).long() - 1).clamp(min=0)]
    ndcg = dcg / idcg
    return recall, ndcg, n_rel > 0, topk


def _metrics_from_topk(hit: np.ndarray, n_rel: np.ndarray, K: int):
    hit_k = hit[:, :K]
    rec = hit_k.sum(1) / np.maximum(n_rel, 1)
    disc = 1.0 / np.log2(np.arange(2, K + 2, dtype=np.float64))
    dcg = (hit_k * disc).sum(1)
    idcg_tab = np.cumsum(disc)
    idx = np.maximum(np.minimum(n_rel, K).astype(np.int64) - 1, 0)
    idcg = idcg_tab[idx]
    ndcg = dcg / idcg
    return rec, ndcg


def evaluate(
    scorer,
    R_train: sp.csr_matrix,
    test_csr: sp.csr_matrix,
    K: int = 20,
    user_groups: np.ndarray = None,
    item_groups: np.ndarray = None,
    batch_size: int = 512,
    extra_ks=(10, 50),
) -> dict:
    """Evaluate any scorer with `score_batch(users) -> Tensor/ndarray (B, I)`."""
    R_train = sp.csr_matrix(R_train)
    test_csr = sp.csr_matrix(test_csr)
    n_users, n_items = R_train.shape

    if user_groups is None:
        user_groups = np.zeros(n_users, dtype=np.int64)
    if item_groups is None:
        item_groups = np.zeros(n_items, dtype=np.int64)

    n_ug = int(user_groups.max()) + 1
    n_ig = int(item_groups.max()) + 1

    ks = sorted(set([K] + list(extra_ks or [])))
    max_k = min(max(ks), n_items)

    item_deg = np.asarray(R_train.sum(0)).ravel()

    all_rec = {k: np.zeros(n_users, dtype=np.float64) for k in ks}
    all_ndcg = {k: np.zeros(n_users, dtype=np.float64) for k in ks}
    valid_mask = np.zeros(n_users, dtype=bool)
    topk_main = np.zeros((n_users, K), dtype=np.int64)

    ig_rec = np.zeros((n_users, n_ig), dtype=np.float64)
    ig_valid = np.zeros((n_users, n_ig), dtype=bool)

    for start in range(0, n_users, batch_size):
        end = min(start + batch_size, n_users)
        users = np.arange(start, end)
        scores = scorer.score_batch(users)
        if not isinstance(scores, torch.Tensor):
            scores = torch.as_tensor(scores, dtype=torch.float32)

        device = scores.device
        # Mask training items directly from sparse CSR (no dense B x I train_mask)
        tr_sub = R_train[start:end]
        r_tr, c_tr = tr_sub.nonzero()
        if len(r_tr) > 0:
            scores = scores.clone()
            scores[
                torch.from_numpy(r_tr.astype(np.int64)).to(device),
                torch.from_numpy(c_tr.astype(np.int64)).to(device),
            ] = float("-inf")

        topk_max_np = scores.topk(max_k, dim=1).indices.detach().cpu().numpy()
        del scores
        topk_main[start:end] = topk_max_np[:, :K]

        # Compute hits and item-group recall directly from sparse test_csr rows
        b_len = end - start
        hit_max = np.zeros((b_len, max_k), dtype=np.float64)
        n_rel_b = np.zeros(b_len, dtype=np.float64)
        hit_k = np.zeros((b_len, K), dtype=np.float64)
        ig_top = item_groups[topk_main[start:end]]

        for local_u, u in enumerate(range(start, end)):
            t_cols = test_csr.indices[test_csr.indptr[u] : test_csr.indptr[u + 1]]
            n_rel_u = len(t_cols)
            n_rel_b[local_u] = n_rel_u
            if n_rel_u == 0:
                continue
            t_set = set(t_cols.tolist())
            for j in range(max_k):
                if topk_max_np[local_u, j] in t_set:
                    hit_max[local_u, j] = 1.0
            hit_k[local_u] = hit_max[local_u, :K]
            t_ig = item_groups[t_cols]
            for h in range(n_ig):
                n_h = int((t_ig == h).sum())
                if n_h > 0:
                    ig_valid[u, h] = True
                    ig_rec[u, h] = float((hit_k[local_u] * (ig_top[local_u] == h)).sum() / n_h)

        valid_mask[start:end] = n_rel_b > 0
        for k in ks:
            rk, nk = _metrics_from_topk(hit_max, n_rel_b, min(k, max_k))
            all_rec[k][start:end] = rk
            all_ndcg[k][start:end] = nk

    n_valid = int(valid_mask.sum())
    res = {
        "K": K,
        "n_users": int(n_users),
        "n_valid_users": n_valid,
    }
    for k in ks:
        res[f"Recall@{k}"] = float(all_rec[k][valid_mask].mean()) if n_valid > 0 else 0.0
        res[f"NDCG@{k}"] = float(all_ndcg[k][valid_mask].mean()) if n_valid > 0 else 0.0

    # User-group metrics at main K
    ug_metrics = {}
    for g in range(n_ug):
        m = valid_mask & (user_groups == g)
        cnt = int(m.sum())
        ug_metrics[str(g)] = {
            "n_users": cnt,
            f"Recall@{K}": float(all_rec[K][m].mean()) if cnt > 0 else 0.0,
            f"NDCG@{K}": float(all_ndcg[K][m].mean()) if cnt > 0 else 0.0,
        }
    res["user_groups"] = ug_metrics

    # Item-group recall at main K
    ig_metrics = {}
    for h in range(n_ig):
        m = ig_valid[:, h]
        cnt = int(m.sum())
        ig_metrics[str(h)] = {
            "n_valid_users": cnt,
            f"Recall@{K}": float(ig_rec[m, h].mean()) if cnt > 0 else 0.0,
        }
    res["item_groups"] = ig_metrics

    # Popularity and coverage metrics over valid users
    if n_valid > 0:
        topk_valid = topk_main[valid_mask]
        res[f"ARP@{K}"] = float(item_deg[topk_valid].mean())
        unique_rec = np.unique(topk_valid)
        res[f"ItemCoverage@{K}"] = float(len(unique_rec) / n_items)
        tail_items = np.where(item_groups == 0)[0]
        if len(tail_items) > 0:
            tail_hit_cnt = int(np.isin(unique_rec, tail_items).sum())
            res[f"TailCoverage@{K}"] = float(tail_hit_cnt / len(tail_items))
        else:
            res[f"TailCoverage@{K}"] = 0.0
    else:
        res[f"ARP@{K}"] = 0.0
        res[f"ItemCoverage@{K}"] = 0.0
        res[f"TailCoverage@{K}"] = 0.0

    res["_per_user"] = {
        "recall": all_rec[K],
        "ndcg": all_ndcg[K],
        "valid": valid_mask,
        "tail_recall": ig_rec[:, 0],
        "tail_valid": ig_valid[:, 0],
    }
    return res

