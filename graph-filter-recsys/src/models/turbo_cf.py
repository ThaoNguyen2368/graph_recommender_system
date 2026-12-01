"""Turbo-CF (arXiv 2404.14243): polynomial graph filter with Hadamard power P_bar = P_tilde^{o s}.

Note on memory / scalability (Section 8.2 & confirm.md):
- Order 1 (c2=0, c3=0): computed via column blocks of P_tilde = Rn^T Rn[:, blk], raised
  element-wise to power s, without ever materializing the full dense I x I matrix.
  This works even on Amazon-Book (91.6k items).
- Order 2-3 (c2 != 0 or c3 != 0): requires dense P_bar (I x I) because Hadamard power
  does not factorize as a sparse chain. Runs on Gowalla/Yelp2018; skipped with explicit
  OOM note on Amazon-Book (91.6k^2 * 4B ~ 33.6 GB).
"""
import numpy as np
import scipy.sparse as sp
import torch

from src.eval.metrics import _metrics_from_topk
from src.models.poly_filter import to_torch_csr


class TurboCFScorer:
    """True Turbo-CF with element-wise Hadamard power s on P_tilde = Rn^T Rn."""

    def __init__(
        self,
        R_train: sp.csr_matrix,
        alpha: float = 0.5,
        s: float = 1.0,
        c2: float = 0.0,
        c3: float = 0.0,
        device="cpu",
        block_size: int = 2048,
        max_dense_items: int = 50000,
    ):
        self.R = sp.csr_matrix(R_train, dtype=np.float32)
        self.device = torch.device(device)
        self.alpha = float(alpha)
        self.s = float(s)
        self.c2 = float(c2)
        self.c3 = float(c3)
        self.block_size = int(block_size)
        _, n_items = self.R.shape

        du = np.asarray(self.R.sum(1)).ravel().clip(min=1.0)
        di = np.asarray(self.R.sum(0)).ravel().clip(min=1.0)
        self.Rn = (sp.diags(du ** -self.alpha) @ self.R @ sp.diags(di ** -(1.0 - self.alpha))).tocsc()
        self.RnT_sp = self.Rn.T.tocsr()
        self.RnT_torch = to_torch_csr(self.RnT_sp, self.device)

        self.P_bar = None
        if self.c2 != 0.0 or self.c3 != 0.0:
            if n_items > max_dense_items:
                raise MemoryError(
                    f"Turbo-CF order 2-3 requires dense {n_items}x{n_items} P_bar "
                    f"(~{n_items*n_items*4/(1024**3):.1f} GB > budget); use order 1 (c2=c3=0)."
                )
            P_dense = torch.empty((n_items, n_items), device=self.device, dtype=torch.float32)
            for start in range(0, n_items, self.block_size):
                end = min(start + self.block_size, n_items)
                blk_in = torch.from_numpy(self.Rn[:, start:end].toarray().astype(np.float32)).to(self.device)
                blk = torch.sparse.mm(self.RnT_torch, blk_in)
                if self.s != 1.0:
                    blk = blk.clamp(min=0.0).pow(self.s)
                P_dense[:, start:end] = blk
            self.P_bar = P_dense

    @torch.no_grad()
    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        X_t = torch.from_numpy(self.R[users].toarray().astype(np.float32)).to(self.device)
        n_b, n_items = X_t.shape

        if self.P_bar is not None:
            x1 = X_t @ self.P_bar
            out = x1
            if self.c2 != 0.0 or self.c3 != 0.0:
                x2 = x1 @ self.P_bar
                if self.c2 != 0.0:
                    out = out + self.c2 * x2
                if self.c3 != 0.0:
                    x3 = x2 @ self.P_bar
                    out = out + self.c3 * x3
            return out

        out = torch.empty((n_b, n_items), device=self.device, dtype=torch.float32)
        for start in range(0, n_items, self.block_size):
            end = min(start + self.block_size, n_items)
            blk_in = torch.from_numpy(self.Rn[:, start:end].toarray().astype(np.float32)).to(self.device)
            blk = torch.sparse.mm(self.RnT_torch, blk_in)
            if self.s != 1.0:
                blk = blk.clamp(min=0.0).pow(self.s)
            out[:, start:end] = X_t @ blk
        return out


@torch.no_grad()
def evaluate_turbocf_order1_blockwise(
    R_train: sp.csr_matrix,
    test_csr: sp.csr_matrix,
    alpha: float,
    s_list,
    K: int = 20,
    user_groups: np.ndarray = None,
    item_groups: np.ndarray = None,
    device="cpu",
    block_size: int = 4096,
    user_batch_size: int = 4096,
    extra_ks=(10, 50),
):
    """Exact column-block evaluation for Order-1 Turbo-CF across multiple s values in ONE pass per block."""
    R_train = sp.csr_matrix(R_train, dtype=np.float32)
    test_csr = sp.csr_matrix(test_csr, dtype=np.float32)
    n_users, n_items = R_train.shape
    dev = torch.device(device)

    if user_groups is None:
        user_groups = np.zeros(n_users, dtype=np.int64)
    if item_groups is None:
        item_groups = np.zeros(n_items, dtype=np.int64)
    n_ug = int(user_groups.max()) + 1
    n_ig = int(item_groups.max()) + 1

    ks = sorted(set([K] + list(extra_ks or [])))
    max_k = min(max(ks), n_items)
    item_deg = np.asarray(R_train.sum(0)).ravel()

    du = np.asarray(R_train.sum(1)).ravel().clip(min=1.0)
    di = np.asarray(R_train.sum(0)).ravel().clip(min=1.0)
    Rn = (sp.diags(du ** -float(alpha)) @ R_train @ sp.diags(di ** -(1.0 - float(alpha)))).tocsc()
    RnT_torch = to_torch_csr(Rn.T.tocsr(), dev)
    R_train_torch = to_torch_csr(R_train, dev)

    s_vals = [float(sv) for sv in s_list]
    top_vals = {sv: torch.full((n_users, max_k), float("-inf"), device=dev) for sv in s_vals}
    top_inds = {sv: torch.zeros((n_users, max_k), dtype=torch.long, device=dev) for sv in s_vals}

    R_train_csc = R_train.tocsc()
    for start in range(0, n_items, block_size):
        end = min(start + block_size, n_items)
        blk_len = end - start
        k_blk = min(max_k, blk_len)
        blk_in = torch.from_numpy(Rn[:, start:end].toarray().astype(np.float32)).to(dev)
        P_blk = torch.sparse.mm(RnT_torch, blk_in)  # (I, blk_len)
        tr_blk_full = torch.from_numpy(R_train_csc[:, start:end].toarray().astype(bool)).to(dev)

        for sv in s_vals:
            P_s = P_blk if sv == 1.0 else P_blk.clamp(min=0.0).pow(sv)
            sc_all = torch.sparse.mm(R_train_torch, P_s)  # (U, blk_len)
            sc_all = sc_all.masked_fill(tr_blk_full, float("-inf"))
            bv, bi = sc_all.topk(k_blk, dim=1)
            bi = bi + start

            comb_v = torch.cat([top_vals[sv], bv], dim=1)
            comb_i = torch.cat([top_inds[sv], bi], dim=1)
            nv, npos = comb_v.topk(max_k, dim=1)
            top_vals[sv] = nv
            top_inds[sv] = comb_i.gather(1, npos)
        del P_blk, tr_blk_full

    # Compute exact metrics from top_inds[sv]
    n_rel_all = np.asarray(test_csr.sum(1)).ravel()
    valid_mask = n_rel_all > 0
    n_valid = int(valid_mask.sum())

    results_by_s = {}
    for sv in s_vals:
        topk_all = top_inds[sv].cpu().numpy()
        # Gather hits from sparse test_csr
        hit_max = np.zeros((n_users, max_k), dtype=np.float64)
        for u in range(n_users):
            if not valid_mask[u]:
                continue
            t_set = set(test_csr.indices[test_csr.indptr[u] : test_csr.indptr[u + 1]])
            for j in range(max_k):
                if topk_all[u, j] in t_set:
                    hit_max[u, j] = 1.0

        res = {"K": K, "n_users": int(n_users), "n_valid_users": n_valid}
        all_rec = {}
        all_ndcg = {}
        for k in ks:
            rk, nk = _metrics_from_topk(hit_max, n_rel_all, min(k, max_k))
            all_rec[k] = rk
            all_ndcg[k] = nk
            res[f"Recall@{k}"] = float(rk[valid_mask].mean()) if n_valid > 0 else 0.0
            res[f"NDCG@{k}"] = float(nk[valid_mask].mean()) if n_valid > 0 else 0.0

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

        topk_main = topk_all[:, :K]
        hit_k = hit_max[:, :K]
        ig_top = item_groups[topk_main]
        ig_rec = np.zeros((n_users, n_ig), dtype=np.float64)
        ig_valid = np.zeros((n_users, n_ig), dtype=bool)
        for u in range(n_users):
            t_cols = test_csr.indices[test_csr.indptr[u] : test_csr.indptr[u + 1]]
            if len(t_cols) == 0:
                continue
            t_ig = item_groups[t_cols]
            for h in range(n_ig):
                n_h = int((t_ig == h).sum())
                if n_h > 0:
                    ig_valid[u, h] = True
                    ig_rec[u, h] = float((hit_k[u] * (ig_top[u] == h)).sum() / n_h)

        ig_metrics = {}
        for h in range(n_ig):
            m = ig_valid[:, h]
            cnt = int(m.sum())
            ig_metrics[str(h)] = {"n_valid_users": cnt, f"Recall@{K}": float(ig_rec[m, h].mean()) if cnt > 0 else 0.0}
        res["item_groups"] = ig_metrics

        if n_valid > 0:
            topk_valid = topk_main[valid_mask]
            res[f"ARP@{K}"] = float(item_deg[topk_valid].mean())
            unique_rec = np.unique(topk_valid)
            res[f"ItemCoverage@{K}"] = float(len(unique_rec) / n_items)
            tail_items = np.where(item_groups == 0)[0]
            res[f"TailCoverage@{K}"] = float(np.isin(unique_rec, tail_items).sum() / len(tail_items)) if len(tail_items) > 0 else 0.0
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
        results_by_s[sv] = res
    return results_by_s
