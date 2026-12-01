"""Simple non-neural baselines: MostPop and block-wise cosine ItemKNN."""
import numpy as np
import scipy.sparse as sp
import torch


class MostPopScorer:
    """Ranks items by training interaction degree (global popularity)."""

    def __init__(self, R_train: sp.csr_matrix, device="cpu"):
        di = np.asarray(R_train.sum(0), dtype=np.float32).ravel()
        self.pop = torch.from_numpy(di).to(device)

    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        return self.pop.unsqueeze(0).expand(len(users), -1)


class ItemKNNScorer:
    """Block-wise cosine ItemKNN keeping top-k neighbors per item without dense I x I matrix."""

    def __init__(self, R_train: sp.csr_matrix, k: int = 100, block_size: int = 2048):
        self.R = sp.csr_matrix(R_train, dtype=np.float32)
        _, n_items = self.R.shape
        self.k = min(k, n_items)

        col_norms = np.sqrt(np.asarray(self.R.power(2).sum(0)).ravel()).clip(min=1e-12)
        R_norm = self.R @ sp.diags(1.0 / col_norms, format="csr")
        R_norm_T = R_norm.T.tocsr()

        rows, cols, vals = [], [], []
        for start in range(0, n_items, block_size):
            end = min(start + block_size, n_items)
            S_blk = (R_norm_T[start:end] @ R_norm).tocsr()
            indptr = S_blk.indptr
            indices = S_blk.indices
            data = S_blk.data
            for local_i in range(end - start):
                global_i = start + local_i
                p0, p1 = indptr[local_i], indptr[local_i + 1]
                if p0 == p1:
                    continue
                c = indices[p0:p1]
                v = data[p0:p1]
                keep = (c != global_i) & (v > 0)
                if not keep.any():
                    continue
                c = c[keep]
                v = v[keep]
                if len(v) > self.k:
                    top_idx = np.argpartition(-v, self.k - 1)[: self.k]
                    c = c[top_idx]
                    v = v[top_idx]
                rows.append(np.full(len(c), global_i, dtype=np.int32))
                cols.append(c.astype(np.int32))
                vals.append(v.astype(np.float32))

        if rows:
            r_all = np.concatenate(rows)
            c_all = np.concatenate(cols)
            v_all = np.concatenate(vals)
            # W[j, i] = sim(i, j) so r_u @ W gives score for item i
            self.W = sp.csr_matrix((v_all, (c_all, r_all)), shape=(n_items, n_items), dtype=np.float32)
        else:
            self.W = sp.csr_matrix((n_items, n_items), dtype=np.float32)

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        return (self.R[users] @ self.W).toarray()
