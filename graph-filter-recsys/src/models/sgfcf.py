"""SGFCF / IGF (KDD 2024: How Powerful is Graph Filtering for Recommendation) adapted from external/sgfcf.

Computes user/item homophilic ratios cleanly via sparse matrices without materializing U x I dense score matrices.
"""
import numpy as np
import scipy.sparse as sp
import torch

from src.models.poly_filter import csr_rows_to_dense, to_torch_csr


def compute_homophilic_ratios(R_csr: sp.csr_matrix, max_sample_items: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Compute homophilic ratio for each user and item (fraction of neighbor pairs sharing >=1 co-interaction).
    Uses R @ R^T for items and R^T @ R for users? Actually per external/sgfcf/sgfcf.py:
    for user u with neighbors N(u), ratio_u = #{(i,j) in N(u), i!=j : co-occur in another user} / (|N(u)|*(|N(u)|-1)).
    Note: (R^T R)_{ij} >= 2 means i and j share at least 1 other user besides u!
    """
    R_csr = sp.csr_matrix(R_csr, dtype=np.float32)
    R_csc = R_csr.tocsc()
    n_users, n_items = R_csr.shape

    # Compute homophilic ratio via sparse matrix co-occurrence counts efficiently
    # For user u: count pairs (i, j) in N(u) with (R^T R)_{ij} > 1.
    # For scalability on large graphs, compute on subsampled neighbor sets if deg > max_sample_items.
    R_bin = R_csr.copy()
    R_bin.data[:] = 1.0

    # User homophilic ratio
    homo_u = np.zeros(n_users, dtype=np.float32)
    RtR_bin = (R_bin.T @ R_bin).tocsr()
    # A pair (i, j) shares >= 1 other user iff RtR_bin[i, j] >= 2
    RtR_ge2 = RtR_bin.copy()
    RtR_ge2.data = (RtR_ge2.data >= 2).astype(np.float32)
    RtR_ge2.eliminate_zeros()
    RtR_ge2.setdiag(0)
    RtR_ge2.eliminate_zeros()
    # For each user u: r_u @ RtR_ge2 @ r_u^T counts ordered pairs (i, j) in N(u) sharing >= 1 other user!
    du = np.asarray(R_bin.sum(1)).ravel()
    user_pairs = np.asarray((R_bin.multiply(R_bin @ RtR_ge2)).sum(1)).ravel()
    valid_u = du > 1
    homo_u[valid_u] = user_pairs[valid_u] / (du[valid_u] * (du[valid_u] - 1.0))

    # Item homophilic ratio
    homo_i = np.zeros(n_items, dtype=np.float32)
    RRt_bin = (R_bin @ R_bin.T).tocsr()
    RRt_ge2 = RRt_bin.copy()
    RRt_ge2.data = (RRt_ge2.data >= 2).astype(np.float32)
    RRt_ge2.eliminate_zeros()
    RRt_ge2.setdiag(0)
    RRt_ge2.eliminate_zeros()
    di = np.asarray(R_bin.sum(0)).ravel()
    item_pairs = np.asarray((R_bin.T.multiply(R_bin.T @ RRt_ge2)).sum(1)).ravel()
    valid_i = di > 1
    homo_i[valid_i] = item_pairs[valid_i] / (di[valid_i] * (di[valid_i] - 1.0))

    return homo_u, homo_i


class SGFCFScorer:
    """SGFCF / IGF: G^2N normalization + homophilic-ratio personalized spectral filter + 3-hop linear term."""

    def __init__(
        self,
        R_train: sp.csr_matrix,
        k_svd: int = 200,
        eps: float = 0.5,
        beta_1: float = 0.5,
        beta_2: float = 2.0,
        gamma: float = 0.5,
        alpha: float = 0.0,
        device="cpu",
    ):
        self.R = sp.csr_matrix(R_train, dtype=np.float32)
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.beta_1 = float(beta_1)
        self.beta_2 = float(beta_2)

        du = np.asarray(self.R.sum(1)).ravel()
        di = np.asarray(self.R.sum(0)).ravel()
        du_inv = np.where(du > 0, np.power(du + alpha, -eps), 0.0)
        di_inv = np.where(di > 0, np.power(di + alpha, -eps), 0.0)
        Rn = (sp.diags(du_inv) @ self.R @ sp.diags(di_inv)).tocsr()
        self._Rn_sp = Rn
        self.Rn = to_torch_csr(Rn, self.device, dtype=torch.float32)
        self.RnT = to_torch_csr(Rn.T, self.device, dtype=torch.float32)

        homo_u, homo_i = compute_homophilic_ratios(self.R)
        self.homo_u = torch.from_numpy(homo_u).to(self.device)
        self.homo_i = torch.from_numpy(homo_i).to(self.device)

        k_eff = min(k_svd, min(self.R.shape) - 1)
        # Randomized SVD of Rn (U, S, V)
        q_dim = min(k_eff + 32, min(self.R.shape) - 1)
        g = torch.Generator(device=self.device).manual_seed(0)
        omega = torch.randn((self.R.shape[1], q_dim), generator=g, device=self.device)
        Y = torch.sparse.mm(self.Rn, omega)
        Q, _ = torch.linalg.qr(Y)
        for _ in range(3):
            Z = torch.sparse.mm(self.RnT, Q)
            Qz, _ = torch.linalg.qr(Z)
            Y = torch.sparse.mm(self.Rn, Qz)
            Q, _ = torch.linalg.qr(Y)
        B = torch.sparse.mm(self.RnT, Q).T
        Ub, S, Vh = torch.linalg.svd(B, full_matrices=False)
        # Rn ≈ (Q @ Ub) @ diag(S) @ Vh -> wait: B = Rn^T Q = V S U^T Q => B^T = Q^T Rn
        # Better: svd(Q^T @ Rn) where Q^T @ Rn = (Rn^T Q)^T = B
        # B = Ub_b @ diag(S) @ Vh -> Rn ≈ (Q @ Ub_b) @ diag(S) @ Vh
        # Wait: B = (Rn^T Q)^T = Q^T Rn, so B = U_b S Vh => Q B = (Q U_b) S Vh!
        U_top = Q @ Ub[:, :k_eff]
        S_top = S[:k_eff]
        V_top = Vh[:k_eff].T.contiguous()

        val = S_top / S_top.max().clamp(min=1e-12)
        self.U_w = U_top * self._ind_weight(val, self.homo_u)
        self.V_w = V_top * self._ind_weight(val, self.homo_i)

    def _ind_weight(self, val: torch.Tensor, homo: torch.Tensor) -> torch.Tensor:
        h_min, h_max = homo.min(), homo.max()
        denom = (h_max - h_min).clamp(min=1e-6)
        w = (self.beta_2 - self.beta_1) / denom * homo + (h_max * self.beta_1 - h_min * self.beta_2) / denom
        return val.unsqueeze(0).pow(w.unsqueeze(1))

    @torch.no_grad()
    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        u_t = torch.as_tensor(users, device=self.device, dtype=torch.long)
        ideal = self.U_w[u_t] @ self.V_w.T
        ideal = ideal / ideal.sum(dim=1, keepdim=True).clamp(min=1e-12)

        if self.gamma != 0.0:
            # 3-hop linear term: Rn[u] @ Rn^T @ Rn
            X_rn = csr_rows_to_dense(self._Rn_sp, users, self.device, dtype=torch.float32)
            hop2 = torch.sparse.mm(self.Rn, X_rn.T)        # (U, B)
            hop3 = torch.sparse.mm(self.RnT, hop2).T       # (B, I)
            hop3 = hop3 / hop3.sum(dim=1, keepdim=True).clamp(min=1e-12)
            return torch.sigmoid(ideal + self.gamma * hop3)
        return torch.sigmoid(ideal)
