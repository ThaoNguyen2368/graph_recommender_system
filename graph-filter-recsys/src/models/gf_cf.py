"""GF-CF (Shen et al., CIKM 2021): linear graph filter + ideal low-pass via top-k truncated SVD."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from src.models.poly_filter import PolyFilterEngine, csr_rows_to_dense


class GFCFScorer:
    """GF-CF Eq. (22): s_u = r_u @ P_sym + lam * r_u @ D_I^{-1/2} U_bar U_bar^T D_I^{1/2},
    where U_bar are the top-k eigenvectors of P_sym = R_norm^T R_norm (right singular vectors of R_norm)."""

    def __init__(self, R_train: sp.csr_matrix, k_svd: int = 256, lam: float = 0.3, device="cpu", use_fp16: bool = True):
        self.R = sp.csr_matrix(R_train, dtype=np.float32)
        self.device = torch.device(device)
        self.lam = float(lam)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        self.eng = PolyFilterEngine(self.R, alpha=0.5, rescale=False, device=self.device, use_fp16=self.use_fp16)

        di = np.asarray(self.R.sum(0)).ravel().clip(min=1.0)
        self.di_inv_sqrt = torch.from_numpy((di ** -0.5).astype(np.float32)).to(device=self.device, dtype=self.dtype)
        self.di_sqrt = torch.from_numpy((di ** 0.5).astype(np.float32)).to(device=self.device, dtype=self.dtype)

        if self.lam != 0.0 and k_svd > 0:
            k_eff = min(k_svd, min(self.R.shape) - 1)
            if self.device.type == "cuda":
                try:
                    self.V = self._randomized_svd_gpu(k_eff).to(dtype=self.dtype)
                except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                    print(f"[GF-CF] GPU SVD fallback to CPU svds ({e})")
                    torch.cuda.empty_cache()
                    self.V = self._cpu_svds(k_eff, di).to(device=self.device, dtype=self.dtype)
            else:
                self.V = self._cpu_svds(k_eff, di).to(device=self.device, dtype=self.dtype)
        else:
            self.V = None

    def _cpu_svds(self, k_eff: int, di: np.ndarray) -> torch.Tensor:
        du = np.asarray(self.R.sum(1)).ravel().clip(min=1.0)
        Rn = (sp.diags(du ** -0.5) @ self.R @ sp.diags(di ** -0.5)).tocsr()
        _, _, vt = spla.svds(Rn.astype(np.float64), k=k_eff)
        return torch.from_numpy(vt.T.astype(np.float32))

    @torch.no_grad()
    def _randomized_svd_gpu(self, k: int, oversample: int = 16, n_iter: int = 2) -> torch.Tensor:
        n_items = self.R.shape[1]
        q_dim = min(k + oversample, min(self.R.shape) - 1)
        g = torch.Generator(device=self.device).manual_seed(0)
        omega = torch.randn((n_items, q_dim), generator=g, device=self.device, dtype=torch.float32)
        Rn_f = self.eng.Rn.float() if self.use_fp16 else self.eng.Rn
        RnT_f = self.eng.RnT.float() if self.use_fp16 else self.eng.RnT
        Y = torch.sparse.mm(Rn_f, omega)
        Q, _ = torch.linalg.qr(Y)
        for _ in range(n_iter):
            Z = torch.sparse.mm(RnT_f, Q)
            Qz, _ = torch.linalg.qr(Z)
            Y = torch.sparse.mm(Rn_f, Qz)
            Q, _ = torch.linalg.qr(Y)
        B = torch.sparse.mm(RnT_f, Q).T  # (q_dim, I)
        _, _, Vh = torch.linalg.svd(B, full_matrices=False)
        return Vh[:k].T.contiguous()

    @torch.no_grad()
    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        X = csr_rows_to_dense(self.R, users, self.device, dtype=self.dtype)
        lin = self.eng.prop(X)
        if self.V is None or self.lam == 0.0:
            return lin.float()
        X_scaled = X * self.di_inv_sqrt.unsqueeze(0)
        ideal = ((X_scaled @ self.V) @ self.V.T) * self.di_sqrt.unsqueeze(0)
        return (lin + self.lam * ideal).float()
