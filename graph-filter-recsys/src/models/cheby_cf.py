"""ChebyCF (arXiv 2505.00552) wrapper adapted from external/ChebyCF for the shared evaluator."""
import math
import numpy as np
import scipy.sparse as sp
import torch

from src.models.poly_filter import csr_rows_to_dense, to_torch_csr


class ChebyCFScorer:
    """Chebyshev polynomial graph filter + optional degree norm & top-k ideal low-pass."""

    def __init__(
        self,
        R_train: sp.csr_matrix,
        order: int = 8,
        phi: float = 1.0,
        eta: int = 128,
        alpha: float = 0.2,
        beta: float = 0.0,
        device="cpu",
    ):
        self.R = sp.csr_matrix(R_train, dtype=np.float32)
        self.device = torch.device(device)
        self.order = int(order)
        self.phi = float(phi)
        self.eta = int(eta)
        self.alpha = float(alpha)
        self.beta = float(beta)

        du = np.asarray(self.R.sum(1)).ravel()
        di = np.asarray(self.R.sum(0)).ravel()
        du_inv = np.where(du > 0, np.power(np.maximum(du, 1.0), -0.5), 0.0)
        di_inv = np.where(di > 0, np.power(np.maximum(di, 1.0), -0.5), 0.0)
        Rn = (sp.diags(du_inv) @ self.R @ sp.diags(di_inv)).tocsr()
        self.Rn = to_torch_csr(Rn, self.device, dtype=torch.float32)
        self.RnT = to_torch_csr(Rn.T, self.device, dtype=torch.float32)

        # DegreeNorm pre/post
        if self.beta != 0.0:
            di_t = torch.from_numpy(di.astype(np.float32)).to(self.device)
            z = di_t == 0
            pre = di_t.clamp(min=1.0).pow(-self.beta)
            pst = di_t.clamp(min=1.0).pow(+self.beta)
            pre[z] = 0.0
            pst[z] = 0.0
            self.pre_norm = pre
            self.pst_norm = pst
        else:
            self.pre_norm = None
            self.pst_norm = None

        # Chebyshev coefficients (matching external/ChebyCF/src/module.py)
        x_p = torch.arange(self.order + 1, dtype=torch.float32)
        x_p = torch.cos((self.order - x_p) / max(self.order, 1) * math.pi).round(decimals=3)
        target = torch.zeros_like(x_p)
        target[x_p < 0] = (-x_p[x_p < 0]).pow(self.phi) * 0.5 + 0.5
        target[x_p >= 0] = (x_p[x_p >= 0]).pow(self.phi) * (-0.5) + 0.5
        target = target.round(decimals=3)

        cheby_nodes = torch.arange(1, (self.order + 1) + 1, dtype=torch.float32)
        cheby_nodes = torch.cos(((self.order + 1) + 0.5 - cheby_nodes) / (self.order + 1) * math.pi)
        bases = self._cheby_eval(cheby_nodes, target)
        coeffs = bases.sum(dim=1) * (2.0 / (self.order + 1))
        coeffs[0] /= 2.0
        self.coeffs = coeffs.to(self.device)

        # Optional IdealFilter (top-eta right singular vectors of Rn)
        if self.eta > 0 and self.alpha > 0.0:
            k_eff = min(self.eta, min(self.R.shape) - 1)
            if self.device.type == "cuda":
                q_dim = min(k_eff + 16, min(self.R.shape) - 1)
                g = torch.Generator(device=self.device).manual_seed(0)
                omega = torch.randn((self.R.shape[1], q_dim), generator=g, device=self.device)
                Y = torch.sparse.mm(self.Rn, omega)
                Q, _ = torch.linalg.qr(Y)
                for _ in range(2):
                    Z = torch.sparse.mm(self.RnT, Q)
                    Qz, _ = torch.linalg.qr(Z)
                    Y = torch.sparse.mm(self.Rn, Qz)
                    Q, _ = torch.linalg.qr(Y)
                B = torch.sparse.mm(self.RnT, Q).T
                _, _, Vh = torch.linalg.svd(B, full_matrices=False)
                self.V = Vh[:k_eff].T.contiguous()
            else:
                import scipy.sparse.linalg as spla
                _, _, vt = spla.svds(Rn.astype(np.float64), k=k_eff)
                self.V = torch.from_numpy(vt.T.astype(np.float32)).to(self.device)
        else:
            self.V = None

    @staticmethod
    def _cheby_eval(x, init):
        out = [init, x * init]
        for _ in range(2, len(init)):
            out.append(x * out[-1] * 2.0 - out[-2])
        return torch.stack(out)

    def _laplacian_mul(self, X_col: torch.Tensor) -> torch.Tensor:
        # L_tilde @ X_col = -2 * Rn^T (Rn @ X_col) + X_col
        y = torch.sparse.mm(self.Rn, X_col)
        y = torch.sparse.mm(self.RnT, y) * (-2.0) + X_col
        return y

    @torch.no_grad()
    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        sig = csr_rows_to_dense(self.R, users, self.device, dtype=torch.float32)
        if self.pre_norm is not None:
            sig = sig * self.pre_norm.unsqueeze(0)

        x_col = sig.T  # (I, B)
        b0 = x_col
        out = self.coeffs[0] * b0
        if self.order >= 1:
            b1 = self._laplacian_mul(b0)
            out = out + self.coeffs[1] * b1
            for k in range(2, self.order + 1):
                b2 = 2.0 * self._laplacian_mul(b1) - b0
                out = out + self.coeffs[k] * b2
                b0, b1 = b1, b2
        res = out.T  # (B, I)

        if self.V is not None:
            res = res + self.alpha * ((sig @ self.V) @ self.V.T)
        if self.pst_norm is not None:
            res = res * self.pst_norm.unsqueeze(0)
        return res

