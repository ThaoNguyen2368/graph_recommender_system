"""PyTorch/GPU memory-efficient polynomial graph filter (PolyFilterEngine + GroupedScorer)."""
import numpy as np
import scipy.sparse as sp
import torch


def to_torch_csr(M: sp.csr_matrix, device, dtype=torch.float32) -> torch.Tensor:
    M = M.tocsr().astype(np.float32)
    data = torch.from_numpy(M.data).to(dtype=dtype)
    return torch.sparse_csr_tensor(
        torch.from_numpy(M.indptr).long(),
        torch.from_numpy(M.indices).long(),
        data,
        size=M.shape,
    ).to(device)


def csr_rows_to_dense(R_csr: sp.csr_matrix, rows_idx: np.ndarray, device, dtype=torch.float32) -> torch.Tensor:
    """Build dense (B, I) tensor on device directly from CSR nonzero indices without CPU dense array."""
    sub = R_csr[rows_idx]
    r, c = sub.nonzero()
    out = torch.zeros(sub.shape, dtype=dtype, device=device)
    if len(r) > 0:
        r_t = torch.from_numpy(r.astype(np.int64)).to(device)
        c_t = torch.from_numpy(c.astype(np.int64)).to(device)
        v_t = torch.from_numpy(sub.data.astype(np.float32)).to(device=device, dtype=dtype)
        out[r_t, c_t] = v_t
    return out


class PolyFilterEngine:
    """Builds Rn = Du^-a R Di^-(1-a) and applies P = Rn^T Rn without materializing I x I."""

    def __init__(
        self,
        R: sp.csr_matrix,
        alpha: float,
        rescale: bool = True,
        device="cpu",
        iters: int = 100,
        seed: int = 0,
        use_fp16: bool = False,
    ):
        R = sp.csr_matrix(R, dtype=np.float64)
        du = np.asarray(R.sum(1)).ravel().clip(min=1.0)
        di = np.asarray(R.sum(0)).ravel().clip(min=1.0)
        Rn = (sp.diags(du ** -alpha) @ R @ sp.diags(di ** -(1.0 - alpha))).tocsr()
        self.device = torch.device(device)
        self.dtype = torch.float16 if (use_fp16 and self.device.type == "cuda") else torch.float32
        self.Rn = to_torch_csr(Rn, self.device, dtype=self.dtype)
        self.RnT = to_torch_csr(Rn.T, self.device, dtype=self.dtype)
        self.lam = self._power_iter(iters=iters, seed=seed) if rescale else 1.0

    @torch.no_grad()
    def _power_iter(self, iters: int = 100, seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        v_np = rng.standard_normal(self.Rn.shape[1]).astype(np.float32)
        v = torch.from_numpy(v_np).unsqueeze(1).to(device=self.device, dtype=self.dtype)
        lam = 1.0
        for _ in range(iters):
            v = v / v.float().norm().clamp(min=1e-12).to(self.dtype)
            v = torch.sparse.mm(self.RnT, torch.sparse.mm(self.Rn, v))
            lam = v.float().norm().item()
        return max(lam, 1e-12)

    @torch.no_grad()
    def prop(self, X: torch.Tensor) -> torch.Tensor:
        """X: (B, I) dense tensor -> (B, I) dense tensor X @ P / lam."""
        X_in = X.to(dtype=self.dtype)
        Z = torch.sparse.mm(self.Rn, X_in.T)  # U x B
        return (torch.sparse.mm(self.RnT, Z).T / self.lam).to(dtype=X.dtype)


class GroupedScorer:
    """Degree-group-adaptive polynomial graph filter scorer.
    params = {"user": {g: {"alpha": .., "c2": .., "c3": ..}}, "item": {h: {"gamma": ..}}}
    """

    def __init__(
        self,
        R_csr: sp.csr_matrix,
        user_groups: np.ndarray,
        item_groups: np.ndarray,
        params: dict,
        device="cpu",
        rescale: bool = True,
        use_fp16: bool = True,
    ):
        self.R = sp.csr_matrix(R_csr, dtype=np.float32)
        self.ug = np.asarray(user_groups, dtype=np.int64)
        self.ig = np.asarray(item_groups, dtype=np.int64)
        self.params = params
        self.device = torch.device(device)
        self.rescale = rescale
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.dtype = torch.float16 if self.use_fp16 else torch.float32

        di = np.asarray(self.R.sum(0)).ravel().clip(min=1.0)
        gam = np.array([params["item"][h]["gamma"] for h in sorted(params["item"])], dtype=np.float32)
        w_np = (di ** -gam[self.ig]).astype(np.float32)
        self.w = torch.from_numpy(w_np).to(device=self.device, dtype=self.dtype)
        self._eng = {}

    def _engine(self, alpha: float) -> PolyFilterEngine:
        key = float(alpha)
        if key not in self._eng:
            self._eng[key] = PolyFilterEngine(
                self.R, key, rescale=self.rescale, device=self.device, use_fp16=self.use_fp16
            )
        return self._eng[key]

    @torch.no_grad()
    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        users = np.asarray(users, dtype=np.int64)
        X = csr_rows_to_dense(self.R, users, self.device, dtype=self.dtype)
        out = torch.zeros_like(X)
        ug_b = self.ug[users]
        for g in np.unique(ug_b):
            m_np = ug_b == g
            m = torch.from_numpy(m_np).to(self.device)
            p = self.params["user"][int(g)]
            eng = self._engine(p["alpha"])
            x1 = eng.prop(X[m])
            c2 = float(p.get("c2", 0.0))
            c3 = float(p.get("c3", 0.0))
            res = x1
            if c2 != 0.0 or c3 != 0.0:
                x2 = eng.prop(x1)
                if c2 != 0.0:
                    res = res + c2 * x2
                if c3 != 0.0:
                    x3 = eng.prop(x2)
                    res = res + c3 * x3
            out[m] = res
        return (out * self.w.unsqueeze(0)).float()
