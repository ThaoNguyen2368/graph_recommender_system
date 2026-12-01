"""LightGCN in PyTorch (full-graph propagation, val_curve logging, and R_full retrain)."""
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from src.eval.metrics import evaluate


def _to_torch_csr(M: sp.csr_matrix, device):
    M = M.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(
        torch.from_numpy(M.indptr).long(),
        torch.from_numpy(M.indices).long(),
        torch.from_numpy(M.data),
        size=M.shape,
    ).to(device)


class _EmbScorer:
    def __init__(self, U_emb: torch.Tensor, I_emb: torch.Tensor):
        self.U_emb = U_emb
        self.I_emb = I_emb

    @torch.no_grad()
    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        u_idx = torch.as_tensor(users, device=self.U_emb.device, dtype=torch.long)
        return self.U_emb[u_idx] @ self.I_emb.T


class LightGCN(nn.Module):
    def __init__(self, R_train: sp.csr_matrix, layers: int = 3, dim: int = 64, device="cpu"):
        super().__init__()
        self.n_users, self.n_items = R_train.shape
        self.layers = layers
        self.user_emb = nn.Embedding(self.n_users, dim)
        self.item_emb = nn.Embedding(self.n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

        du = np.asarray(R_train.sum(1)).ravel().clip(min=1.0)
        di = np.asarray(R_train.sum(0)).ravel().clip(min=1.0)
        R_norm = (sp.diags(du ** -0.5) @ R_train @ sp.diags(di ** -0.5)).tocsr()
        self.Rn = _to_torch_csr(R_norm, device)
        self.RnT = _to_torch_csr(R_norm.T, device)

    def propagate(self):
        eu = self.user_emb.weight
        ei = self.item_emb.weight
        eus = [eu]
        eis = [ei]
        for _ in range(self.layers):
            eu_next = torch.sparse.mm(self.Rn, ei)
            ei_next = torch.sparse.mm(self.RnT, eu)
            eu, ei = eu_next, ei_next
            eus.append(eu)
            eis.append(ei)
        eu_final = torch.stack(eus, dim=0).mean(dim=0)
        ei_final = torch.stack(eis, dim=0).mean(dim=0)
        return eu_final, ei_final

    def bpr_loss(self, users, pos, neg, l2: float):
        eu_all, ei_all = self.propagate()
        eu = eu_all[users]
        ep = ei_all[pos]
        en = ei_all[neg]
        pos_s = (eu * ep).sum(1)
        neg_s = (eu * en).sum(1)
        loss = -torch.nn.functional.logsigmoid(pos_s - neg_s).mean()

        eu0 = self.user_emb(users)
        ep0 = self.item_emb(pos)
        en0 = self.item_emb(neg)
        reg = 0.5 * (eu0.pow(2).sum() + ep0.pow(2).sum() + en0.pow(2).sum()) / len(users)
        return loss + l2 * reg

    @torch.no_grad()
    def get_scorer(self):
        eu_all, ei_all = self.propagate()
        return _EmbScorer(eu_all.detach(), ei_all.detach())


def _train_epochs(model, opt, R_train, n_epochs, batch_size, l2, device, seed, max_time_sec=None, eval_fn=None, eval_every=5, patience=10):
    rng = np.random.default_rng(seed)
    R_coo = sp.coo_matrix(R_train)
    pos_u = R_coo.row.astype(np.int64)
    pos_i = R_coo.col.astype(np.int64)
    _, n_items = R_train.shape
    n_edges = len(pos_u)

    best_val = -1.0
    best_epoch = 0
    best_time = 0.0
    no_improve = 0
    val_curve = []
    reached_time_limit = False
    last_epoch = 0
    t0 = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        last_epoch = epoch
        model.train()
        perm = rng.permutation(n_edges)
        for start in range(0, n_edges, batch_size):
            idx = perm[start : start + batch_size]
            u_t = torch.from_numpy(pos_u[idx]).to(device)
            p_t = torch.from_numpy(pos_i[idx]).to(device)
            n_t = torch.from_numpy(rng.integers(0, n_items, size=len(idx), dtype=np.int64)).to(device)
            opt.zero_grad()
            loss = model.bpr_loss(u_t, p_t, n_t, l2=l2)
            loss.backward()
            opt.step()

        elapsed = time.perf_counter() - t0
        if eval_fn is not None and (epoch % eval_every == 0 or epoch == n_epochs):
            model.eval()
            val_rec = eval_fn(model)
            val_curve.append({"epoch": epoch, "val_recall": float(val_rec), "elapsed_sec": float(elapsed)})
            if val_rec > best_val:
                best_val = val_rec
                best_epoch = epoch
                best_time = elapsed
                no_improve = 0
            else:
                no_improve += 1
            print(f"[LightGCN] epoch={epoch:3d} val_Recall={val_rec:.4f} best={best_val:.4f} elapsed={elapsed:.1f}s")
            if no_improve >= patience:
                break
        if max_time_sec is not None and elapsed >= max_time_sec:
            print(f"[LightGCN] reached max_time_sec={max_time_sec}s at epoch {epoch}")
            reached_time_limit = True
            break

    total_sec = time.perf_counter() - t0
    budget_limited = bool(
        (reached_time_limit and best_epoch >= int(0.9 * last_epoch))
        or (best_epoch >= int(0.9 * n_epochs))
    )
    return {
        "best_epoch": best_epoch if eval_fn is not None else last_epoch,
        "last_epoch": last_epoch,
        "best_val_recall": best_val,
        "time_to_best_sec": best_time,
        "total_train_sec": total_sec,
        "avg_epoch_sec": total_sec / max(last_epoch, 1),
        "budget_limited": budget_limited,
        "val_curve": val_curve,
    }


def train_lightgcn(
    R_sub: sp.csr_matrix,
    R_val: sp.csr_matrix,
    R_full: sp.csr_matrix = None,
    layers: int = 3,
    dim: int = 64,
    lr: float = 2e-3,
    l2: float = 1e-4,
    batch_size: int = 4096,
    eval_every: int = 5,
    patience: int = 10,
    max_epochs: int = 300,
    eval_batch_size: int = 512,
    K: int = 20,
    device: str = "cpu",
    seed: int = 2026,
    max_time_sec: float = None,
):
    torch.manual_seed(seed)
    model_val = LightGCN(R_sub, layers=layers, dim=dim, device=device).to(device)
    opt_val = torch.optim.Adam(model_val.parameters(), lr=lr)

    def _eval_fn(m):
        r = evaluate(m.get_scorer(), R_sub, R_val, K=K, batch_size=eval_batch_size, extra_ks=())
        return r[f"Recall@{K}"]

    info = _train_epochs(
        model_val, opt_val, R_sub, max_epochs, batch_size, l2, device, seed,
        max_time_sec=max_time_sec, eval_fn=_eval_fn, eval_every=eval_every, patience=patience
    )
    best_ep = max(1, int(info["best_epoch"]))

    if R_full is not None:
        print(f"[LightGCN] retraining on R_full for best_epoch={best_ep} (seed={seed})...")
        torch.manual_seed(seed)
        model_full = LightGCN(R_full, layers=layers, dim=dim, device=device).to(device)
        opt_full = torch.optim.Adam(model_full.parameters(), lr=lr)
        retrain_info = _train_epochs(
            model_full, opt_full, R_full, best_ep, batch_size, l2, device, seed,
            max_time_sec=max_time_sec, eval_fn=None
        )
        info["retrain_full_sec"] = retrain_info["total_train_sec"]
        model_full.eval()
        return model_full, info

    model_val.eval()
    return model_val, info
