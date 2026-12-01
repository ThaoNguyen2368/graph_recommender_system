"""BPR-MF baseline in PyTorch."""
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from src.eval.metrics import evaluate


class _EmbScorer:
    def __init__(self, U_emb: torch.Tensor, I_emb: torch.Tensor):
        self.U_emb = U_emb
        self.I_emb = I_emb

    @torch.no_grad()
    def score_batch(self, users: np.ndarray) -> torch.Tensor:
        u_idx = torch.as_tensor(users, device=self.U_emb.device, dtype=torch.long)
        return self.U_emb[u_idx] @ self.I_emb.T


class BPRMF(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def bpr_loss(self, users, pos, neg, l2: float):
        eu = self.user_emb(users)
        ep = self.item_emb(pos)
        en = self.item_emb(neg)
        pos_s = (eu * ep).sum(1)
        neg_s = (eu * en).sum(1)
        loss = -torch.nn.functional.logsigmoid(pos_s - neg_s).mean()
        reg = 0.5 * (eu.pow(2).sum() + ep.pow(2).sum() + en.pow(2).sum()) / len(users)
        return loss + l2 * reg

    def get_scorer(self):
        return _EmbScorer(self.user_emb.weight.detach(), self.item_emb.weight.detach())


def train_bpr_mf(
    R_train: sp.csr_matrix,
    R_val: sp.csr_matrix,
    dim: int = 64,
    lr: float = 1e-3,
    l2: float = 1e-4,
    batch_size: int = 2048,
    eval_every: int = 5,
    patience: int = 10,
    max_epochs: int = 200,
    eval_batch_size: int = 512,
    K: int = 20,
    device: str = "cpu",
    seed: int = 2026,
    max_time_sec: float = None,
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    R_coo = sp.coo_matrix(R_train)
    pos_u = R_coo.row.astype(np.int64)
    pos_i = R_coo.col.astype(np.int64)
    n_users, n_items = R_train.shape
    n_edges = len(pos_u)

    model = BPRMF(n_users, n_items, dim=dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = -1.0
    best_state = None
    best_epoch = 0
    best_time = 0.0
    no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(n_edges)
        for start in range(0, n_edges, batch_size):
            idx = perm[start : start + batch_size]
            bu = pos_u[idx]
            bp = pos_i[idx]
            bn = rng.integers(0, n_items, size=len(bu), dtype=np.int64)

            u_t = torch.from_numpy(bu).to(device)
            p_t = torch.from_numpy(bp).to(device)
            n_t = torch.from_numpy(bn).to(device)

            opt.zero_grad()
            loss = model.bpr_loss(u_t, p_t, n_t, l2=l2)
            loss.backward()
            opt.step()

        elapsed = time.perf_counter() - t0
        if epoch % eval_every == 0 or epoch == max_epochs:
            model.eval()
            res = evaluate(model.get_scorer(), R_train, R_val, K=K, batch_size=eval_batch_size, extra_ks=())
            val_rec = res[f"Recall@{K}"]
            if val_rec > best_val:
                best_val = val_rec
                best_epoch = epoch
                best_time = elapsed
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            print(f"[BPR-MF] epoch={epoch:3d} val_Recall@{K}={val_rec:.4f} best={best_val:.4f} elapsed={elapsed:.1f}s")
            if no_improve >= patience:
                break
        if max_time_sec is not None and elapsed >= max_time_sec:
            print(f"[BPR-MF] reached max_time_sec={max_time_sec}s at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_recall": best_val, "time_to_best_sec": best_time}

