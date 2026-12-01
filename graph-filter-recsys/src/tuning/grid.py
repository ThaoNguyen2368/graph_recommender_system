"""Three-stage tuning protocol (Section 7 + confirm.md):
- Full grid (Gowalla/Yelp2018) or random search + local refinement (Amazon-Book).
- Constrained IG/UG+IG: maximize val NDCG@20 subject to TailCov_val >= 0.95 * TailCov_val(GlobalPoly).
- Also records unconstrained IG/UG+IG as an extra Pareto point.
- Supports 5-seed random-group control (A6).
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src.data.splits import assign_groups
from src.eval.metrics import eval_batch
from src.models.poly_filter import PolyFilterEngine
from src.utils.common import compute_batch_size, get_device, load_yaml, set_seed


ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


def _eval_gammas_streaming(R_sub, R_val, ug, params_user, di, ig, gamma_cands, rescale, K, device, batch_size):
    """Evaluate a list of gamma dicts in one streaming pass; returns list of (ndcg, tail_cov)."""
    n_users, _ = R_sub.shape
    engines = {}
    for _, p in params_user.items():
        a = float(p["alpha"])
        if a not in engines:
            engines[a] = PolyFilterEngine(R_sub, a, rescale=rescale, device=device)

    w_list = [
        torch.from_numpy((di ** -np.array([gd[h] for h in range(len(gd))])[ig]).astype(np.float32)).to(device).unsqueeze(0)
        for gd in gamma_cands
    ]
    tail_mask_t = torch.from_numpy((ig == 0)).to(device)
    n_tail = max(int((ig == 0).sum()), 1)

    ndcg_sums = np.zeros(len(gamma_cands), dtype=np.float64)
    tail_seen = [torch.zeros(R_sub.shape[1], dtype=torch.bool, device=device) for _ in gamma_cands]
    n_valid_total = 0

    for start in range(0, n_users, batch_size):
        end = min(start + batch_size, n_users)
        users = np.arange(start, end)
        X = torch.from_numpy(R_sub[start:end].toarray().astype(np.float32)).to(device)
        tr = torch.from_numpy(R_sub[start:end].toarray()).to(device=device, dtype=torch.bool)
        va = torch.from_numpy(R_val[start:end].toarray()).to(device=device, dtype=torch.float32)

        base = torch.zeros_like(X)
        ug_b = ug[users]
        for g in np.unique(ug_b):
            m = torch.from_numpy(ug_b == g).to(device)
            p = params_user[int(g)]
            eng = engines[float(p["alpha"])]
            x1 = eng.prop(X[m])
            c2, c3 = float(p["c2"]), float(p["c3"])
            res = x1
            if c2 != 0.0 or c3 != 0.0:
                x2 = eng.prop(x1)
                if c2 != 0.0:
                    res = res + c2 * x2
                if c3 != 0.0:
                    x3 = eng.prop(x2)
                    res = res + c3 * x3
            base[m] = res

        for idx, w_t in enumerate(w_list):
            scores = base * w_t
            _, ndcg_t, val_t, topk_t = eval_batch(scores, tr, va, K=K)
            ndcg_sums[idx] += float(ndcg_t[val_t].sum().item())
            if val_t.any():
                tail_seen[idx][topk_t[val_t].reshape(-1)] = True
            if idx == 0:
                n_valid_total += int(val_t.sum().item())

    out = []
    for idx in range(len(gamma_cands)):
        ndcg = float(ndcg_sums[idx] / max(n_valid_total, 1))
        tcov = float((tail_seen[idx] & tail_mask_t).sum().item() / n_tail)
        out.append((ndcg, tcov))
    return out


def _coord_descent_gamma(
    R_sub, R_val, ug, params_user, di, ig, Gi, gamma_grid, init_gamma,
    rescale, K, device, batch_size, min_tail_cov=None, max_rounds=2
):
    gammas = {h: float(init_gamma) for h in range(Gi)}
    best_ndcg, best_tcov = _eval_gammas_streaming(
        R_sub, R_val, ug, params_user, di, ig, [gammas], rescale, K, device, batch_size
    )[0]
    for _ in range(max_rounds):
        changed = False
        for h in range(Gi):
            cands = []
            for g_val in gamma_grid:
                cand = dict(gammas)
                cand[h] = float(g_val)
                cands.append(cand)
            res = _eval_gammas_streaming(
                R_sub, R_val, ug, params_user, di, ig, cands, rescale, K, device, batch_size
            )
            for cand, (ndcg, tcov) in zip(cands, res):
                if min_tail_cov is not None and tcov + 1e-9 < min_tail_cov:
                    continue
                if ndcg > best_ndcg + 1e-7:
                    best_ndcg = float(ndcg)
                    best_tcov = float(tcov)
                    gammas = cand
                    changed = True
        if not changed:
            break
    return {h: {"gamma": gammas[h]} for h in range(Gi)}, best_ndcg, best_tcov


def _local_neighbors(val, full_list):
    idx = full_list.index(val)
    lo = max(0, idx - 1)
    hi = min(len(full_list), idx + 2)
    return full_list[lo:hi]


def run_stage1_cache(
    dataset: str,
    cfg: dict,
    device,
    rescale: bool = True,
    search_mode: str = None,
    n_trials: int = None,
):
    d = PROC_DIR / dataset
    R_sub = sp.load_npz(d / "R_sub.npz")
    R_val = sp.load_npz(d / "R_val.npz")
    n_users, n_items = R_sub.shape
    K = int(cfg["K"])
    bs = compute_batch_size(n_users, n_items, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))
    du = np.asarray(R_sub.sum(1)).ravel()
    di = np.asarray(R_sub.sum(0)).ravel().clip(min=1.0)

    grid = cfg["grid"]
    alphas = [float(x) for x in grid["alpha"]]
    c2s = [float(x) for x in grid["c2"]]
    c3s = [float(x) for x in grid["c3"]]
    gammas = [float(x) for x in grid["gamma"]]

    full_theta = list(itertools.product(alphas, c2s, c3s))
    mode = search_mode or cfg.get("search", "grid")
    n_tr = int(n_trials or cfg.get("n_trials", 150))

    if mode == "random" and len(full_theta) > n_tr:
        rng = np.random.default_rng(cfg["seed"])
        pick = rng.choice(len(full_theta), size=n_tr, replace=False)
        theta_list = [full_theta[i] for i in sorted(pick)]
    else:
        theta_list = full_theta

    def _eval_theta_grid(thetas):
        by_alpha = {}
        for a, c2, c3 in thetas:
            by_alpha.setdefault(a, []).append((c2, c3))
        w_tensors = {g: torch.from_numpy((di ** -g).astype(np.float32)).to(device).unsqueeze(0) for g in gammas}
        n_theta = len(thetas)
        n_gamma = len(gammas)
        t_to_i = {t: i for i, t in enumerate(thetas)}
        M_ndcg = np.zeros((n_theta, n_gamma, n_users), dtype=np.float32)
        valid_mask = np.zeros(n_users, dtype=bool)
        for a, c_pairs in by_alpha.items():
            eng = PolyFilterEngine(R_sub, a, rescale=rescale, device=device)
            need_c2 = any(c2 != 0.0 or c3 != 0.0 for c2, c3 in c_pairs)
            need_c3 = any(c3 != 0.0 for _, c3 in c_pairs)
            for start in range(0, n_users, bs):
                end = min(start + bs, n_users)
                X = torch.from_numpy(R_sub[start:end].toarray().astype(np.float32)).to(device)
                tr = torch.from_numpy(R_sub[start:end].toarray()).to(device=device, dtype=torch.bool)
                va = torch.from_numpy(R_val[start:end].toarray()).to(device=device, dtype=torch.float32)
                x1 = eng.prop(X)
                x2 = eng.prop(x1) if need_c2 else None
                x3 = eng.prop(x2) if need_c3 else None
                for c2, c3 in c_pairs:
                    ti = t_to_i[(a, c2, c3)]
                    base = x1
                    if c2 != 0.0:
                        base = base + c2 * x2
                    if c3 != 0.0:
                        base = base + c3 * x3
                    for gi, gv in enumerate(gammas):
                        scores = base * w_tensors[gv]
                        _, ndcg_t, val_t, _ = eval_batch(scores, tr, va, K=K)
                        M_ndcg[ti, gi, start:end] = ndcg_t.cpu().numpy()
                        if ti == 0 and gi == 0:
                            valid_mask[start:end] = val_t.cpu().numpy()
        return M_ndcg, valid_mask, t_to_i

    M_ndcg, valid_mask, theta_to_idx = _eval_theta_grid(theta_list)
    mean_global = M_ndcg[:, :, valid_mask].mean(axis=2)
    best_flat = int(np.argmax(mean_global))
    best_t_idx, best_g_idx = divmod(best_flat, len(gammas))
    best_alpha, best_c2, best_c3 = theta_list[best_t_idx]
    best_gamma = gammas[best_g_idx]

    if mode == "random" and len(full_theta) > n_tr:
        nb_thetas = list(
            itertools.product(
                _local_neighbors(best_alpha, alphas),
                _local_neighbors(best_c2, c2s),
                _local_neighbors(best_c3, c3s),
            )
        )
        merged = sorted(set(theta_list) | set(nb_thetas))
        M_ndcg, valid_mask, theta_to_idx = _eval_theta_grid(merged)
        theta_list = merged
        mean_global = M_ndcg[:, :, valid_mask].mean(axis=2)
        best_flat = int(np.argmax(mean_global))
        best_t_idx, best_g_idx = divmod(best_flat, len(gammas))
        best_alpha, best_c2, best_c3 = theta_list[best_t_idx]
        best_gamma = gammas[best_g_idx]

    return {
        "dataset": dataset,
        "R_sub": R_sub,
        "R_val": R_val,
        "du": du,
        "di": di,
        "bs": bs,
        "K": K,
        "gammas": gammas,
        "mode": mode,
        "theta_list": theta_list,
        "theta_to_idx": theta_to_idx,
        "M_ndcg": M_ndcg,
        "valid_mask": valid_mask,
        "best_g_idx": best_g_idx,
        "best_alpha": best_alpha,
        "best_c2": best_c2,
        "best_c3": best_c3,
        "best_gamma": best_gamma,
        "global_val_ndcg": float(mean_global[best_t_idx, best_g_idx]),
    }


def tune_stage2_3_from_cache(
    cache: dict,
    cfg: dict,
    device,
    rescale: bool = True,
    random_groups: bool = False,
    group_seed: int = 2026,
    Gu_override: int = None,
    Gi_override: int = None,
    tag: str = "default",
    include_unconstrained: bool = True,
):
    t0 = time.perf_counter()
    dataset = cache["dataset"]
    R_sub, R_val = cache["R_sub"], cache["R_val"]
    du, di, bs, K = cache["du"], cache["di"], cache["bs"], cache["K"]
    gammas, mode = cache["gammas"], cache["mode"]
    theta_list, theta_to_idx = cache["theta_list"], cache["theta_to_idx"]
    M_ndcg, valid_mask = cache["M_ndcg"], cache["valid_mask"]
    best_g_idx = cache["best_g_idx"]
    best_alpha, best_c2, best_c3, best_gamma = (
        cache["best_alpha"], cache["best_c2"], cache["best_c3"], cache["best_gamma"]
    )
    global_val_ndcg = cache["global_val_ndcg"]

    Gu = int(Gu_override or cfg["groups"]["user"])
    Gi = int(Gi_override or cfg["groups"]["item"])
    ug = assign_groups(du, Gu)
    ig = assign_groups(di, Gi)
    if random_groups:
        rng = np.random.default_rng(group_seed)
        ug = rng.permutation(ug)
        ig = rng.permutation(ig)

    global_params = {
        "user": {g: {"alpha": best_alpha, "c2": best_c2, "c3": best_c3} for g in range(Gu)},
        "item": {h: {"gamma": best_gamma} for h in range(Gi)},
    }
    _, global_val_tcov = _eval_gammas_streaming(
        R_sub, R_val, ug, global_params["user"], di, ig,
        [{h: best_gamma for h in range(Gi)}], rescale, K, device, bs
    )[0]

    print(
        f"[{dataset}][{tag}] Stage 1 GlobalPoly ({mode}): alpha={best_alpha}, c2={best_c2}, "
        f"c3={best_c3}, gamma={best_gamma} | val_NDCG@{K}={global_val_ndcg:.4f}, val_TailCov={global_val_tcov:.4f}"
    )

    ug_user_params = {}
    for g in range(Gu):
        m = valid_mask & (ug == g)
        if not m.any():
            ug_user_params[g] = {"alpha": best_alpha, "c2": best_c2, "c3": best_c3}
            continue
        group_means = M_ndcg[:, best_g_idx, m].mean(axis=1)
        bi = int(np.argmax(group_means))
        ba, bc2, bc3 = theta_list[bi]
        ug_user_params[g] = {"alpha": ba, "c2": bc2, "c3": bc3}
        if not random_groups:
            print(f"  UG group {g} (n={m.sum()}): alpha={ba}, c2={bc2}, c3={bc3} | val_NDCG@{K}={group_means[bi]:.4f}")

    ug_params = {
        "user": ug_user_params,
        "item": {h: {"gamma": best_gamma} for h in range(Gi)},
    }
    ug_val_ndcg = float(
        sum(
            M_ndcg[
                theta_to_idx[(ug_user_params[g]["alpha"], ug_user_params[g]["c2"], ug_user_params[g]["c3"])],
                best_g_idx,
                valid_mask & (ug == g),
            ].sum()
            for g in range(Gu)
        )
        / valid_mask.sum()
    )

    ratio = float(cfg.get("ig_tail_cov_ratio", 0.95))
    min_tcov = ratio * global_val_tcov

    ig_item_c, ig_ndcg_c, ig_tcov_c = _coord_descent_gamma(
        R_sub, R_val, ug, global_params["user"], di, ig, Gi, gammas, best_gamma,
        rescale, K, device, bs, min_tail_cov=min_tcov
    )
    ugig_item_c, ugig_ndcg_c, ugig_tcov_c = _coord_descent_gamma(
        R_sub, R_val, ug, ug_user_params, di, ig, Gi, gammas, best_gamma,
        rescale, K, device, bs, min_tail_cov=min_tcov
    )
    print(f"[{dataset}][{tag}] Stage 3 Constrained (ratio={ratio}): IG val_NDCG={ig_ndcg_c:.4f} (tcov={ig_tcov_c:.4f}), UG+IG val_NDCG={ugig_ndcg_c:.4f} (tcov={ugig_tcov_c:.4f})")

    out = {
        "dataset": dataset,
        "tag": tag,
        "search_mode": mode,
        "n_theta_evaluated": len(theta_list),
        "rescale": rescale,
        "random_groups": random_groups,
        "group_seed": group_seed,
        "ig_tail_cov_ratio": ratio,
        "min_val_tail_cov": min_tcov,
        "Gu": Gu,
        "Gi": Gi,
        "tune_sec": time.perf_counter() - t0,
        "globalpoly": {"params": global_params, "val_ndcg": global_val_ndcg, "val_tail_cov": global_val_tcov},
        "ug": {"params": ug_params, "val_ndcg": ug_val_ndcg},
        "ig": {"params": {"user": global_params["user"], "item": ig_item_c}, "val_ndcg": ig_ndcg_c, "val_tail_cov": ig_tcov_c},
        "ug_ig": {"params": {"user": ug_user_params, "item": ugig_item_c}, "val_ndcg": ugig_ndcg_c, "val_tail_cov": ugig_tcov_c},
    }
    if include_unconstrained:
        ig_item_u, ig_ndcg_u, ig_tcov_u = _coord_descent_gamma(
            R_sub, R_val, ug, global_params["user"], di, ig, Gi, gammas, best_gamma,
            rescale, K, device, bs, min_tail_cov=None
        )
        ugig_item_u, ugig_ndcg_u, ugig_tcov_u = _coord_descent_gamma(
            R_sub, R_val, ug, ug_user_params, di, ig, Gi, gammas, best_gamma,
            rescale, K, device, bs, min_tail_cov=None
        )
        out["ig_unconstrained"] = {"params": {"user": global_params["user"], "item": ig_item_u}, "val_ndcg": ig_ndcg_u, "val_tail_cov": ig_tcov_u}
        out["ug_ig_unconstrained"] = {"params": {"user": ug_user_params, "item": ugig_item_u}, "val_ndcg": ugig_ndcg_u, "val_tail_cov": ugig_tcov_u}

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RES_DIR / f"tuned_{dataset}_{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[tuning] saved {out_path} ({out['tune_sec']:.1f}s)")
    return out


def tune_three_stage(
    dataset: str,
    cfg: dict,
    device,
    rescale: bool = True,
    random_groups: bool = False,
    group_seed: int = 2026,
    search_mode: str = None,
    n_trials: int = None,
    Gu_override: int = None,
    Gi_override: int = None,
    tag: str = "default",
):
    cache = run_stage1_cache(dataset, cfg, device, rescale=rescale, search_mode=search_mode, n_trials=n_trials)
    return tune_stage2_3_from_cache(
        cache, cfg, device, rescale=rescale, random_groups=random_groups,
        group_seed=group_seed, Gu_override=Gu_override, Gi_override=Gi_override, tag=tag
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default=str(CFG_PATH))
    parser.add_argument("--no_rescale", action="store_true")
    parser.add_argument("--random_groups", action="store_true")
    parser.add_argument("--group_seed", type=int, default=2026)
    parser.add_argument("--search", default=None, choices=["grid", "random"])
    parser.add_argument("--n_trials", type=int, default=None)
    parser.add_argument("--Gu", type=int, default=None)
    parser.add_argument("--Gi", type=int, default=None)
    parser.add_argument("--tag", default="default")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)
    tune_three_stage(
        args.dataset,
        cfg,
        device=device,
        rescale=not args.no_rescale,
        random_groups=args.random_groups,
        group_seed=args.group_seed,
        search_mode=args.search,
        n_trials=args.n_trials,
        Gu_override=args.Gu,
        Gi_override=args.Gi,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
