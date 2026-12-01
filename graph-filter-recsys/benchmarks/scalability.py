"""E7: Scalability benchmark (10%, 25%, 50%, 100% users) and dense P vs sparse chain memory comparison."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil
import scipy.sparse as sp
import torch

from src.data.splits import assign_groups, make_val_split
from src.eval.metrics import evaluate
from src.models.gf_cf import GFCFScorer
from src.models.poly_filter import GroupedScorer, PolyFilterEngine
from src.utils.common import compute_batch_size, get_device, load_yaml


ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


def _sample_users(R_full: sp.csr_matrix, R_test: sp.csr_matrix, frac: float, seed: int = 2026):
    if frac >= 1.0:
        return R_full, R_test
    rng = np.random.default_rng(seed)
    n_u = R_full.shape[0]
    keep = np.sort(rng.choice(n_u, size=max(10, int(round(frac * n_u))), replace=False))
    return R_full[keep], R_test[keep]


def _bench_gf(name: str, builder_fn, R_sub, R_val, ug, ig, bs, device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    rss_before = psutil.Process().memory_info().rss / (1024 ** 3)

    t0 = time.perf_counter()
    scorer = builder_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_sec = time.perf_counter() - t0

    n_sample = min(1000, R_sub.shape[0])
    users = np.arange(n_sample)
    t1 = time.perf_counter()
    _ = scorer.score_batch(users)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inf_1k_sec = (time.perf_counter() - t1) * (1000.0 / n_sample)

    rss_after = psutil.Process().memory_info().rss / (1024 ** 3)
    gpu_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "method": name,
        "fit_sec": fit_sec,
        "infer_per_1k_users_sec": inf_1k_sec,
        "rss_gb": max(rss_before, rss_after),
        "peak_gpu_mb": gpu_mb,
    }


def _bench_dense_vs_sparse(R: sp.csr_matrix, device):
    n_users, n_items = R.shape
    dense_p_gb = (n_items * n_items * 4) / (1024 ** 3)
    out = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "estimated_dense_P_gb": float(dense_p_gb),
    }

    # Sparse chain measurement
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    eng = PolyFilterEngine(R, alpha=0.5, rescale=False, device=device)
    X = torch.from_numpy(R[: min(512, n_users)].toarray().astype(np.float32)).to(device)
    _ = eng.prop(X)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    out["sparse_chain_sec"] = time.perf_counter() - t0
    out["sparse_chain_peak_gpu_mb"] = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    # Dense P measurement if estimated <= 8 GB (avoid hard OOM crash on CPU/GPU)
    if dense_p_gb <= 8.0:
        try:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            du = np.asarray(R.sum(1)).ravel().clip(min=1.0)
            di = np.asarray(R.sum(0)).ravel().clip(min=1.0)
            Rn = (sp.diags(du ** -0.5) @ R @ sp.diags(di ** -0.5)).tocsr()
            P_dense = torch.from_numpy((Rn.T @ Rn).toarray().astype(np.float32)).to(device)
            _ = X @ P_dense
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            out["dense_P_status"] = "ok"
            out["dense_P_sec"] = time.perf_counter() - t1
            out["dense_P_peak_gpu_mb"] = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            )
            del P_dense
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as e:
            out["dense_P_status"] = f"OOM: {str(e)[:120]}"
    else:
        out["dense_P_status"] = f"skipped (would require {dense_p_gb:.1f} GB > 8 GB cap)"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["ml-20m", "amazon-book"])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    args = parser.parse_args()

    cfg = load_yaml(CFG_PATH)
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)
    results = {}

    for ds in args.datasets:
        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        results[ds] = {"fractions": {}, "dense_vs_sparse": _bench_dense_vs_sparse(R_full, device)}

        for frac in args.fractions:
            Rf, Rt = _sample_users(R_full, R_test, frac, seed=cfg["seed"])
            ug = assign_groups(np.asarray(Rf.sum(1)).ravel(), 3)
            ig = assign_groups(np.asarray(Rf.sum(0)).ravel(), 3)
            bs = compute_batch_size(*Rf.shape, mem_budget_gb=cfg.get("mem_budget_gb", 4.0))

            p_global = {
                "user": {g: {"alpha": 0.5, "c2": 0.3, "c3": 0.1} for g in range(3)},
                "item": {h: {"gamma": 0.2} for h in range(3)},
            }
            p_grouped = {
                "user": {
                    0: {"alpha": 0.4, "c2": 0.5, "c3": 0.1},
                    1: {"alpha": 0.5, "c2": 0.3, "c3": 0.1},
                    2: {"alpha": 0.6, "c2": 0.1, "c3": 0.0},
                },
                "item": {0: {"gamma": 0.1}, 1: {"gamma": 0.2}, 2: {"gamma": 0.4}},
            }
            r_gp = _bench_gf("globalpoly", lambda: GroupedScorer(Rf, ug, ig, p_global, device=device), Rf, Rt, ug, ig, bs, device)
            r_ug = _bench_gf("ug_ig", lambda: GroupedScorer(Rf, ug, ig, p_grouped, device=device), Rf, Rt, ug, ig, bs, device)
            r_gf = _bench_gf("gfcf", lambda: GFCFScorer(Rf, k_svd=128, lam=0.3, device=device), Rf, Rt, ug, ig, bs, device)
            results[ds]["fractions"][str(frac)] = {
                "n_users": int(Rf.shape[0]),
                "n_items": int(Rf.shape[1]),
                "nnz": int(Rf.nnz),
                "runs": [r_gp, r_ug, r_gf],
            }
            print(f"[E7][{ds}][frac={frac}] nnz={Rf.nnz:,} globalpoly={r_gp['fit_sec']:.2f}s ug_ig={r_ug['fit_sec']:.2f}s gfcf={r_gf['fit_sec']:.2f}s")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RES_DIR / "e7_scalability.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[E7] saved {out_path}")


if __name__ == "__main__":
    main()

