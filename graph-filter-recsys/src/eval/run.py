"""Unified evaluation and baseline runner (Section 6 & 9)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src.data.splits import assign_groups
from src.eval.metrics import evaluate
from src.models.baselines_simple import ItemKNNScorer, MostPopScorer
from src.models.cheby_cf import ChebyCFScorer
from src.models.gf_cf import GFCFScorer
from src.models.lightgcn import train_lightgcn
from src.models.mf_bpr import train_bpr_mf
from src.models.poly_filter import GroupedScorer
from src.models.sgfcf import SGFCFScorer
from src.models.turbo_cf import TurboCFScorer, evaluate_turbocf_order1_blockwise
from src.utils.common import (
    compute_batch_size,
    get_device,
    get_rss_gb,
    load_yaml,
    save_run_log,
    set_seed,
)


ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


def load_processed(dataset: str):
    d = PROC_DIR / dataset
    R_full = sp.load_npz(d / "R_full.npz")
    R_sub = sp.load_npz(d / "R_sub.npz")
    R_val = sp.load_npz(d / "R_val.npz")
    R_test = sp.load_npz(d / "R_test.npz")
    return R_full, R_sub, R_val, R_test


def _save_result(dataset: str, method: str, res: dict, extra: dict = None):
    per_user = res.pop("_per_user", None)
    if extra:
        res.update(extra)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / f"{dataset}_{method}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    if per_user is not None:
        np.save(RES_DIR / f"per_user_{dataset}_{method}_recall.npy", per_user["recall"])
        np.save(RES_DIR / f"per_user_{dataset}_{method}_ndcg.npy", per_user["ndcg"])
        np.save(RES_DIR / f"per_user_{dataset}_{method}_valid.npy", per_user["valid"])
        if "tail_recall" in per_user:
            np.save(RES_DIR / f"per_user_{dataset}_{method}_tail_recall.npy", per_user["tail_recall"])
            np.save(RES_DIR / f"per_user_{dataset}_{method}_tail_valid.npy", per_user["tail_valid"])
    return out_json


def run_mostpop(dataset: str, cfg: dict, device):
    R_full, _, _, R_test = load_processed(dataset)
    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))

    t0 = time.perf_counter()
    scorer = MostPopScorer(R_full, device=device)
    res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
    elapsed = time.perf_counter() - t0
    _save_result(dataset, "mostpop", res, {"fit_eval_sec": elapsed, "device": str(device)})
    print(f"[{dataset}][mostpop] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} ({elapsed:.1f}s)")
    return res


def run_itemknn(dataset: str, cfg: dict, device):
    R_full, R_sub, R_val, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))
    ug_sub = assign_groups(np.asarray(R_sub.sum(1)).ravel(), cfg["groups"]["user"])
    ig_sub = assign_groups(np.asarray(R_sub.sum(0)).ravel(), cfg["groups"]["item"])

    best_k, best_ndcg = 100, -1.0
    t0 = time.perf_counter()
    for k in (50, 100, 200):
        sc = ItemKNNScorer(R_sub, k=k)
        r = evaluate(sc, R_sub, R_val, K=cfg["K"], user_groups=ug_sub, item_groups=ig_sub, batch_size=bs, extra_ks=())
        print(f"[{dataset}][itemknn val k={k}] Recall@20={r['Recall@20']:.4f} NDCG@20={r['NDCG@20']:.4f}")
        if r["NDCG@20"] > best_ndcg:
            best_ndcg = r["NDCG@20"]
            best_k = k

    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])
    scorer = ItemKNNScorer(R_full, k=best_k)
    res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
    elapsed = time.perf_counter() - t0
    _save_result(dataset, "itemknn", res, {"best_k": best_k, "val_ndcg": best_ndcg, "fit_eval_sec": elapsed})
    print(f"[{dataset}][itemknn test k={best_k}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} ({elapsed:.1f}s)")
    return res


def run_bpr_mf(dataset: str, cfg: dict, device, max_time_sec: float = 600.0, seeds=(2026, 2027, 2028)):
    R_full, R_sub, R_val, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))

    # Tune (lr, l2) on val using primary seed
    best_cfg, best_val = (1e-3, 1e-4), -1.0
    for lr in (1e-3, 5e-4):
        for l2 in (1e-4, 1e-5):
            m, info = train_bpr_mf(
                R_sub, R_val, dim=64, lr=lr, l2=l2, batch_size=2048,
                eval_every=5, patience=6, max_epochs=80, eval_batch_size=bs,
                K=cfg["K"], device=device, seed=seeds[0], max_time_sec=min(60.0, max_time_sec),
            )
            if info["best_val_recall"] > best_val:
                best_val = info["best_val_recall"]
                best_cfg = (lr, l2)

    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])

    seed_results = []
    for s in seeds:
        # Train on R_full (early-stop still uses R_sub/R_val epochs or train with val split)
        m_sub, info = train_bpr_mf(
            R_sub, R_val, dim=64, lr=best_cfg[0], l2=best_cfg[1], batch_size=2048,
            eval_every=5, patience=8, max_epochs=150, eval_batch_size=bs,
            K=cfg["K"], device=device, seed=s, max_time_sec=max_time_sec,
        )
        r = evaluate(m_sub.get_scorer(), R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
        r.pop("_per_user", None)
        r.update(info)
        seed_results.append(r)

    # Aggregate mean ± std
    rec20 = [r["Recall@20"] for r in seed_results]
    ndcg20 = [r["NDCG@20"] for r in seed_results]
    summary = dict(seed_results[0])
    summary["Recall@20"] = float(np.mean(rec20))
    summary["Recall@20_std"] = float(np.std(rec20))
    summary["NDCG@20"] = float(np.mean(ndcg20))
    summary["NDCG@20_std"] = float(np.std(ndcg20))
    summary["tuned_lr"] = best_cfg[0]
    summary["tuned_l2"] = best_cfg[1]
    summary["seeds"] = list(seeds)
    summary["seed_runs"] = seed_results
    _save_result(dataset, "bpr_mf", summary)
    print(f"[{dataset}][bpr_mf] Recall@20={summary['Recall@20']:.4f}±{summary['Recall@20_std']:.4f} NDCG@20={summary['NDCG@20']:.4f}±{summary['NDCG@20_std']:.4f}")
    return summary


def run_lightgcn(dataset: str, cfg: dict, device, max_time_sec: float = None, seeds=None):
    R_full, R_sub, R_val, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 1.0))
    lg_cfg = cfg["lightgcn"]
    if max_time_sec is None:
        max_time_sec = float(lg_cfg.get("time_budget_sec", {}).get(dataset, 900))
    if seeds is None:
        seeds = lg_cfg.get("seeds", {}).get(dataset, [2026, 2027, 2028])
    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])

    seed_results = []
    for i, s in enumerate(seeds):
        m, info = train_lightgcn(
            R_sub, R_val, R_full=R_full,
            layers=lg_cfg["layers"], dim=lg_cfg["dim"],
            lr=lg_cfg["lr"], l2=lg_cfg["l2"],
            batch_size=lg_cfg["batch"], eval_every=lg_cfg["eval_every"],
            patience=lg_cfg["patience"], max_epochs=lg_cfg["max_epochs"],
            eval_batch_size=bs, K=cfg["K"], device=device, seed=s,
            max_time_sec=max_time_sec,
        )
        r = evaluate(m.get_scorer(), R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
        per_user = r.pop("_per_user", None)
        if i == 0 and per_user is not None:
            np.save(RES_DIR / f"per_user_{dataset}_lightgcn_recall.npy", per_user["recall"])
            np.save(RES_DIR / f"per_user_{dataset}_lightgcn_ndcg.npy", per_user["ndcg"])
            np.save(RES_DIR / f"per_user_{dataset}_lightgcn_valid.npy", per_user["valid"])
            if "tail_recall" in per_user:
                np.save(RES_DIR / f"per_user_{dataset}_lightgcn_tail_recall.npy", per_user["tail_recall"])
                np.save(RES_DIR / f"per_user_{dataset}_lightgcn_tail_valid.npy", per_user["tail_valid"])
        r.update(info)
        seed_results.append(r)

    rec20 = [r["Recall@20"] for r in seed_results]
    ndcg20 = [r["NDCG@20"] for r in seed_results]
    summary = dict(seed_results[0])
    summary["Recall@20"] = float(np.mean(rec20))
    summary["Recall@20_std"] = float(np.std(rec20))
    summary["NDCG@20"] = float(np.mean(ndcg20))
    summary["NDCG@20_std"] = float(np.std(ndcg20))
    summary["seeds"] = list(seeds)
    summary["n_seeds"] = len(seeds)
    summary["budget_limited"] = any(r.get("budget_limited", False) for r in seed_results)
    summary["retrained_on_R_full"] = True
    summary["seed_runs"] = seed_results
    _save_result(dataset, "lightgcn", summary)
    print(f"[{dataset}][lightgcn] Recall@20={summary['Recall@20']:.4f}±{summary['Recall@20_std']:.4f} NDCG@20={summary['NDCG@20']:.4f}±{summary['NDCG@20_std']:.4f} budget_limited={summary['budget_limited']}")
    return summary


def run_gfcf(dataset: str, cfg: dict, device):
    R_full, R_sub, R_val, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))
    ug_sub = assign_groups(np.asarray(R_sub.sum(1)).ravel(), cfg["groups"]["user"])
    ig_sub = assign_groups(np.asarray(R_sub.sum(0)).ravel(), cfg["groups"]["item"])

    t0 = time.perf_counter()
    best_cfg, best_ndcg = (128, 0.3), -1.0
    for k_svd in (64, 128):
        sc = GFCFScorer(R_sub, k_svd=k_svd, lam=0.3, device=device)
        for lam in (0.1, 0.3, 0.5, 1.0):
            sc.lam = lam
            r = evaluate(sc, R_sub, R_val, K=cfg["K"], user_groups=ug_sub, item_groups=ig_sub, batch_size=bs, extra_ks=())
            if r["NDCG@20"] > best_ndcg:
                best_ndcg = r["NDCG@20"]
                best_cfg = (k_svd, lam)

    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])
    scorer = GFCFScorer(R_full, k_svd=best_cfg[0], lam=best_cfg[1], device=device)
    res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
    elapsed = time.perf_counter() - t0
    _save_result(dataset, "gfcf", res, {"k_svd": best_cfg[0], "lam": best_cfg[1], "val_ndcg": best_ndcg, "fit_eval_sec": elapsed})
    print(f"[{dataset}][gfcf k={best_cfg[0]} lam={best_cfg[1]}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} ({elapsed:.1f}s)")
    return res


def run_turbocf(dataset: str, cfg: dict, device):
    """True Turbo-CF with Hadamard power s; order 2-3 where dense P_bar fits, order 1 block-wise otherwise."""
    R_full, R_sub, R_val, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 1.0))
    ug_sub = assign_groups(np.asarray(R_sub.sum(1)).ravel(), cfg["groups"]["user"])
    ig_sub = assign_groups(np.asarray(R_sub.sum(0)).ravel(), cfg["groups"]["item"])

    t_cfg = cfg.get("turbo_cf", {"s": [0.5, 0.7, 1.0, 1.5, 2.0], "alpha": [0.5], "c2": [0.0, 0.3], "c3": [0.0]})
    n_items = R_sub.shape[1]
    allow_higher_order = n_items <= 50000
    c2_grid = t_cfg["c2"] if allow_higher_order else [0.0]
    c3_grid = t_cfg["c3"] if allow_higher_order else [0.0]

    t0 = time.perf_counter()
    best_cfg, best_ndcg = (0.5, 1.0, 0.0, 0.0), -1.0
    if not allow_higher_order:
        # Fast block-wise Order-1 evaluation across all s values in one pass per alpha
        for alpha in t_cfg["alpha"]:
            res_map = evaluate_turbocf_order1_blockwise(
                R_sub, R_val, alpha=alpha, s_list=t_cfg["s"], K=cfg["K"],
                user_groups=ug_sub, item_groups=ig_sub, device=device, extra_ks=()
            )
            for s_val, r in res_map.items():
                if r["NDCG@20"] > best_ndcg:
                    best_ndcg = r["NDCG@20"]
                    best_cfg = (alpha, s_val, 0.0, 0.0)
        ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
        ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])
        ba, bs_pow, bc2, bc3 = best_cfg
        res = evaluate_turbocf_order1_blockwise(
            R_full, R_test, alpha=ba, s_list=[bs_pow], K=cfg["K"],
            user_groups=ug, item_groups=ig, device=device
        )[float(bs_pow)]
    else:
        c_pairs = [(c2, c3) for c2 in c2_grid for c3 in c3_grid if not (c2 == 0.0 and c3 != 0.0)]
        for alpha in t_cfg["alpha"]:
            for s_val in t_cfg["s"]:
                # Build P_bar ONCE per (alpha, s_val) when higher-order is allowed
                sc = TurboCFScorer(
                    R_sub, alpha=alpha, s=s_val,
                    c2=1.0, c3=0.0, device=device
                )
                for c2, c3 in c_pairs:
                    sc.c2 = float(c2)
                    sc.c3 = float(c3)
                    r = evaluate(sc, R_sub, R_val, K=cfg["K"], user_groups=ug_sub, item_groups=ig_sub, batch_size=bs, extra_ks=())
                    if r["NDCG@20"] > best_ndcg:
                        best_ndcg = r["NDCG@20"]
                        best_cfg = (alpha, s_val, c2, c3)
                del sc
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
        ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])
        ba, bs_pow, bc2, bc3 = best_cfg
        scorer = TurboCFScorer(R_full, alpha=ba, s=bs_pow, c2=bc2, c3=bc3, device=device)
        res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
    elapsed = time.perf_counter() - t0
    note = "full_order_1_to_3" if allow_higher_order else f"order_1_blockwise_only (dense P_bar OOM: ~{n_items*n_items*4/(1024**3):.1f} GB)"
    _save_result(dataset, "turbocf", res, {
        "alpha": ba, "s": bs_pow, "c2": bc2, "c3": bc3,
        "val_ndcg": best_ndcg, "fit_eval_sec": elapsed, "note": note,
    })
    print(f"[{dataset}][turbocf alpha={ba} s={bs_pow} c2={bc2} c3={bc3}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} ({elapsed:.1f}s)")
    return res


def run_chebycf(dataset: str, cfg: dict, device):
    R_full, R_sub, R_val, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))
    ug_sub = assign_groups(np.asarray(R_sub.sum(1)).ravel(), cfg["groups"]["user"])
    ig_sub = assign_groups(np.asarray(R_sub.sum(0)).ravel(), cfg["groups"]["item"])

    t0 = time.perf_counter()
    best_cfg, best_ndcg = (8, 1.0, 128, 0.2, 0.0), -1.0
    for order in (6, 8):
        for phi in (1.0, 2.0):
            for alpha_id in (0.0, 0.2):
                for beta in (0.0, 0.2):
                    sc = ChebyCFScorer(R_sub, order=order, phi=phi, eta=128, alpha=alpha_id, beta=beta, device=device)
                    r = evaluate(sc, R_sub, R_val, K=cfg["K"], user_groups=ug_sub, item_groups=ig_sub, batch_size=bs, extra_ks=())
                    if r["NDCG@20"] > best_ndcg:
                        best_ndcg = r["NDCG@20"]
                        best_cfg = (order, phi, 128, alpha_id, beta)
                    del sc
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])
    o, ph, et, al, be = best_cfg
    scorer = ChebyCFScorer(R_full, order=o, phi=ph, eta=et, alpha=al, beta=be, device=device)
    res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
    elapsed = time.perf_counter() - t0
    _save_result(dataset, "chebycf", res, {
        "order": o, "phi": ph, "eta": et, "alpha_ideal": al, "beta": be,
        "val_ndcg": best_ndcg, "fit_eval_sec": elapsed,
    })
    print(f"[{dataset}][chebycf order={o} phi={ph} alpha={al} beta={be}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} ({elapsed:.1f}s)")
    return res


def run_sgfcf(dataset: str, cfg: dict, device):
    R_full, R_sub, R_val, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))
    ug_sub = assign_groups(np.asarray(R_sub.sum(1)).ravel(), cfg["groups"]["user"])
    ig_sub = assign_groups(np.asarray(R_sub.sum(0)).ravel(), cfg["groups"]["item"])

    t0 = time.perf_counter()
    best_cfg, best_ndcg = (200, 0.5, 0.5, 2.0, 0.5), -1.0
    for k_svd in (128, 256):
        for gamma in (0.1, 0.5, 1.0):
            sc = SGFCFScorer(R_sub, k_svd=k_svd, eps=0.5, beta_1=0.5, beta_2=2.0, gamma=gamma, device=device)
            r = evaluate(sc, R_sub, R_val, K=cfg["K"], user_groups=ug_sub, item_groups=ig_sub, batch_size=bs, extra_ks=())
            if r["NDCG@20"] > best_ndcg:
                best_ndcg = r["NDCG@20"]
                best_cfg = (k_svd, 0.5, 0.5, 2.0, gamma)
            del sc
            if device.type == "cuda":
                torch.cuda.empty_cache()

    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), cfg["groups"]["user"])
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), cfg["groups"]["item"])
    k_s, ep, b1, b2, gm = best_cfg
    scorer = SGFCFScorer(R_full, k_svd=k_s, eps=ep, beta_1=b1, beta_2=b2, gamma=gm, device=device)
    res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
    elapsed = time.perf_counter() - t0
    _save_result(dataset, "sgfcf", res, {
        "k_svd": k_s, "eps": ep, "beta_1": b1, "beta_2": b2, "gamma": gm,
        "val_ndcg": best_ndcg, "fit_eval_sec": elapsed,
    })
    print(f"[{dataset}][sgfcf k={k_s} gamma={gm}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} ({elapsed:.1f}s)")
    return res


def run_poly_variant(dataset: str, method: str, cfg: dict, device, tag: str = "default"):
    tuned_path = RES_DIR / f"tuned_{dataset}_{tag}.json"
    if not tuned_path.exists():
        raise FileNotFoundError(f"Missing {tuned_path}. Run src.tuning.grid first.")
    with open(tuned_path, "r", encoding="utf-8") as f:
        tuned = json.load(f)

    raw_params = tuned[method]["params"]
    params = {
        "user": {int(k): v for k, v in raw_params["user"].items()},
        "item": {int(k): v for k, v in raw_params["item"].items()},
    }
    Gu = int(tuned["Gu"])
    Gi = int(tuned["Gi"])
    rescale = bool(tuned["rescale"])
    random_groups = bool(tuned.get("random_groups", False))
    group_seed = int(tuned.get("group_seed", cfg["seed"] + 999))

    R_full, _, _, R_test = load_processed(dataset)
    bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 1.0))
    ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), Gu)
    ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), Gi)
    if random_groups:
        rng = np.random.default_rng(group_seed)
        ug = rng.permutation(ug)
        ig = rng.permutation(ig)

    t0 = time.perf_counter()
    scorer = GroupedScorer(R_full, ug, ig, params, device=device, rescale=rescale)
    res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs)
    elapsed = time.perf_counter() - t0
    out_name = method if tag == "default" else f"{method}_{tag}"
    _save_result(dataset, out_name, res, {"val_ndcg": tuned[method]["val_ndcg"], "fit_eval_sec": elapsed, "tag": tag})
    print(f"[{dataset}][{out_name}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} ({elapsed:.1f}s)")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", nargs="+", required=True)
    parser.add_argument("--config", default=str(CFG_PATH))
    parser.add_argument("--max_time_sec", type=float, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--tag", default="default")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)
    print(f"[run] dataset={args.dataset}, methods={args.method}, device={device}, rss={get_rss_gb():.2f} GB")

    for m in args.method:
        t0 = time.perf_counter()
        if m == "mostpop":
            run_mostpop(args.dataset, cfg, device)
        elif m == "itemknn":
            run_itemknn(args.dataset, cfg, device)
        elif m == "bpr_mf":
            run_bpr_mf(args.dataset, cfg, device, max_time_sec=args.max_time_sec or 180.0, seeds=args.seeds or (2026, 2027, 2028))
        elif m == "lightgcn":
            run_lightgcn(args.dataset, cfg, device, max_time_sec=args.max_time_sec, seeds=args.seeds)
        elif m == "gfcf":
            run_gfcf(args.dataset, cfg, device)
        elif m == "turbocf":
            run_turbocf(args.dataset, cfg, device)
        elif m == "chebycf":
            run_chebycf(args.dataset, cfg, device)
        elif m == "sgfcf":
            run_sgfcf(args.dataset, cfg, device)
        elif m in ("globalpoly", "ug", "ig", "ug_ig", "ig_unconstrained", "ug_ig_unconstrained"):
            run_poly_variant(args.dataset, m, cfg, device, tag=args.tag)
        else:
            raise ValueError(f"Method {m} not yet wired in src/eval/run.py")
        save_run_log(RES_DIR / "logs", f"{args.dataset}_{m}", {
            "dataset": args.dataset,
            "method": m,
            "device": str(device),
            "wall_sec": time.perf_counter() - t0,
            "rss_gb": get_rss_gb(),
        })
        import gc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

