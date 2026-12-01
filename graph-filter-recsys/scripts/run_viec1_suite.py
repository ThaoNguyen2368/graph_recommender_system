"""VIEC 1 comprehensive experiment suite: 1e (5-seed val), 1f (safe UG), 1h (grouping ablation), 1j (density & intervention), 1k (extended Pareto & TailRecall constraint)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src.data.splits import assign_groups, make_val_split, to_binary_csr
from src.eval.metrics import eval_batch, evaluate
from src.eval.stats_tests import paired_bootstrap
from src.models.gf_cf import GFCFScorer
from src.models.poly_filter import GroupedScorer, PolyFilterEngine
from src.models.sgfcf import compute_homophilic_ratios
from src.models.turbo_cf import TurboCFScorer
from src.tuning.grid import run_stage1_cache, tune_stage2_3_from_cache, _coord_descent_gamma
from src.utils.common import compute_batch_size, get_device, load_yaml, set_seed


ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


# ----------------------------------------------------------------- 1f: Safe UG
def run_1f_safe_ug(datasets, cfg, device):
    """Use group-specific theta_g ONLY when val NDCG gain > 1 bootstrap SE; else fall back to GlobalPoly."""
    out = {}
    for ds in datasets:
        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_sub = sp.load_npz(d / "R_sub.npz")
        R_val = sp.load_npz(d / "R_val.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))

        tuned = json.load(open(RES_DIR / f"tuned_{ds}_default.json"))
        gp_p = {
            "user": {int(k): v for k, v in tuned["globalpoly"]["params"]["user"].items()},
            "item": {int(k): v for k, v in tuned["globalpoly"]["params"]["item"].items()},
        }
        ug_p = {
            "user": {int(k): v for k, v in tuned["ug"]["params"]["user"].items()},
            "item": {int(k): v for k, v in tuned["ug"]["params"]["item"].items()},
        }
        ug_sub = assign_groups(np.asarray(R_sub.sum(1)).ravel(), 3)
        ig_sub = assign_groups(np.asarray(R_sub.sum(0)).ravel(), 3)

        r_gp_val = evaluate(GroupedScorer(R_sub, ug_sub, ig_sub, gp_p, device=device), R_sub, R_val, K=20, user_groups=ug_sub, item_groups=ig_sub, batch_size=bs, extra_ks=())
        r_ug_val = evaluate(GroupedScorer(R_sub, ug_sub, ig_sub, ug_p, device=device), R_sub, R_val, K=20, user_groups=ug_sub, item_groups=ig_sub, batch_size=bs, extra_ks=())

        v_m = r_gp_val["_per_user"]["valid"]
        diff_arr = r_ug_val["_per_user"]["ndcg"][v_m] - r_gp_val["_per_user"]["ndcg"][v_m]
        rng = np.random.default_rng(cfg["seed"])
        boot_means = np.array([diff_arr[rng.integers(0, len(diff_arr), len(diff_arr))].mean() for _ in range(500)])
        se = float(boot_means.std())
        val_gain = float(diff_arr.mean())
        use_ug = val_gain > se

        ug_full = assign_groups(np.asarray(R_full.sum(1)).ravel(), 3)
        ig_full = assign_groups(np.asarray(R_full.sum(0)).ravel(), 3)
        chosen_p = ug_p if use_ug else gp_p
        r_test = evaluate(GroupedScorer(R_full, ug_full, ig_full, chosen_p, device=device), R_full, R_test, K=20, user_groups=ug_full, item_groups=ig_full, batch_size=bs, extra_ks=())
        r_test.pop("_per_user", None)

        out[ds] = {
            "val_gain_ndcg": val_gain,
            "val_bootstrap_se": se,
            "selected": "UG" if use_ug else "GlobalPoly (fallback)",
            "test_Recall@20": r_test["Recall@20"],
            "test_NDCG@20": r_test["NDCG@20"],
            "test_TailCov@20": r_test["TailCoverage@20"],
        }
        print(f"[1f][{ds}] val_gain={val_gain:+.5f}, SE={se:.5f} -> {out[ds]['selected']} | test NDCG@20={r_test['NDCG@20']:.4f}")
    json.dump(out, open(RES_DIR / "1f_safe_ug.json", "w"), indent=2)
    return out


# --------------------------------------------------------- 1e: 5-seed val split
def run_1e_val_stability(datasets, cfg, device):
    """Repeat 5 validation split seeds; report val vs test gain and parameter stability."""
    seeds = [2026, 2027, 2028, 2029, 2030]
    out = {}
    for ds in datasets:
        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))
        ug_full = assign_groups(np.asarray(R_full.sum(1)).ravel(), 3)
        ig_full = assign_groups(np.asarray(R_full.sum(0)).ravel(), 3)

        runs = []
        for s in seeds:
            R_sub, R_val = make_val_split(R_full, frac=0.1, seed=s, min_deg=3)
            # Temporarily evaluate GlobalPoly and UG on this split
            du_s = np.asarray(R_sub.sum(1)).ravel()
            di_s = np.asarray(R_sub.sum(0)).ravel().clip(min=1.0)
            ug_s = assign_groups(du_s, 3)

            # Use a compact search or full grid from cache logic on R_sub, R_val
            alphas = [0.4, 0.5, 0.6]
            c2s = [0.0, 0.1, 0.3, 0.5]
            c3s = [0.0, 0.1]
            gammas = [0.0, 0.1, 0.2]
            import itertools
            thetas = list(itertools.product(alphas, c2s, c3s))
            M_ndcg = np.zeros((len(thetas), len(gammas), R_sub.shape[0]), dtype=np.float32)
            vmask = np.zeros(R_sub.shape[0], dtype=bool)
            w_t = {g: torch.from_numpy((di_s ** -g).astype(np.float32)).to(device).unsqueeze(0) for g in gammas}
            for a in alphas:
                eng = PolyFilterEngine(R_sub, a, rescale=True, device=device)
                for start in range(0, R_sub.shape[0], bs):
                    end = min(start + bs, R_sub.shape[0])
                    X = torch.from_numpy(R_sub[start:end].toarray().astype(np.float32)).to(device)
                    tr = torch.from_numpy(R_sub[start:end].toarray()).to(device=device, dtype=torch.bool)
                    va = torch.from_numpy(R_val[start:end].toarray()).to(device=device, dtype=torch.float32)
                    x1 = eng.prop(X); x2 = eng.prop(x1); x3 = eng.prop(x2)
                    for c2, c3 in itertools.product(c2s, c3s):
                        ti = thetas.index((a, c2, c3))
                        base = x1 + (c2 * x2 if c2 else 0.0) + (c3 * x3 if c3 else 0.0)
                        for gi, gv in enumerate(gammas):
                            _, nd, vt, _ = eval_batch(base * w_t[gv], tr, va, K=20)
                            M_ndcg[ti, gi, start:end] = nd.cpu().numpy()
                            if ti == 0 and gi == 0:
                                vmask[start:end] = vt.cpu().numpy()

            mg = M_ndcg[:, :, vmask].mean(axis=2)
            bt, bg = divmod(int(np.argmax(mg)), len(gammas))
            ba, bc2, bc3 = thetas[bt]
            bgam = gammas[bg]
            gp_val = float(mg[bt, bg])

            ug_user = {}
            for g in range(3):
                m = vmask & (ug_s == g)
                bi = int(np.argmax(M_ndcg[:, bg, m].mean(axis=1)))
                ga, gc2, gc3 = thetas[bi]
                ug_user[g] = {"alpha": ga, "c2": gc2, "c3": gc3}
            ug_val = float(sum(M_ndcg[thetas.index((ug_user[g]["alpha"], ug_user[g]["c2"], ug_user[g]["c3"])), bg, vmask & (ug_s == g)].sum() for g in range(3)) / vmask.sum())

            gp_p = {"user": {g: {"alpha": ba, "c2": bc2, "c3": bc3} for g in range(3)}, "item": {h: {"gamma": bgam} for h in range(3)}}
            ug_p = {"user": ug_user, "item": {h: {"gamma": bgam} for h in range(3)}}
            rg = evaluate(GroupedScorer(R_full, ug_full, ig_full, gp_p, device=device), R_full, R_test, K=20, user_groups=ug_full, item_groups=ig_full, batch_size=bs, extra_ks=())
            ru = evaluate(GroupedScorer(R_full, ug_full, ig_full, ug_p, device=device), R_full, R_test, K=20, user_groups=ug_full, item_groups=ig_full, batch_size=bs, extra_ks=())
            runs.append({
                "seed": s,
                "val_gain_ndcg": ug_val - gp_val,
                "test_gain_ndcg": ru["NDCG@20"] - rg["NDCG@20"],
                "test_gain_recall": ru["Recall@20"] - rg["Recall@20"],
                "global_params": gp_p["user"][0],
                "ug_params": ug_user,
            })
        out[ds] = {
            "val_gain_mean": float(np.mean([r["val_gain_ndcg"] for r in runs])),
            "val_gain_std": float(np.std([r["val_gain_ndcg"] for r in runs])),
            "test_gain_ndcg_mean": float(np.mean([r["test_gain_ndcg"] for r in runs])),
            "test_gain_ndcg_std": float(np.std([r["test_gain_ndcg"] for r in runs])),
            "runs": runs,
        }
        print(f"[1e][{ds}] val_gain={out[ds]['val_gain_mean']:+.5f}±{out[ds]['val_gain_std']:.5f} | test_gain={out[ds]['test_gain_ndcg_mean']:+.5f}±{out[ds]['test_gain_ndcg_std']:.5f}")
    json.dump(out, open(RES_DIR / "1e_val_stability.json", "w"), indent=2)
    return out


# -------------------------------------------- 1h: Grouping variable ablation
def run_1h_grouping_ablation(datasets, cfg, device):
    """Compare grouping variables for UG: degree vs homophilic_ratio vs mainstream vs random."""
    out = {}
    for ds in datasets:
        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_sub = sp.load_npz(d / "R_sub.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))

        cache = run_stage1_cache(ds, cfg, device, rescale=True, search_mode="grid")
        valid_mask = cache["valid_mask"]
        M_ndcg = cache["M_ndcg"]
        best_g_idx = cache["best_g_idx"]
        theta_list = cache["theta_list"]
        best_gamma = cache["best_gamma"]

        # Compute 4 grouping variables on R_sub and R_full
        du_sub = np.asarray(R_sub.sum(1)).ravel()
        du_full = np.asarray(R_full.sum(1)).ravel()
        di_sub = np.asarray(R_sub.sum(0)).ravel()
        di_full = np.asarray(R_full.sum(0)).ravel()

        homo_u_sub, _ = compute_homophilic_ratios(R_sub)
        homo_u_full, _ = compute_homophilic_ratios(R_full)

        # Mainstream score: mean popularity (degree) of items interacted by user u
        main_sub = np.asarray((R_sub @ di_sub)).ravel() / np.maximum(du_sub, 1.0)
        main_full = np.asarray((R_full @ di_full)).ravel() / np.maximum(du_full, 1.0)

        rng = np.random.default_rng(cfg["seed"])
        rand_perm = rng.permutation(len(du_sub))

        groupings = {
            "degree": (assign_groups(du_sub, 3), assign_groups(du_full, 3)),
            "homophilic_ratio": (assign_groups(homo_u_sub, 3), assign_groups(homo_u_full, 3)),
            "mainstream": (assign_groups(main_sub, 3), assign_groups(main_full, 3)),
            "random": (assign_groups(du_sub, 3)[rand_perm], assign_groups(du_full, 3)[rand_perm]),
        }

        ig_full = assign_groups(di_full, 3)
        out[ds] = {}
        for gname, (ug_s, ug_f) in groupings.items():
            ug_user = {}
            for g in range(3):
                m = valid_mask & (ug_s == g)
                bi = int(np.argmax(M_ndcg[:, best_g_idx, m].mean(axis=1)))
                ba, bc2, bc3 = theta_list[bi]
                ug_user[g] = {"alpha": ba, "c2": bc2, "c3": bc3}
            params = {"user": ug_user, "item": {h: {"gamma": best_gamma} for h in range(3)}}
            res = evaluate(GroupedScorer(R_full, ug_f, ig_full, params, device=device), R_full, R_test, K=20, user_groups=ug_f, item_groups=ig_full, batch_size=bs, extra_ks=())
            out[ds][gname] = {
                "Recall@20": res["Recall@20"],
                "NDCG@20": res["NDCG@20"],
                "TailCoverage@20": res["TailCoverage@20"],
                "ARP@20": res["ARP@20"],
                "params": ug_user,
            }
            print(f"[1h][{ds}][{gname:16s}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f} TailCov={res['TailCoverage@20']:.4f}")
    json.dump(out, open(RES_DIR / "1h_grouping_ablation.json", "w"), indent=2)
    return out


# ------------------------------------ 1j: Density subsample & Degree intervention
def run_1j_density_and_intervention(datasets, cfg, device):
    """Subsample 50% and 75% of train edges; also intervene on high-degree users by thinning edges."""
    out = {}
    rng = np.random.default_rng(cfg["seed"])
    for ds in datasets:
        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))

        tuned = json.load(open(RES_DIR / f"tuned_{ds}_default.json"))
        gp_p = {"user": {int(k): v for k, v in tuned["globalpoly"]["params"]["user"].items()}, "item": {int(k): v for k, v in tuned["globalpoly"]["params"]["item"].items()}}
        ug_p = {"user": {int(k): v for k, v in tuned["ug"]["params"]["user"].items()}, "item": {int(k): v for k, v in tuned["ug"]["params"]["item"].items()}}

        out[ds] = {"density_subsample": {}, "degree_intervention": {}}
        coo = R_full.tocoo()
        n_edges = len(coo.row)
        for frac in (0.5, 0.75, 1.0):
            if frac < 1.0:
                keep = rng.random(n_edges) < frac
                R_den = to_binary_csr(coo.row[keep], coo.col[keep], R_full.shape)
            else:
                R_den = R_full
            ug_d = assign_groups(np.asarray(R_den.sum(1)).ravel(), 3)
            ig_d = assign_groups(np.asarray(R_den.sum(0)).ravel(), 3)
            rg = evaluate(GroupedScorer(R_den, ug_d, ig_d, gp_p, device=device), R_den, R_test, K=20, user_groups=ug_d, item_groups=ig_d, batch_size=bs, extra_ks=())
            ru = evaluate(GroupedScorer(R_den, ug_d, ig_d, ug_p, device=device), R_den, R_test, K=20, user_groups=ug_d, item_groups=ig_d, batch_size=bs, extra_ks=())
            out[ds]["density_subsample"][str(frac)] = {
                "nnz": int(R_den.nnz),
                "globalpoly_ndcg": rg["NDCG@20"],
                "ug_ndcg": ru["NDCG@20"],
                "diff_ndcg": ru["NDCG@20"] - rg["NDCG@20"],
            }

        # Degree intervention: thin top-degree users (UG2) down to 30% of their edges and evaluate UG vs GlobalPoly
        du = np.asarray(R_full.sum(1)).ravel()
        ug_orig = assign_groups(du, 3)
        keep_mask = np.ones(n_edges, dtype=bool)
        is_ug2 = ug_orig[coo.row] == 2
        keep_mask[is_ug2] = rng.random(int(is_ug2.sum())) < 0.3
        R_int = to_binary_csr(coo.row[keep_mask], coo.col[keep_mask], R_full.shape)
        ug_int = assign_groups(np.asarray(R_int.sum(1)).ravel(), 3)
        ig_int = assign_groups(np.asarray(R_int.sum(0)).ravel(), 3)
        rg_i = evaluate(GroupedScorer(R_int, ug_int, ig_int, gp_p, device=device), R_int, R_test, K=20, user_groups=ug_int, item_groups=ig_int, batch_size=bs, extra_ks=())
        ru_i = evaluate(GroupedScorer(R_int, ug_int, ig_int, ug_p, device=device), R_int, R_test, K=20, user_groups=ug_int, item_groups=ig_int, batch_size=bs, extra_ks=())
        out[ds]["degree_intervention"] = {
            "globalpoly_ndcg": rg_i["NDCG@20"],
            "ug_ndcg": ru_i["NDCG@20"],
            "diff_ndcg": ru_i["NDCG@20"] - rg_i["NDCG@20"],
        }
        print(f"[1j][{ds}] density={out[ds]['density_subsample']} | intervention={out[ds]['degree_intervention']}")
    json.dump(out, open(RES_DIR / "1j_density_intervention.json", "w"), indent=2)
    return out


# ------------------------------------ 1k: Unified Pareto + TailRecall metric
def run_1k_pareto_extended(datasets, cfg, device):
    """Pareto points for GlobalPoly, UG, Turbo-CF, GF-CF + bottom-20% item tail definition."""
    out = {}
    gammas = [float(x) for x in cfg["grid"]["gamma"]]
    for ds in datasets:
        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 0.5))
        di = np.asarray(R_full.sum(0)).ravel()
        ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), 3)
        ig = assign_groups(di, 3)
        # Second long-tail definition: bottom 20% least-popular items (G=5 group 0)
        ig_bot20 = assign_groups(di, 5)
        ig_bot20_bin = np.where(ig_bot20 == 0, 0, 1)

        tuned = json.load(open(RES_DIR / f"tuned_{ds}_default.json"))
        gp_user = {int(k): v for k, v in tuned["globalpoly"]["params"]["user"].items()}
        ug_user = {int(k): v for k, v in tuned["ug"]["params"]["user"].items()}

        ds_out = {"GlobalPoly": [], "UG": [], "GF-CF": [], "Turbo-CF": []}
        for gv in gammas:
            for name, u_p in [("GlobalPoly", gp_user), ("UG", ug_user)]:
                p = {"user": u_p, "item": {h: {"gamma": gv} for h in range(3)}}
                r = evaluate(GroupedScorer(R_full, ug, ig, p, device=device), R_full, R_test, K=20, user_groups=ug, item_groups=ig, batch_size=bs, extra_ks=())
                r_b20 = evaluate(GroupedScorer(R_full, ug, ig_bot20_bin, p, device=device), R_full, R_test, K=20, user_groups=ug, item_groups=ig_bot20_bin, batch_size=bs, extra_ks=())
                ds_out[name].append({
                    "gamma": gv,
                    "NDCG@20": r["NDCG@20"],
                    "TailCoverage@20": r["TailCoverage@20"],
                    "TailRecall@20": r["item_groups"]["0"]["Recall@20"],
                    "Bot20_TailCov@20": r_b20["TailCoverage@20"],
                    "Bot20_TailRec@20": r_b20["item_groups"]["0"]["Recall@20"],
                })
        # Add GF-CF and Turbo-CF single points from saved JSONs
        for mname, key in [("GF-CF", "gfcf"), ("Turbo-CF", "turbocf")]:
            jd = json.load(open(RES_DIR / f"{ds}_{key}.json"))
            ds_out[mname].append({
                "NDCG@20": jd["NDCG@20"],
                "TailCoverage@20": jd["TailCoverage@20"],
                "TailRecall@20": jd["item_groups"]["0"]["Recall@20"],
            })
        out[ds] = ds_out
        print(f"[1k][{ds}] extended Pareto saved")
    json.dump(out, open(RES_DIR / "1k_pareto_extended.json", "w"), indent=2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["1f", "1e", "1h", "1j", "1k"])
    parser.add_argument("--datasets", nargs="+", default=["gowalla", "yelp2018"])
    args = parser.parse_args()

    cfg = load_yaml(CFG_PATH)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)

    if "1f" in args.tasks:
        run_1f_safe_ug(args.datasets + ["amazon-book"], cfg, device)
    if "1e" in args.tasks:
        run_1e_val_stability(args.datasets, cfg, device)
    if "1h" in args.tasks:
        run_1h_grouping_ablation(args.datasets, cfg, device)
    if "1j" in args.tasks:
        run_1j_density_and_intervention(args.datasets, cfg, device)
    if "1k" in args.tasks:
        run_1k_pareto_extended(args.datasets, cfg, device)


if __name__ == "__main__":
    main()

