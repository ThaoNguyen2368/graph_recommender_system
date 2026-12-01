"""Run 5-seed A6 (random groups) for UG, IG, UG+IG and paired bootstrap (NDCG@20 & TailRecall@20)."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.eval.run import run_poly_variant
from src.eval.stats_tests import paired_bootstrap
from src.tuning.grid import run_stage1_cache, tune_stage2_3_from_cache
from src.utils.common import get_device, load_yaml, set_seed


ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


def run_a6(dataset: str, cfg: dict, device, search_mode: str = "grid"):
    seeds = cfg.get("a6_seeds", [2026, 2027, 2028, 2029, 2030])
    by_variant = {"ug": [], "ig": [], "ug_ig": []}
    # Compute Stage 1 M_ndcg ONCE since GlobalPoly does not depend on group assignment!
    cache = run_stage1_cache(dataset, cfg, device, rescale=True, search_mode=search_mode)
    for gs in seeds:
        tag = f"a6_s{gs}"
        tune_stage2_3_from_cache(
            cache, cfg, device=device, rescale=True,
            random_groups=True, group_seed=gs, tag=tag, include_unconstrained=False
        )
        for v in ("ug", "ig", "ug_ig"):
            r = run_poly_variant(dataset, v, cfg, device, tag=tag)
            by_variant[v].append({
                "seed": gs,
                "Recall@20": r["Recall@20"],
                "NDCG@20": r["NDCG@20"],
                "TailCoverage@20": r["TailCoverage@20"],
                "ARP@20": r["ARP@20"],
            })

    summary = {"dataset": dataset, "seeds": seeds, "variants": {}}
    for v, runs in by_variant.items():
        summary["variants"][v] = {
            "Recall@20_mean": float(np.mean([x["Recall@20"] for x in runs])),
            "Recall@20_std": float(np.std([x["Recall@20"] for x in runs])),
            "NDCG@20_mean": float(np.mean([x["NDCG@20"] for x in runs])),
            "NDCG@20_std": float(np.std([x["NDCG@20"] for x in runs])),
            "TailCoverage@20_mean": float(np.mean([x["TailCoverage@20"] for x in runs])),
            "TailCoverage@20_std": float(np.std([x["TailCoverage@20"] for x in runs])),
            "runs": runs,
        }
        s = summary["variants"][v]
        print(f"[A6][{dataset}][{v}] Recall@20={s['Recall@20_mean']:.4f}±{s['Recall@20_std']:.4f} NDCG@20={s['NDCG@20_mean']:.4f}±{s['NDCG@20_std']:.4f}")

    out_path = RES_DIR / f"{dataset}_a6.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_bootstrap(dataset: str, cfg: dict):
    v_ndcg = np.load(RES_DIR / f"per_user_{dataset}_globalpoly_valid.npy")
    gp_ndcg = np.load(RES_DIR / f"per_user_{dataset}_globalpoly_ndcg.npy")[v_ndcg]

    tv_path = RES_DIR / f"per_user_{dataset}_globalpoly_tail_valid.npy"
    has_tail = tv_path.exists()
    if has_tail:
        v_tail = np.load(tv_path)
        gp_tail = np.load(RES_DIR / f"per_user_{dataset}_globalpoly_tail_recall.npy")[v_tail]

    out = {"dataset": dataset, "n_boot": int(cfg["bootstrap"]["n"]), "comparisons": {}}
    for m in ("ug", "ig", "ug_ig"):
        p_ndcg = RES_DIR / f"per_user_{dataset}_{m}_ndcg.npy"
        if not p_ndcg.exists():
            continue
        m_ndcg = np.load(p_ndcg)[v_ndcg]
        diff, lo, hi = paired_bootstrap(m_ndcg, gp_ndcg, n=int(cfg["bootstrap"]["n"]), seed=cfg["seed"])
        entry = {"ndcg20": {"diff": diff, "ci_low": lo, "ci_high": hi}}
        if has_tail and (RES_DIR / f"per_user_{dataset}_{m}_tail_recall.npy").exists():
            m_tail = np.load(RES_DIR / f"per_user_{dataset}_{m}_tail_recall.npy")[v_tail]
            tdiff, tlo, thi = paired_bootstrap(m_tail, gp_tail, n=int(cfg["bootstrap"]["n"]), seed=cfg["seed"])
            entry["tail_recall20"] = {"diff": tdiff, "ci_low": tlo, "ci_high": thi}
        out["comparisons"][m] = entry
        print(f"[Bootstrap][{dataset}][{m} vs GlobalPoly] NDCG@20={diff:+.5f} [{lo:+.5f}, {hi:+.5f}]",
              f"| TailRec@20={entry.get('tail_recall20', {}).get('diff', 0):+.5f} [{entry.get('tail_recall20', {}).get('ci_low', 0):+.5f}, {entry.get('tail_recall20', {}).get('ci_high', 0):+.5f}]" if has_tail else "")

    out_path = RES_DIR / f"{dataset}_bootstrap.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--search", default="grid", choices=["grid", "random"])
    parser.add_argument("--skip_a6", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(CFG_PATH)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)

    if not args.skip_a6:
        run_a6(args.dataset, cfg, device, search_mode=args.search)
    run_bootstrap(args.dataset, cfg)


if __name__ == "__main__":
    main()

