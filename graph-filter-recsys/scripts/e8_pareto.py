"""E8: Pareto trade-off between accuracy (NDCG@20/Recall@20) and long-tail coverage / ARP by sweeping gamma."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src.data.splits import assign_groups
from src.eval.metrics import evaluate
from src.models.poly_filter import GroupedScorer
from src.utils.common import compute_batch_size, get_device, load_yaml


ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["gowalla", "yelp2018"])
    args = parser.parse_args()

    cfg = load_yaml(CFG_PATH)
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)
    gammas = [float(x) for x in cfg["grid"]["gamma"]]

    all_out = {}
    for ds in args.datasets:
        tuned_path = RES_DIR / f"tuned_{ds}_default.json"
        if not tuned_path.exists():
            print(f"[skip] {tuned_path} not found")
            continue
        with open(tuned_path, "r", encoding="utf-8") as f:
            tuned = json.load(f)
        ug_user = {int(k): v for k, v in tuned["ug"]["params"]["user"].items()}

        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), 3)
        ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), 3)
        bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 1.0))

        all_out[ds] = []
        for g_val in gammas:
            params = {"user": ug_user, "item": {h: {"gamma": g_val} for h in range(3)}}
            scorer = GroupedScorer(R_full, ug, ig, params, device=device, rescale=True)
            res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs, extra_ks=())
            row = {
                "gamma": g_val,
                "Recall@20": float(res["Recall@20"]),
                "NDCG@20": float(res["NDCG@20"]),
                "ARP@20": float(res["ARP@20"]),
                "TailCoverage@20": float(res["TailCoverage@20"]),
                "ItemCoverage@20": float(res["ItemCoverage@20"]),
            }
            all_out[ds].append(row)
            print(f"[E8][{ds}][gamma={g_val}] NDCG@20={row['NDCG@20']:.4f} TailCov={row['TailCoverage@20']:.4f} ARP={row['ARP@20']:.1f}")

    out_path = RES_DIR / "e8_pareto.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"[E8] saved {out_path}")


if __name__ == "__main__":
    main()

