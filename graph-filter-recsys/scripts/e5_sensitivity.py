"""E5: Sensitivity analysis for number of degree groups G in {1, 2, 3, 5}."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src.data.splits import assign_groups
from src.eval.metrics import evaluate
from src.models.poly_filter import GroupedScorer
from src.tuning.grid import tune_three_stage
from src.utils.common import compute_batch_size, get_device, load_yaml, set_seed


ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["gowalla", "yelp2018"])
    parser.add_argument("--groups", nargs="+", type=int, default=[1, 2, 3, 5])
    args = parser.parse_args()

    cfg = load_yaml(CFG_PATH)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)

    all_out = {}
    for ds in args.datasets:
        all_out[ds] = {}
        d = PROC_DIR / ds
        R_full = sp.load_npz(d / "R_full.npz")
        R_test = sp.load_npz(d / "R_test.npz")
        bs = compute_batch_size(*R_full.shape, mem_budget_gb=cfg.get("mem_budget_gb", 1.0))

        for G in args.groups:
            if G == 1:
                # G=1 is GlobalPoly
                tuned_path = RES_DIR / f"tuned_{ds}_default.json"
                if tuned_path.exists():
                    with open(tuned_path, "r", encoding="utf-8") as f:
                        tuned = json.load(f)
                else:
                    tuned = tune_three_stage(ds, cfg, device=device, Gu_override=1, Gi_override=1, tag="G1")
                gp = tuned["globalpoly"]["params"]
                p0 = gp["user"].get("0", gp["user"].get(0))
                g0 = gp["item"].get("0", gp["item"].get(0))
                params = {"user": {0: p0}, "item": {0: g0}}
            elif G == 3 and (RES_DIR / f"tuned_{ds}_default.json").exists():
                with open(RES_DIR / f"tuned_{ds}_default.json", "r", encoding="utf-8") as f:
                    tuned = json.load(f)
                raw = tuned["ug_ig"]["params"]
                params = {
                    "user": {int(k): v for k, v in raw["user"].items()},
                    "item": {int(k): v for k, v in raw["item"].items()},
                }
            else:
                tuned = tune_three_stage(ds, cfg, device=device, Gu_override=G, Gi_override=G, tag=f"G{G}")
                raw = tuned["ug_ig"]["params"]
                params = {
                    "user": {int(k): v for k, v in raw["user"].items()},
                    "item": {int(k): v for k, v in raw["item"].items()},
                }

            ug = assign_groups(np.asarray(R_full.sum(1)).ravel(), G)
            ig = assign_groups(np.asarray(R_full.sum(0)).ravel(), G)
            scorer = GroupedScorer(R_full, ug, ig, params, device=device, rescale=True)
            res = evaluate(scorer, R_full, R_test, K=cfg["K"], user_groups=ug, item_groups=ig, batch_size=bs, extra_ks=())
            gp_file = RES_DIR / f"{ds}_globalpoly.json"
            gp_ndcg = json.load(open(gp_file))["NDCG@20"] if gp_file.exists() else tuned["globalpoly"]["val_ndcg"]

            all_out[ds][str(G)] = {
                "globalpoly_ndcg": float(gp_ndcg),
                "ug_ig_ndcg": float(res["NDCG@20"]),
                "ug_ig_recall": float(res["Recall@20"]),
                "arp": float(res["ARP@20"]),
                "tail_cov": float(res["TailCoverage@20"]),
            }
            print(f"[E5][{ds}][G={G}] Recall@20={res['Recall@20']:.4f} NDCG@20={res['NDCG@20']:.4f}")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RES_DIR / "e5_group_sensitivity.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"[E5] saved {out_path}")


if __name__ == "__main__":
    main()

