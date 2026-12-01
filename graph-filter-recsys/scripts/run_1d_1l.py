"""1d (ML-20M accuracy across methods) and 1l (Total time-to-solution including tuning)."""
import json
import time
from pathlib import Path

from src.eval.run import run_chebycf, run_gfcf, run_mostpop, run_poly_variant
from src.tuning.grid import tune_three_stage
from src.utils.common import get_device, load_yaml, set_seed


ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "default.yaml"


def main():
    cfg = load_yaml(CFG_PATH)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"), min_free_gb=2.0)

    # 1d: ML-20M tuning (random 100) + evaluation
    t0 = time.perf_counter()
    tuned_ml = tune_three_stage("ml-20m", cfg, device=device, rescale=True, search_mode="random", n_trials=100, tag="default")
    tune_sec_ml = tuned_ml["tune_sec"]

    run_mostpop("ml-20m", cfg, device)
    run_gfcf("ml-20m", cfg, device)
    run_chebycf("ml-20m", cfg, device)
    for m in ("globalpoly", "ug", "ig", "ug_ig"):
        run_poly_variant("ml-20m", m, cfg, device, tag="default")

    # 1l: Total time-to-solution (tuning + fit + test eval) for 100% data
    total_time = {}
    for ds in ("gowalla", "yelp2018", "amazon-book", "ml-20m"):
        t_path = RES_DIR / f"tuned_{ds}_default.json"
        t_sec = json.load(open(t_path))["tune_sec"] if t_path.exists() else None
        ds_times = {"tune_sec": t_sec}
        for m in ("globalpoly", "ug", "ig", "ug_ig", "gfcf", "turbocf", "chebycf", "sgfcf", "lightgcn"):
            m_path = RES_DIR / f"{ds}_{m}.json"
            if not m_path.exists():
                continue
            md = json.load(open(m_path))
            if m in ("globalpoly", "ug", "ig", "ug_ig"):
                eval_s = md.get("fit_eval_sec", 0.0)
                ds_times[m] = {
                    "tune_sec": t_sec,
                    "fit_eval_sec": eval_s,
                    "total_time_to_solution_sec": (t_sec or 0.0) + eval_s,
                }
            elif m == "lightgcn":
                ds_times[m] = {
                    "time_to_best_sec": md.get("time_to_best_sec"),
                    "retrain_full_sec": md.get("retrain_full_sec"),
                    "total_time_to_solution_sec": (md.get("time_to_best_sec") or 0.0) + (md.get("retrain_full_sec") or 0.0),
                }
            else:
                ds_times[m] = {"total_time_to_solution_sec": md.get("fit_eval_sec")}
        total_time[ds] = ds_times

    total_time["definitions"] = {
        "3.78s_sparse_chain": "Single forward pass (PolyFilterEngine init + 1 prop on 512 users) on full Amazon-Book (52,643 users, 91,599 items) in E7.",
        "704MB_peak_gpu": "torch.cuda.max_memory_allocated() during E7 sparse_chain benchmark on Amazon-Book.",
        "spark_java11_note": "PySpark 4.2.1 failed with JAVA_GATEWAY_EXITED because system only has OpenJDK 11 (requires Java 17+).",
    }
    json.dump(total_time, open(RES_DIR / "1l_total_time_to_solution.json", "w"), indent=2)
    print(f"[1d & 1l] completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

