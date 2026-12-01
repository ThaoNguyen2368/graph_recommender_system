# Milestone D1: Data Pipeline, Shared Evaluator, and Unit Tests

## Completed
- Initialized repository at `/home/fit03/big/graph-filter-recsys` with `configs/default.yaml` and `configs/datasets.yaml`.
- Installed required dependencies into `/home/fit03/big/venv` (`torch 2.14.1`, `scipy`, `pandas`, `polars 2.0.0`, `pyspark 4.2.1`, `matplotlib`, `pyyaml`, `pytest`, `requests`).
- Ported reference scripts (`scripts/gf_ref.py`, `scripts/selftest.py`) and verified `8/8` tests pass in `selftest.py`.
- Implemented `src/data/download.py`, `src/data/prepare.py`, `src/data/splits.py`, `src/eval/metrics.py`, `src/eval/stats_tests.py`, and `src/utils/common.py`.
- Downloaded and prepared all 4 datasets (`gowalla`, `yelp2018`, `amazon-book`, `ml-20m`):
  - `gowalla`: 29,858 users, 40,981 items, 810,128 train / 217,242 test (1,027,370 total)
  - `yelp2018`: 31,668 users, 38,048 items, 1,237,259 train / 324,147 test (1,561,406 total)
  - `amazon-book`: 52,643 users, 91,599 items, 2,380,730 train / 603,378 test (2,984,108 total)
  - `ml-20m`: 129,757 users, 11,508 items, 7,930,056 train / 1,981,823 test (9,911,879 total after rating>=4 & 10-core)
- Generated E1 outputs: `results/e1_dataset_stats.json`, `results/tables/T1_datasets.md`, `results/figures/f1_degree_dist.(png|pdf)`.
- Passed `5/5` D1 unit tests in `tests/test_d1.py` (metric by hand, train masking, degree-quantile group partitioning, no val/test leakage, evaluator consistency).

## Open Issues / Notes
- GPU RTX A6000 currently has ~1.1 GB free VRAM due to another process; `get_device(pref="auto", min_free_gb=0.5)` automatically manages device selection and falls back to CPU when needed.
- Next: D2 baselines (`MostPop`, `ItemKNN`, `BPR-MF`, `LightGCN`) and baseline reproduction check on Gowalla.

