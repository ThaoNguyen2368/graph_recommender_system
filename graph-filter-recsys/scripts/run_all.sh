#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="."
PY="${PYTHON:-/home/fit03/big/venv/bin/python}"

# 1. Self-tests and unit tests
$PY scripts/selftest.py
$PY -m pytest -v tests/

# 2. Download & prepare datasets (Gowalla, Yelp2018, Amazon-Book, MovieLens-20M)
$PY -m src.data.download --dataset gowalla yelp2018 amazon-book ml-20m
$PY -m src.data.prepare --dataset gowalla yelp2018 amazon-book ml-20m
$PY scripts/e1_dataset_stats.py --datasets gowalla yelp2018 amazon-book ml-20m

# 3. Main tuning, baselines, and 5-seed A6 + Bootstrap on Gowalla, Yelp2018, Amazon-Book
for ds in gowalla yelp2018; do
  $PY -u -m src.tuning.grid --dataset "$ds" --search grid
  $PY -u -m src.eval.run --dataset "$ds" --method mostpop itemknn gfcf chebycf sgfcf turbocf globalpoly ug ig ug_ig ig_unconstrained ug_ig_unconstrained
  $PY -u scripts/run_a6_and_bootstrap.py --dataset "$ds" --search grid
  $PY -u -m src.eval.run --dataset "$ds" --method bpr_mf lightgcn
done

$PY -u -m src.tuning.grid --dataset amazon-book --search random --n_trials 150
$PY -u -m src.eval.run --dataset amazon-book --method mostpop itemknn gfcf chebycf sgfcf turbocf globalpoly ug ig ug_ig ig_unconstrained ug_ig_unconstrained
$PY -u scripts/run_a6_and_bootstrap.py --dataset amazon-book --search random
$PY -u -m src.eval.run --dataset amazon-book --method lightgcn

# 4. VIEC 1 extended checks (1f, 1h, 1j, 1k, 1e) & ML-20M (1d, 1l)
$PY -u scripts/run_viec1_suite.py --tasks 1f 1h 1j 1k 1e --datasets gowalla yelp2018
$PY -u scripts/run_1d_1l.py

# 5. Sensitivity (E5), Preprocessing Benchmark (E6), Scalability (E7), Pareto (E8)
$PY -u scripts/e5_sensitivity.py --datasets gowalla yelp2018 --groups 1 3 5
$PY -u benchmarks/preprocess_bench.py --engines pandas polars spark --slices 1000000 5000000 10000000 --repeats 3
$PY -u benchmarks/scalability.py --datasets ml-20m amazon-book --fractions 0.1 0.25 0.5
$PY -u scripts/e8_pareto.py --datasets gowalla yelp2018

# 6. Generate all tables (T1-T7) and figures (F1, F3-F7)
$PY scripts/make_tables.py
$PY scripts/make_figures.py
mkdir -p paper/figures && cp results/figures/*.png paper/figures/
