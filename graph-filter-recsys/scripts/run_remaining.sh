#!/usr/bin/env bash
set -euo pipefail

cd /home/fit03/big/graph-filter-recsys
export PYTHONPATH=.
PY="/home/fit03/big/venv/bin/python"

echo "=== [1/7] Amazon-Book: A6 (5 seeds) + Bootstrap ==="
$PY -u scripts/run_a6_and_bootstrap.py --dataset amazon-book --search random

echo "=== [2/7] Amazon-Book: LightGCN (batch=4096, lr=2e-3, retrain R_full) ==="
$PY -u -m src.eval.run --dataset amazon-book --method lightgcn

echo "=== [3/7] E5: Group sensitivity G in {1, 3, 5} ==="
$PY -u scripts/e5_sensitivity.py --datasets gowalla yelp2018 --groups 1 3 5

echo "=== [4/7] E6: Preprocessing benchmark (pandas vs Polars vs PySpark, 1M/5M/10M) ==="
$PY -u benchmarks/preprocess_bench.py --engines pandas polars spark --slices 1000000 5000000 10000000 --repeats 3

echo "=== [5/7] E7: Scalability (ml-20m & amazon-book, 0.1/0.25/0.5) ==="
$PY -u benchmarks/scalability.py --datasets ml-20m amazon-book --fractions 0.1 0.25 0.5

echo "=== [6/7] E8: Pareto (gowalla & yelp2018) ==="
$PY -u scripts/e8_pareto.py --datasets gowalla yelp2018

echo "=== [7/7] Generate all tables and figures ==="
$PY scripts/make_tables.py
$PY scripts/make_figures.py

echo "=== ALL DONE ==="

