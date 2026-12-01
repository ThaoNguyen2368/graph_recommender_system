#!/usr/bin/env bash
set -euo pipefail

cd /home/fit03/big/graph-filter-recsys
export PYTHONPATH=.
PY="/home/fit03/big/venv/bin/python"

echo "=== [1i] ChebyCF & SGFCF on Yelp2018 and Amazon-Book ==="
$PY -u -m src.eval.run --dataset yelp2018 --method chebycf sgfcf
$PY -u -m src.eval.run --dataset amazon-book --method chebycf sgfcf

echo "=== [1f, 1e, 1h, 1j, 1k] VIEC 1 suite ==="
$PY -u scripts/run_viec1_suite.py --tasks 1f 1h 1j 1k 1e --datasets gowalla yelp2018

echo "=== [1d & 1l] ML-20M accuracy & Total Time-to-Solution ==="
$PY -u scripts/run_1d_1l.py

echo "=== [1c] LightGCN 900s/seed + R_full retrain on Gowalla and Yelp2018 ==="
$PY -u -m src.eval.run --dataset gowalla --method lightgcn
$PY -u -m src.eval.run --dataset yelp2018 --method lightgcn

echo "=== ALL VIEC 1 DONE ==="

