# Degree-Group-Adaptive Graph Filtering for Training-free Collaborative Filtering

Reproducible codebase for the Big Data course project & paper ([paper/paper_vi.md](paper/paper_vi.md), [report/report_vi.md](report/report_vi.md)).

## 1. Environment Setup
```bash
conda activate /home/fit03/big/venv
# Or install into a fresh Python 3.10+ environment:
pip install -r requirements.txt
```

## 2. Verify Tests
```bash
cd /home/fit03/big/graph-filter-recsys
export PYTHONPATH=.
python scripts/selftest.py
pytest -v tests/
```

## 3. Reproduce Everything End-to-End
```bash
bash scripts/run_all.sh
```
*(You can override the Python binary via `PYTHON=python bash scripts/run_all.sh`.)*

## 4. Regenerate Tables & Figures Only (from `results/*.json`)
```bash
python scripts/make_tables.py
python scripts/make_figures.py
```
