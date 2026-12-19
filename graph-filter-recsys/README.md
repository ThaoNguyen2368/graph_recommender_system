# Degree-Group-Adaptive Graph Filtering for Training-free Collaborative Filtering

## 1. Environment Setup

Requires **Python 3.10+** (works with either `conda` or standard `venv` on any machine).

### Option A: Using Conda
```bash
conda create -n graph-filter-recsys python=3.10 -y
conda activate graph-filter-recsys
```

### Option B: Using Python `venv`
```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows (PowerShell/CMD)
```

### Install Dependencies
Navigate to the project directory and install the required packages:
```bash
cd graph-filter-recsys
python -m pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

> **Notes:**
> - `requirements.txt` pins `torch==2.6.0+cu124` (CUDA 12.4). If your machine uses a different CUDA version or CPU only, install the matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) first, then install the remaining packages.
> - **PySpark (`benchmarks/preprocess_bench.py`)** requires a local Java runtime (JDK 17 recommended).

## 2. Verify Tests
From inside `graph-filter-recsys/`:
```bash
export PYTHONPATH=.
python scripts/selftest.py
pytest -v tests/
```

## 3. Reproduce Everything End-to-End
From inside `graph-filter-recsys/`:
```bash
PYTHON=python bash scripts/run_all.sh
```
*(Passing `PYTHON=python` ensures the script uses your currently active environment.)*

## 4. Regenerate Tables & Figures Only (from `results/*.json`)
From inside `graph-filter-recsys/`:
```bash
python scripts/make_tables.py
python scripts/make_figures.py
```
