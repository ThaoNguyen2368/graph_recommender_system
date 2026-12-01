"""E6: Preprocessing benchmark (pandas vs Polars vs PySpark) on MovieLens-20M slices (1M/5M/10M/20M)."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[1]
RAW_RATINGS = ROOT / "data" / "raw" / "ml-20m" / "ml-20m" / "ratings.csv"
RES_DIR = ROOT / "results"


def _run_worker(engine: str, csv_path: Path, n_rows: int, k_core: int = 10):
    t0 = time.perf_counter()
    if engine == "pandas":
        import pandas as pd
        df = pd.read_csv(csv_path, usecols=["userId", "movieId", "rating"], nrows=n_rows if n_rows > 0 else None)
        df = df.dropna()
        df = df[df["rating"] >= 4.0][["userId", "movieId"]].drop_duplicates()
        while True:
            prev = len(df)
            uc = df["userId"].value_counts()
            df = df[df["userId"].isin(uc[uc >= k_core].index)]
            ic = df["movieId"].value_counts()
            df = df[df["movieId"].isin(ic[ic >= k_core].index)]
            if len(df) == prev:
                break
        df["user"] = pd.factorize(df["userId"], sort=True)[0]
        df["item"] = pd.factorize(df["movieId"], sort=True)[0]
        out_rows = len(df)

    elif engine == "polars":
        import polars as pl
        lf = pl.scan_csv(csv_path).select(["userId", "movieId", "rating"])
        if n_rows > 0:
            lf = lf.head(n_rows)
        df = (
            lf.drop_nulls()
            .filter(pl.col("rating") >= 4.0)
            .select(["userId", "movieId"])
            .unique()
            .collect()
        )
        while True:
            prev = df.height
            uc = df.group_by("userId").len().filter(pl.col("len") >= k_core).select("userId")
            df = df.join(uc, on="userId", how="inner")
            ic = df.group_by("movieId").len().filter(pl.col("len") >= k_core).select("movieId")
            df = df.join(ic, on="movieId", how="inner")
            if df.height == prev:
                break
        u_map = df.select("userId").unique().sort("userId").with_row_index("u_idx")
        i_map = df.select("movieId").unique().sort("movieId").with_row_index("i_idx")
        df = df.join(u_map, on="userId").join(i_map, on="movieId")
        out_rows = df.height

    elif engine == "spark":
        from pyspark.sql import SparkSession, functions as F
        spark = (
            SparkSession.builder
            .master("local[*]")
            .appName("ml20m_bench")
            .config("spark.driver.memory", "8g")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        df = spark.read.csv(str(csv_path), header=True, inferSchema=True).select("userId", "movieId", "rating")
        if n_rows > 0:
            df = df.limit(n_rows)
        df = df.dropna().filter(F.col("rating") >= 4.0).select("userId", "movieId").dropDuplicates().cache()
        prev = df.count()
        while True:
            uc = df.groupBy("userId").count().filter(F.col("count") >= k_core).select("userId")
            df = df.join(uc, on="userId", how="inner")
            ic = df.groupBy("movieId").count().filter(F.col("count") >= k_core).select("movieId")
            df = df.join(ic, on="movieId", how="inner").cache()
            cur = df.count()
            if cur == prev:
                break
            prev = cur
        out_rows = prev
        spark.stop()
    else:
        raise ValueError(f"Unknown engine: {engine}")

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process().memory_info().rss / (1024 ** 3)
    print(json.dumps({"wall_sec": elapsed, "rss_gb": rss_gb, "rows": int(out_rows)}))


def _measure_subprocess(engine: str, n_rows: int):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--engine", engine,
        "--n_rows", str(n_rows),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_rss_gb = 0.0
    try:
        p = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                rss = p.memory_info().rss
                for ch in p.children(recursive=True):
                    rss += ch.memory_info().rss
                peak_rss_gb = max(peak_rss_gb, rss / (1024 ** 3))
            except psutil.NoSuchProcess:
                break
            time.sleep(0.1)
    except Exception:
        pass
    out, err = proc.communicate()
    if proc.returncode != 0:
        return {"status": "failed", "error": err[-500:]}
    last_line = [ln for ln in out.strip().splitlines() if ln.strip().startswith("{")][-1]
    res = json.loads(last_line)
    res["peak_rss_gb"] = max(peak_rss_gb, res.get("rss_gb", 0.0))
    res["status"] = "ok"
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", default=["pandas", "polars", "spark"])
    parser.add_argument("--slices", nargs="+", type=int, default=[1_000_000, 5_000_000, 10_000_000, 20_000_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--engine", default="polars")
    parser.add_argument("--n_rows", type=int, default=1_000_000)
    args = parser.parse_args()

    if args.worker:
        _run_worker(args.engine, RAW_RATINGS, args.n_rows)
        return

    results = {}
    for n_rows in args.slices:
        label = f"{n_rows // 1_000_000}M"
        results[label] = {}
        for eng in args.engines:
            runs = []
            for r in range(args.repeats):
                res = _measure_subprocess(eng, n_rows)
                runs.append(res)
                print(f"[E6][{label}][{eng}][run {r+1}/{args.repeats}] {res}")
                if res["status"] != "ok":
                    break
            ok_runs = [x for x in runs if x["status"] == "ok"]
            if ok_runs:
                results[label][eng] = {
                    "status": "ok",
                    "median_sec": float(np.median([x["wall_sec"] for x in ok_runs])),
                    "peak_rss_gb": float(np.max([x["peak_rss_gb"] for x in ok_runs])),
                    "rows": ok_runs[0]["rows"],
                    "runs": ok_runs,
                }
            else:
                results[label][eng] = runs[-1]

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RES_DIR / "e6_preprocess_bench.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[E6] saved {out_path}")


if __name__ == "__main__":
    main()

