"""Data preparation pipeline (Section 4.2): clean, k-core (ML-20M), split, save CSR + Parquet + stats.json."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.data.splits import assign_groups, make_val_split, to_binary_csr
from src.utils.common import load_yaml


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
DS_CFG_PATH = ROOT / "configs" / "datasets.yaml"
DEF_CFG_PATH = ROOT / "configs" / "default.yaml"


def _read_lightgcn_txt(path: Path):
    users, items = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            u = int(parts[0])
            for it in parts[1:]:
                users.append(u)
                items.append(int(it))
    return np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64)


def _compute_group_thresholds(deg: np.ndarray, G: int = 3):
    g = assign_groups(deg, G)
    thresholds = {}
    for idx in range(G):
        d_g = deg[g == idx]
        thresholds[str(idx)] = {
            "count": int(len(d_g)),
            "min_deg": int(d_g.min()) if len(d_g) > 0 else 0,
            "max_deg": int(d_g.max()) if len(d_g) > 0 else 0,
            "mean_deg": float(d_g.mean()) if len(d_g) > 0 else 0.0,
        }
    return thresholds


def _build_stats(name: str, R_full: sp.csr_matrix, R_sub: sp.csr_matrix, R_val: sp.csr_matrix, R_test: sp.csr_matrix, G: int = 3):
    n_users, n_items = R_full.shape
    du = np.asarray(R_full.sum(1)).ravel()
    di = np.asarray(R_full.sum(0)).ravel()
    n_train = int(R_full.nnz)
    n_test = int(R_test.nnz)
    n_total = n_train + n_test
    return {
        "dataset": name,
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_train": n_train,
        "n_sub": int(R_sub.nnz),
        "n_val": int(R_val.nnz),
        "n_test": n_test,
        "n_total": n_total,
        "density": float(n_total / (n_users * n_items)),
        "user_deg_mean": float(du.mean()),
        "user_deg_median": float(np.median(du)),
        "user_deg_min": int(du.min()),
        "user_deg_max": int(du.max()),
        "item_deg_mean": float(di.mean()),
        "item_deg_median": float(np.median(di)),
        "item_deg_min": int(di.min()),
        "item_deg_max": int(di.max()),
        "user_groups_G3": _compute_group_thresholds(du, G),
        "item_groups_G3": _compute_group_thresholds(di, G),
    }


def _prepare_lightgcn(name: str, cfg: dict, seed: int, G: int):
    raw_dir = RAW_DIR / name
    tr_u, tr_i = _read_lightgcn_txt(raw_dir / "train.txt")
    te_u, te_i = _read_lightgcn_txt(raw_dir / "test.txt")
    print(f"[{name}] step 1 (read): train={len(tr_u):,}, test={len(te_u):,}")

    n_users = int(max(tr_u.max(), te_u.max())) + 1
    n_items = int(max(tr_i.max(), te_i.max())) + 1
    R_full = to_binary_csr(tr_u, tr_i, (n_users, n_items))
    R_test = to_binary_csr(te_u, te_i, (n_users, n_items))
    print(f"[{name}] step 2 (dedup/csr): U={n_users:,}, I={n_items:,}, train_nnz={R_full.nnz:,}, test_nnz={R_test.nnz:,}")

    exp_u = cfg.get("expected_users")
    exp_i = cfg.get("expected_items")
    exp_int = cfg.get("expected_interactions")
    if exp_u and (n_users != exp_u or n_items != exp_i or (R_full.nnz + R_test.nnz) != exp_int):
        print(
            f"[{name}] NOTE: actual counts ({n_users}, {n_items}, {R_full.nnz + R_test.nnz}) "
            f"differ slightly from LightGCN paper ({exp_u}, {exp_i}, {exp_int}); using actual file counts."
        )

    R_sub, R_val = make_val_split(R_full, frac=0.1, seed=seed, min_deg=3)
    print(f"[{name}] step 7 (val split): R_sub={R_sub.nnz:,}, R_val={R_val.nnz:,}")

    out_dir = PROC_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "R_full.npz", R_full)
    sp.save_npz(out_dir / "R_sub.npz", R_sub)
    sp.save_npz(out_dir / "R_val.npz", R_val)
    sp.save_npz(out_dir / "R_test.npz", R_test)

    df_tr = pl.DataFrame({"user": tr_u, "item": tr_i, "split": ["train"] * len(tr_u)})
    df_te = pl.DataFrame({"user": te_u, "item": te_i, "split": ["test"] * len(te_u)})
    pl.concat([df_tr, df_te]).write_parquet(out_dir / "interactions.parquet")

    stats = _build_stats(name, R_full, R_sub, R_val, R_test, G=G)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[{name}] saved to {out_dir}")
    return stats


def _prepare_movielens(name: str, cfg: dict, seed: int, G: int):
    ratings_path = RAW_DIR / name / "ml-20m" / "ratings.csv"
    if not ratings_path.exists():
        raise FileNotFoundError(f"Missing {ratings_path}. Run download.py first.")

    # Step 1-3: lazy scan, drop nulls, filter rating >= 4.0, dedup
    lf = (
        pl.scan_csv(ratings_path)
        .select(["userId", "movieId", "rating"])
        .drop_nulls()
        .filter(pl.col("rating") >= cfg.get("rating_threshold", 4.0))
        .select(["userId", "movieId"])
        .unique()
    )
    df = lf.collect()
    print(f"[{name}] step 1-3 (clean + rating>=4 + dedup): {df.height:,} rows")

    # Step 4: iterative k-core
    k = int(cfg.get("k_core", 10))
    it = 0
    while True:
        it += 1
        prev_h = df.height
        u_counts = df.group_by("userId").len().filter(pl.col("len") >= k).select("userId")
        df = df.join(u_counts, on="userId", how="inner")
        i_counts = df.group_by("movieId").len().filter(pl.col("len") >= k).select("movieId")
        df = df.join(i_counts, on="movieId", how="inner")
        print(f"[{name}] step 4 (k-core={k}, iter={it}): {df.height:,} rows")
        if df.height == prev_h:
            break

    # Step 5: re-index IDs 0..N-1
    u_map = df.select("userId").unique().sort("userId").with_row_index("u_idx")
    i_map = df.select("movieId").unique().sort("movieId").with_row_index("i_idx")
    df = (
        df.join(u_map, on="userId", how="inner")
        .join(i_map, on="movieId", how="inner")
        .select([pl.col("u_idx").cast(pl.Int64).alias("user"), pl.col("i_idx").cast(pl.Int64).alias("item")])
        .sort(["user", "item"])
    )
    n_users = u_map.height
    n_items = i_map.height
    print(f"[{name}] step 5 (reindex): U={n_users:,}, I={n_items:,}, nnz={df.height:,}")

    # Step 6: per-user random 80/20 split (fixed seed)
    rng = np.random.default_rng(seed)
    users_np = df["user"].to_numpy()
    items_np = df["item"].to_numpy()
    # Group boundaries in sorted users_np
    _, starts, counts = np.unique(users_np, return_index=True, return_counts=True)
    is_test = np.zeros(len(users_np), dtype=bool)
    test_frac = float(cfg.get("test_frac", 0.2))
    for s, c in zip(starts, counts):
        n_te = max(1, int(round(test_frac * c)))
        pick = rng.choice(c, size=n_te, replace=False)
        is_test[s + pick] = True

    tr_u, tr_i = users_np[~is_test], items_np[~is_test]
    te_u, te_i = users_np[is_test], items_np[is_test]
    R_full = to_binary_csr(tr_u, tr_i, (n_users, n_items))
    R_test = to_binary_csr(te_u, te_i, (n_users, n_items))
    print(f"[{name}] step 6 (80/20 split): train={R_full.nnz:,}, test={R_test.nnz:,}")

    # Step 7: val split
    R_sub, R_val = make_val_split(R_full, frac=0.1, seed=seed, min_deg=3)
    print(f"[{name}] step 7 (val split): R_sub={R_sub.nnz:,}, R_val={R_val.nnz:,}")

    out_dir = PROC_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "R_full.npz", R_full)
    sp.save_npz(out_dir / "R_sub.npz", R_sub)
    sp.save_npz(out_dir / "R_val.npz", R_val)
    sp.save_npz(out_dir / "R_test.npz", R_test)

    split_col = np.where(is_test, "test", "train")
    df.with_columns(pl.Series("split", split_col)).write_parquet(out_dir / "interactions.parquet")

    stats = _build_stats(name, R_full, R_sub, R_val, R_test, G=G)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[{name}] saved to {out_dir}")
    return stats


def prepare_dataset(name: str, seed: int = 2026, G: int = 3):
    all_cfg = load_yaml(DS_CFG_PATH)["datasets"]
    if name not in all_cfg:
        raise ValueError(f"Unknown dataset: {name}")
    cfg = all_cfg[name]
    if cfg["type"] == "lightgcn_txt":
        return _prepare_lightgcn(name, cfg, seed, G)
    elif cfg["type"] == "movielens_20m":
        return _prepare_movielens(name, cfg, seed, G)
    else:
        raise ValueError(f"Unknown type: {cfg['type']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["gowalla", "yelp2018"])
    args = parser.parse_args()
    def_cfg = load_yaml(DEF_CFG_PATH)
    seed = int(def_cfg.get("seed", 2026))
    G = int(def_cfg.get("groups", {}).get("user", 3))
    for name in args.dataset:
        prepare_dataset(name, seed=seed, G=G)


if __name__ == "__main__":
    main()

