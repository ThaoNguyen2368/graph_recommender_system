"""E1: Aggregate dataset statistics (T1) and plot log-log degree distributions (F1)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"


def _degree_ccdf(deg: np.ndarray):
    deg = np.asarray(deg, dtype=np.int64)
    deg = deg[deg > 0]
    vals, counts = np.unique(deg, return_counts=True)
    # P(D >= d)
    ccdf = np.cumsum(counts[::-1])[::-1] / len(deg)
    return vals, ccdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["gowalla", "yelp2018"])
    args = parser.parse_args()

    all_stats = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    for ds in args.datasets:
        ds_dir = PROC_DIR / ds
        stats_path = ds_dir / "stats.json"
        if not stats_path.exists():
            print(f"[skip] {stats_path} not found")
            continue
        with open(stats_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        all_stats[ds] = st

        R_full = sp.load_npz(ds_dir / "R_full.npz")
        du = np.asarray(R_full.sum(1)).ravel()
        di = np.asarray(R_full.sum(0)).ravel()

        xu, yu = _degree_ccdf(du)
        xi, yi = _degree_ccdf(di)
        axes[0].loglog(xu, yu, label=f"{ds} (U={st['n_users']:,})", linewidth=1.8)
        axes[1].loglog(xi, yi, label=f"{ds} (I={st['n_items']:,})", linewidth=1.8)

    axes[0].set_title("User Degree CCDF (Train)")
    axes[0].set_xlabel("User degree d_u (log scale)")
    axes[0].set_ylabel("P(D_u >= d_u)")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].set_title("Item Degree CCDF (Train)")
    axes[1].set_xlabel("Item degree d_i (log scale)")
    axes[1].set_ylabel("P(D_i >= d_i)")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    fig_dir = RES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "f1_degree_dist.png", bbox_inches="tight")
    fig.savefig(fig_dir / "f1_degree_dist.pdf", bbox_inches="tight")
    plt.close(fig)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / "e1_dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)

    # Generate T1 markdown table
    tab_dir = RES_DIR / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "| Dataset | #Users | #Items | #Train | #Test | Density | Mean/Med User Deg | Mean/Med Item Deg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, st in all_stats.items():
        lines.append(
            f"| {ds} | {st['n_users']:,} | {st['n_items']:,} | {st['n_train']:,} | "
            f"{st['n_test']:,} | {st['density']:.5f} | "
            f"{st['user_deg_mean']:.1f} / {st['user_deg_median']:.1f} | "
            f"{st['item_deg_mean']:.1f} / {st['item_deg_median']:.1f} |"
        )
    (tab_dir / "T1_datasets.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[E1] Saved stats JSON, T1_datasets.md, and f1_degree_dist.(png|pdf)")


if __name__ == "__main__":
    main()

