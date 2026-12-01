"""Generate figures F3-F7 from results/*.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"


def _load(name: str):
    p = RES_DIR / name
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def make_f3_groups(datasets=("gowalla", "yelp2018", "amazon-book")):
    methods = ["globalpoly", "ug", "ig", "ug_ig", "gfcf", "lightgcn"]
    fig, axes = plt.subplots(len(datasets), 2, figsize=(11, 4 * len(datasets)), dpi=150)
    if len(datasets) == 1:
        axes = axes[None, :]

    for row, ds in enumerate(datasets):
        loaded = {m: _load(f"{ds}_{m}.json") for m in methods}
        avail = [m for m, d in loaded.items() if d and "user_groups" in d]
        if not avail:
            continue
        x = np.arange(3)
        w = 0.8 / len(avail)
        for i, m in enumerate(avail):
            ug_vals = [loaded[m]["user_groups"][str(g)]["Recall@20"] for g in range(3)]
            ig_vals = [loaded[m]["item_groups"][str(g)]["Recall@20"] for g in range(3)]
            axes[row, 0].bar(x + (i - len(avail) / 2 + 0.5) * w, ug_vals, width=w, label=m)
            axes[row, 1].bar(x + (i - len(avail) / 2 + 0.5) * w, ig_vals, width=w, label=m)

        axes[row, 0].set_title(f"{ds} - User Degree Groups (Recall@20)")
        axes[row, 0].set_xticks(x)
        axes[row, 0].set_xticklabels(["UG0 (Low)", "UG1 (Mid)", "UG2 (High)"])
        axes[row, 0].set_ylabel("Recall@20")
        axes[row, 0].legend(fontsize=8)
        axes[row, 0].grid(axis="y", alpha=0.3)

        axes[row, 1].set_title(f"{ds} - Item Degree Groups (Recall@20)")
        axes[row, 1].set_xticks(x)
        axes[row, 1].set_xticklabels(["IG0 (Tail)", "IG1 (Mid)", "IG2 (Head)"])
        axes[row, 1].set_ylabel("Recall@20")
        axes[row, 1].legend(fontsize=8)
        axes[row, 1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "f3_group_bars.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "f3_group_bars.pdf", bbox_inches="tight")
    plt.close(fig)


def make_f4_params(datasets=("gowalla", "yelp2018", "amazon-book")):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4), dpi=150)
    if len(datasets) == 1:
        axes = [axes]
    for idx, ds in enumerate(datasets):
        d = _load(f"tuned_{ds}_default.json")
        if d is None:
            continue
        up = d["ug_ig"]["params"]["user"]
        ip = d["ug_ig"]["params"]["item"]
        gs = sorted(up.keys(), key=int)
        x = np.arange(len(gs))
        alphas = [up[g]["alpha"] for g in gs]
        c2s = [up[g]["c2"] for g in gs]
        c3s = [up[g]["c3"] for g in gs]
        gammas = [ip[g]["gamma"] for g in gs]

        ax = axes[idx]
        ax.plot(x, alphas, "o-", label="alpha_g")
        ax.plot(x, c2s, "s-", label="c2_g")
        ax.plot(x, c3s, "^-", label="c3_g")
        ax.plot(x, gammas, "d--", label="gamma_h (item)")
        ax.set_title(f"{ds} - Learned Parameters by Group")
        ax.set_xticks(x)
        ax.set_xticklabels(["Group 0 (Low/Tail)", "Group 1 (Mid)", "Group 2 (High/Head)"])
        ax.set_ylabel("Parameter value")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "f4_learned_params.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "f4_learned_params.pdf", bbox_inches="tight")
    plt.close(fig)


def make_f5_sensitivity():
    d = _load("e5_group_sensitivity.json")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
    for ds, g_map in d.items():
        gs = sorted(g_map.keys(), key=int)
        vals = [g_map[g]["ug_ig_ndcg"] for g in gs]
        ax.plot([int(g) for g in gs], vals, "o-", label=f"{ds} (UG+IG)")
    ax.set_title("Sensitivity to Number of Degree Groups G")
    ax.set_xlabel("Number of groups G")
    ax.set_ylabel("Test NDCG@20")
    ax.set_xticks([1, 2, 3, 5])
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f5_group_sensitivity.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "f5_group_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def make_f6_scalability():
    d = _load("e7_scalability.json")
    if d is None:
        return
    dss = list(d.keys())
    fig, axes = plt.subplots(1, len(dss), figsize=(5.5 * len(dss), 4), dpi=150)
    if len(dss) == 1:
        axes = [axes]
    for idx, ds in enumerate(dss):
        fracs = sorted(d[ds]["fractions"].keys(), key=float)
        by_m = {}
        for fr in fracs:
            for r in d[ds]["fractions"][fr]["runs"]:
                by_m.setdefault(r["method"], []).append((float(fr) * 100, r["fit_sec"]))
        ax = axes[idx]
        for m, pts in by_m.items():
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "o-", label=m)
        ax.set_title(f"{ds} - Fit Time vs Dataset Size")
        ax.set_xlabel("User fraction (%)")
        ax.set_ylabel("Fit time (s)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f6_scalability.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "f6_scalability.pdf", bbox_inches="tight")
    plt.close(fig)


def make_f7_pareto():
    d = _load("e8_pareto.json")
    if d is None:
        return
    dss = list(d.keys())
    fig, axes = plt.subplots(1, len(dss), figsize=(5.5 * len(dss), 4), dpi=150)
    if len(dss) == 1:
        axes = [axes]
    for idx, ds in enumerate(dss):
        rows = d[ds]
        ax = axes[idx]
        xs = [r["TailCoverage@20"] for r in rows]
        ys = [r["NDCG@20"] for r in rows]
        ax.plot(xs, ys, "o-")
        for r in rows:
            ax.annotate(f"γ={r['gamma']}", (r["TailCoverage@20"], r["NDCG@20"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_title(f"{ds} - Accuracy vs Tail Coverage Pareto")
        ax.set_xlabel("TailCoverage@20")
        ax.set_ylabel("NDCG@20")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f7_pareto.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "f7_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_f3_groups()
    make_f4_params()
    make_f5_sensitivity()
    make_f6_scalability()
    make_f7_pareto()
    print(f"[figures] generated in {FIG_DIR}")


if __name__ == "__main__":
    main()

