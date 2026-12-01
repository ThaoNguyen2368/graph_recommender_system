"""Generate all markdown and LaTeX tables (T1-T7) strictly from results/*.json."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
TAB_DIR = RES_DIR / "tables"


def _load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_t2_main(datasets=("gowalla", "yelp2018", "amazon-book")):
    methods = ["mostpop", "itemknn", "bpr_mf", "lightgcn", "gfcf", "turbocf", "globalpoly", "ug", "ig", "ug_ig"]
    lines = [
        "| Dataset | Method | Recall@20 | NDCG@20 | ARP@20 | TailCov@20 | ItemCov@20 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ds in datasets:
        for m in methods:
            d = _load_json(RES_DIR / f"{ds}_{m}.json")
            if d is None:
                continue
            r20 = f"{d['Recall@20']:.4f}"
            if "Recall@20_std" in d:
                r20 += f" ± {d['Recall@20_std']:.4f}"
            n20 = f"{d['NDCG@20']:.4f}"
            if "NDCG@20_std" in d:
                n20 += f" ± {d['NDCG@20_std']:.4f}"
            lines.append(
                f"| {ds} | {m} | {r20} | {n20} | {d.get('ARP@20', 0):.1f} | "
                f"{d.get('TailCoverage@20', 0):.4f} | {d.get('ItemCoverage@20', 0):.4f} |"
            )
    (TAB_DIR / "T2_main_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_t3_groups(datasets=("gowalla", "yelp2018", "amazon-book")):
    methods = ["lightgcn", "gfcf", "globalpoly", "ug", "ig", "ug_ig"]
    lines = [
        "| Dataset | Method | UG0 Rec | UG1 Rec | UG2 Rec | IG0 (Tail) Rec | IG1 Rec | IG2 (Head) Rec |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in datasets:
        for m in methods:
            d = _load_json(RES_DIR / f"{ds}_{m}.json")
            if d is None or "user_groups" not in d:
                continue
            ug = d["user_groups"]
            ig = d["item_groups"]
            lines.append(
                f"| {ds} | {m} | {ug['0']['Recall@20']:.4f} | {ug['1']['Recall@20']:.4f} | {ug['2']['Recall@20']:.4f} | "
                f"{ig['0']['Recall@20']:.4f} | {ig['1']['Recall@20']:.4f} | {ig['2']['Recall@20']:.4f} |"
            )
    (TAB_DIR / "T3_group_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_t4_ablation(datasets=("gowalla", "yelp2018", "amazon-book")):
    variants = [
        ("GlobalPoly", "globalpoly"),
        ("A1: UG only", "ug"),
        ("A2: IG only", "ig"),
        ("A3: UG+IG", "ug_ig"),
        ("A4: UG+IG (no_rescale)", "ug_ig_no_rescale"),
        ("A6: Random groups", "ug_ig_random_groups"),
    ]
    lines = [
        "| Dataset | Variant | Recall@20 | NDCG@20 | TailCov@20 |",
        "|---|---|---:|---:|---:|",
    ]
    for ds in datasets:
        for label, key in variants:
            d = _load_json(RES_DIR / f"{ds}_{key}.json")
            if d is None:
                continue
            lines.append(
                f"| {ds} | {label} | {d['Recall@20']:.4f} | {d['NDCG@20']:.4f} | {d.get('TailCoverage@20', 0):.4f} |"
            )
    (TAB_DIR / "T4_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_t5_sensitivity():
    d = _load_json(RES_DIR / "e5_group_sensitivity.json")
    if d is None:
        return
    lines = [
        "| Dataset | G | GlobalPoly NDCG@20 | UG+IG NDCG@20 | UG+IG Recall@20 |",
        "|---|---:|---:|---:|---:|",
    ]
    for ds, g_map in d.items():
        for g, vals in sorted(g_map.items(), key=lambda x: int(x[0])):
            lines.append(
                f"| {ds} | {g} | {vals['globalpoly_ndcg']:.4f} | {vals['ug_ig_ndcg']:.4f} | {vals['ug_ig_recall']:.4f} |"
            )
    (TAB_DIR / "T5_group_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_t6_preprocess():
    d = _load_json(RES_DIR / "e6_preprocess_bench.json")
    if d is None:
        return
    lines = [
        "| Slice | Engine | Median Time (s) | Peak RSS (GB) | Rows Out | Status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for sl, engs in d.items():
        for eng, info in engs.items():
            if info.get("status") == "ok":
                lines.append(
                    f"| {sl} | {eng} | {info['median_sec']:.2f} | {info['peak_rss_gb']:.2f} | {info['rows']:,} | ok |"
                )
            else:
                lines.append(f"| {sl} | {eng} | — | — | — | {info.get('status', 'failed')} |")
    (TAB_DIR / "T6_preprocess_bench.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_t7_scalability():
    d = _load_json(RES_DIR / "e7_scalability.json")
    if d is None:
        return
    lines = [
        "| Dataset | Fraction | #Users | #Edges | Method | Fit (s) | Infer/1k (s) | Peak GPU (MB) | RSS (GB) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for ds, info in d.items():
        for frac, fdata in info.get("fractions", {}).items():
            for r in fdata.get("runs", []):
                lines.append(
                    f"| {ds} | {frac} | {fdata['n_users']:,} | {fdata['nnz']:,} | {r['method']} | "
                    f"{r['fit_sec']:.2f} | {r['infer_per_1k_users_sec']:.4f} | {r['peak_gpu_mb']:.1f} | {r['rss_gb']:.2f} |"
                )
    (TAB_DIR / "T7_scalability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    make_t2_main()
    make_t3_groups()
    make_t4_ablation()
    make_t5_sensitivity()
    make_t6_preprocess()
    make_t7_scalability()
    print(f"[tables] generated in {TAB_DIR}")


if __name__ == "__main__":
    main()

