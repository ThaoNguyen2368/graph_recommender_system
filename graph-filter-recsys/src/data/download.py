"""Download datasets (Gowalla, Yelp2018, Amazon-Book, MovieLens-20M)."""
import argparse
import zipfile
from pathlib import Path
import requests

from src.utils.common import load_yaml


RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "datasets.yaml"


def _download_file(url: str, dst: Path, timeout: int = 60) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst} already exists ({dst.stat().st_size} bytes)")
        return True
    print(f"[download] {url} -> {dst}")
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            tmp.rename(dst)
        return True
    except Exception as e:
        print(f"[ERROR] Failed to download {url}: {e}")
        return False


def download_dataset(name: str, cfg: dict) -> bool:
    ds_dir = RAW_DIR / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    if cfg["type"] == "lightgcn_txt":
        ok1 = _download_file(f"{cfg['url_base']}/train.txt", ds_dir / "train.txt")
        ok2 = _download_file(f"{cfg['url_base']}/test.txt", ds_dir / "test.txt")
        return ok1 and ok2
    elif cfg["type"] == "movielens_20m":
        zip_path = ds_dir / "ml-20m.zip"
        ratings_path = ds_dir / "ml-20m" / "ratings.csv"
        if ratings_path.exists():
            print(f"[skip] {ratings_path} already exists")
            return True
        ok = _download_file(cfg["url"], zip_path, timeout=120)
        if not ok:
            print(
                "[ACTION REQUIRED] Could not download MovieLens-20M. "
                "Please download ml-20m.zip manually from GroupLens and place it at "
                f"{zip_path}"
            )
            return False
        print(f"[extract] {zip_path} -> {ds_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ds_dir)
        return ratings_path.exists()
    else:
        raise ValueError(f"Unknown dataset type: {cfg['type']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["gowalla", "yelp2018"])
    args = parser.parse_args()
    all_cfg = load_yaml(CONFIG_PATH)["datasets"]
    for name in args.dataset:
        if name not in all_cfg:
            raise ValueError(f"Unknown dataset: {name}")
        ok = download_dataset(name, all_cfg[name])
        print(f"[{'OK' if ok else 'FAIL'}] {name}")


if __name__ == "__main__":
    main()

