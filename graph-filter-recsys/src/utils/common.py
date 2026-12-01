"""Shared utilities for seeding, device selection, memory/time logging, and config."""
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_free_gpu_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            return free_bytes / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def get_device(pref: str = "auto", min_free_gb: float = 2.0):
    import torch
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        free_gb = get_free_gpu_gb()
        if pref == "cuda" or free_gb >= min_free_gb:
            return torch.device("cuda")
        print(
            f"[device] CUDA available but only {free_gb:.2f} GB free "
            f"(< {min_free_gb:.2f} GB); falling back to CPU."
        )
    return torch.device("cpu")


def compute_batch_size(n_users: int, n_items: int, mem_budget_gb: float = 0.5, min_batch: int = 64, max_batch: int = 2048) -> int:
    """Choose batch size B so max(U, I) * B * 4 bytes * 4 tensors <= mem_budget_gb."""
    budget_bytes = mem_budget_gb * (1024 ** 3)
    denom = max(n_users, n_items, 1) * 4 * 4
    b = int(budget_bytes // denom)
    b = max(min_batch, min(max_batch, b))
    return min(b, max(n_users, 1))


def get_rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def get_git_hash(cwd=None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "nogit"


def save_run_log(log_dir, name: str, payload: dict):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
    payload.setdefault("git_hash", get_git_hash())
    out_path = log_dir / f"{name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path

