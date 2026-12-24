"""Small shared helpers: config, seeds, folders, device."""
import copy
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path="configs/config.yaml", overrides=None):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base, upd):
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    if torch_available():
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def get_device(pref="auto"):
    import torch
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)
