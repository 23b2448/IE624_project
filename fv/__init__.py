"""IE624: evidence-grounded financial QA with independent verification (FinQA)."""
import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.path.join(ROOT, "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in ("data_dir", "cache_dir", "out_dir"):
        if not os.path.isabs(cfg[k]):
            cfg[k] = os.path.join(ROOT, cfg[k])
        os.makedirs(cfg[k], exist_ok=True)
    return cfg
