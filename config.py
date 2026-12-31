from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {
    'num_classes': 5,
    'num_channels': 19,
    'num_samples': 384,
    'target_len': 48,
    'emb_size': 40,
    'depth': 1,
    'n_heads': 4,
    'fixed_pool_size': 24,
    'dropout': 0.5,
    'batch_size': 64,
    'epochs': 250,
    'learning_rate': 0.0002,
    'weight_decay': 0.0005,
}


def load_config(path: str | Path | None = None) -> dict:
    cfg = dict(DEFAULTS)
    if path is None:
        return cfg
    path = Path(path)
    with path.open('r', encoding='utf-8') as f:
        override = json.load(f)
    unknown = sorted(set(override) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'Unexpected config keys in {path}: {unknown}')
    cfg.update(override)
    return cfg
