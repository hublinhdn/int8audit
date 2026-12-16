"""Audit configuration (YAML). Relative paths are resolved against the configuration file's folder."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .data import ArrayDataset, ImageFolder, Preprocess
from .quantize import RULES
from .repair import RANK_BY, ladder

_REQUIRED = {"models", "data", "split", "rules", "n_calib", "seeds", "metric", "out"}
_OPTIONAL = {"latency", "eval_limit", "repair"}
_REPAIR_KEYS = {"threshold", "steps", "rank_by", "locate_images", "seed", "fold_weights"}
REPAIR_DEFAULTS = {"steps": [1, 2, 4, 8, 16, 32, 64, 128, "all"], "rank_by": "qdq", "locate_images": 32, "seed": 0,
                   "fold_weights": True}


@dataclass
class Config:
    models: list[dict]
    data: dict
    split: dict
    rules: list[str]
    n_calib: list[int]
    seeds: list[int]
    metric: str
    out: Path
    latency: dict = field(default_factory=dict)
    eval_limit: int | None = None
    repair: dict | None = None
    base: Path = Path(".")

    def resolve(self, p) -> Path:
        p = Path(p)
        return p if p.is_absolute() else self.base / p

    def dataset(self):
        kind = self.data.get("kind")
        if kind == "npz":
            arr = np.load(self.resolve(self.data["path"]))
            return ArrayDataset(arr["x"], arr["y"])
        if kind == "imagefolder":
            pre = self.data.get("preprocess", {})
            return ImageFolder(self.resolve(self.data["root"]),
                               Preprocess(pre.get("resize", 256), pre.get("crop", 224),
                                          interpolation=pre.get("interpolation", "bilinear"),
                                          mode=pre.get("mode", "crop")))
        raise ValueError(f"data.kind must be 'npz' or 'imagefolder', got {kind!r}")


def _repair_block(raw) -> dict | None:
    """Validated repair settings with defaults filled in; None when the configuration has no repair block."""
    if raw is None:
        return None
    unknown = set(raw) - _REPAIR_KEYS
    if unknown:
        raise ValueError(f"unknown repair key(s): {sorted(unknown)}; allowed: {sorted(_REPAIR_KEYS)}")
    if "threshold" not in raw:
        raise ValueError("the repair block needs a 'threshold': the largest acceptable drop from FP32")
    block = {**REPAIR_DEFAULTS, **raw}
    block["threshold"] = float(block["threshold"])
    if block["rank_by"] not in RANK_BY:
        raise ValueError(f"repair rank_by must be one of {list(RANK_BY)}, got {block['rank_by']!r}")
    ladder(10 ** 9, block["steps"])  # raises on a bad step
    block["locate_images"] = int(block["locate_images"])
    block["seed"] = int(block["seed"])
    if not isinstance(block["fold_weights"], bool):
        raise ValueError(f"repair fold_weights must be true or false, got {block['fold_weights']!r}")
    return block


def load_config(path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    unknown = set(raw) - _REQUIRED - _OPTIONAL
    if unknown:
        raise ValueError(f"unknown configuration key(s): {sorted(unknown)}")
    missing = _REQUIRED - set(raw)
    if missing:
        raise ValueError(f"missing configuration key(s): {sorted(missing)}")
    bad = [r for r in raw["rules"] if r not in RULES]
    if bad:
        raise ValueError(f"unknown rule(s) {bad}; available: {sorted(RULES)}")
    for m in raw["models"]:
        if set(m) != {"name", "path"}:
            raise ValueError(f"each model needs exactly 'name' and 'path', got {sorted(m)}")
    cfg = Config(models=raw["models"], data=raw["data"], split=raw["split"], rules=list(raw["rules"]),
                 n_calib=[int(n) for n in raw["n_calib"]], seeds=[int(s) for s in raw["seeds"]],
                 metric=raw["metric"], out=Path(raw["out"]), latency=raw.get("latency", {}),
                 eval_limit=raw.get("eval_limit"), repair=_repair_block(raw.get("repair")), base=path.parent)
    cfg.out = cfg.resolve(cfg.out)
    return cfg
