"""Audit configuration (YAML). Relative paths are resolved against the configuration file's folder."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .data import ArrayDataset, ImageFolder, Preprocess
from .quantize import RULES

_REQUIRED = {"models", "data", "split", "rules", "n_calib", "seeds", "metric", "out"}
_OPTIONAL = {"latency", "eval_limit"}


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
                 eval_limit=raw.get("eval_limit"), base=path.parent)
    cfg.out = cfg.resolve(cfg.out)
    return cfg
