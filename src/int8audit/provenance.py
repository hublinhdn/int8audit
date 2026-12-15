"""Fingerprints of the files measured, the software environment, and the resumable results table."""
from __future__ import annotations

import csv
import hashlib
import os
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

FIELDS = ["model", "rule", "n_calib", "seed", "metric", "value", "status", "message", "model_sha256",
          "run_signature", "onnxruntime", "measured_at"]


def fingerprint(path) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return {"path": str(path), "size": os.path.getsize(path), "sha256": h.hexdigest()}


def environment() -> dict:
    return {"machine": platform.machine(), "processor": platform.processor() or platform.machine(),
            "system": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__}


class ResultsTable:
    """Append-only CSV of measurements; `done_keys` lets a rerun skip what is already measured."""

    def __init__(self, path):
        self.path = Path(path)

    def append(self, **row):
        row.setdefault("measured_at", datetime.now().astimezone().isoformat(timespec="seconds"))
        row.setdefault("onnxruntime", ort.__version__)
        missing = set(FIELDS) - set(row)
        if missing:
            raise ValueError(f"missing result fields: {sorted(missing)}")
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row[k] for k in FIELDS})

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))

    def done_keys(self, model_sha256: str | None = None) -> set[tuple[str, str, int, int, str]]:
        """(model, rule, n_calib, seed, run_signature) of successful rows; failed rows are measured again.

        With `model_sha256`, only rows measured on that exact model file count.
        """
        return {(r["model"], r["rule"], int(r["n_calib"]), int(r["seed"]), r["run_signature"]) for r in self.rows()
                if r["status"] == "ok" and (model_sha256 is None or r["model_sha256"] == model_sha256)}
