"""Seeded calibration draws and the data reader that ONNX Runtime's static quantizer consumes."""
from __future__ import annotations

import math

import numpy as np
from onnxruntime.quantization import CalibrationDataReader


def draw(pool_size: int, n: int, seed: int) -> np.ndarray:
    """Pick `n` distinct indices from range(pool_size) with a seeded permutation; returned sorted."""
    if n > pool_size:
        raise ValueError(f"cannot draw {n} calibration samples from a pool of {pool_size}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    return np.sort(np.random.default_rng(seed).permutation(pool_size)[:n])


def split_pool(n_items: int, pool_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split range(n_items) into a calibration pool of `pool_size` and a disjoint evaluation set."""
    if pool_size >= n_items:
        raise ValueError(f"pool_size ({pool_size}) must be smaller than the dataset ({n_items})")
    perm = np.random.default_rng(seed).permutation(n_items)
    return np.sort(perm[:pool_size]), np.sort(perm[pool_size:])


def batch_for(shape, default: int = 16) -> int:
    """Calibration batch size for a model input shape: 1 when the batch dimension is fixed to 1."""
    return 1 if shape and shape[0] == 1 else default


class SampleReader(CalibrationDataReader):
    """Feed dataset[indices] to the calibrator in batches of `batch` under the model's input name."""

    def __init__(self, dataset, indices, input_name: str, batch: int = 16):
        self.dataset = dataset
        self.indices = np.asarray(indices)
        self.input_name = input_name
        # ONNX Runtime's histogram calibrators (percentile, entropy) stack every batch into one array, so all
        # batches must have the same size: use the largest size up to `batch` that divides the sample count.
        self.batch = math.gcd(len(self.indices), batch) or batch
        self._pos = 0

    def get_next(self):
        if self._pos >= len(self.indices):
            return None
        chunk = self.indices[self._pos:self._pos + self.batch]
        self._pos += self.batch
        return {self.input_name: np.stack([self.dataset[int(i)][0] for i in chunk]).astype(np.float32)}

    def rewind(self):
        self._pos = 0
