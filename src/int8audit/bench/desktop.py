"""CPU latency measured round robin, so a busy neighbour on a shared machine slows every model equally."""
from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

from ..quantize import input_spec


@dataclass
class Latency:
    median_ms: float
    p95_ms: float
    round_medians: list[float]


def size_mb(path) -> float:
    return os.path.getsize(path) / 2 ** 20


def _session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def latency_round_robin(paths: list[str], input_shape: tuple[int, ...], threads: int = 1, warmup: int = 30,
                        iters: int = 200, rounds: int = 5) -> dict[str, Latency]:
    """Time single-input inference of every model in `paths`, cycling through them `rounds` times.

    Per round and model: `warmup` untimed runs, then `iters` timed runs. The reported median is the median of
    the per-round medians; the reported p95 is the median of the per-round 95th percentiles.
    """
    x = np.random.default_rng(0).standard_normal(input_shape).astype(np.float32)
    sessions = {p: (_session(p, threads), input_spec(p)[0]) for p in paths}
    medians = {p: [] for p in paths}
    p95s = {p: [] for p in paths}
    for _ in range(rounds):
        for p, (sess, name) in sessions.items():
            for _ in range(warmup):
                sess.run(None, {name: x})
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                sess.run(None, {name: x})
                times.append((time.perf_counter() - t0) * 1000.0)
            medians[p].append(statistics.median(times))
            p95s[p].append(float(np.percentile(times, 95)))
    return {p: Latency(statistics.median(medians[p]), statistics.median(p95s[p]), medians[p]) for p in paths}
