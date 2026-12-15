"""Task metrics and their registry. A metric maps (model outputs, labels) to a float, higher is better."""
from __future__ import annotations

from typing import Callable

import numpy as np

_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {}


def register_metric(name: str):
    """Decorator registering `fn(outputs, labels) -> float` under `name`."""

    def deco(fn):
        _METRICS[name] = fn
        return fn

    return deco


def get_metric(name: str):
    if name not in _METRICS:
        raise KeyError(f"unknown metric {name!r}; registered metrics: {sorted(_METRICS)}")
    return _METRICS[name]


@register_metric("top1")
def top1(outputs: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of samples whose highest-scoring class equals the label."""
    return float(np.mean(np.asarray(outputs).argmax(1) == np.asarray(labels)))


@register_metric("retrieval_map")
def retrieval_map(outputs: np.ndarray, labels: np.ndarray) -> float:
    """Mean average precision of leave-one-out retrieval with cosine similarity.

    Every sample queries all the others; a result is relevant when it shares the query's label. Queries
    with no relevant result are skipped.
    """
    emb = np.asarray(outputs, np.float64).reshape(len(outputs), -1)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    labels = np.asarray(labels)
    sims = emb @ emb.T
    aps = []
    for q in range(len(emb)):
        others = np.delete(np.arange(len(emb)), q)
        order = others[np.argsort(-sims[q, others], kind="stable")]
        rel = labels[order] == labels[q]
        if not rel.any():
            continue
        hits = np.cumsum(rel)
        aps.append(float(np.mean(hits[rel] / (np.flatnonzero(rel) + 1))))
    return float(np.mean(aps)) if aps else float("nan")
