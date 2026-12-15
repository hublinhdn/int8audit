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
    with no relevant result are skipped. Tied similarities are ordered by a fixed random key, so ties cost
    the same whatever the order of the dataset (a collapsed model with identical embeddings scores near
    chance instead of being rewarded for class-sorted indices).
    """
    emb = np.asarray(outputs, np.float64).reshape(len(outputs), -1)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    labels = np.asarray(labels)
    sims = np.round(emb @ emb.T, 12)  # treat floating-point noise as a tie
    tie_key = np.random.default_rng(0).random(len(emb))
    aps = []
    for q in range(len(emb)):
        others = np.delete(np.arange(len(emb)), q)
        order = others[np.lexsort((tie_key[others], -sims[q, others]))]
        rel = labels[order] == labels[q]
        if not rel.any():
            continue
        hits = np.cumsum(rel)
        aps.append(float(np.mean(hits[rel] / (np.flatnonzero(rel) + 1))))
    return float(np.mean(aps)) if aps else float("nan")


# ImageNet-1k indices of the ten Imagenette classes, in the sorted order of their WordNet folder names
# (n01440764 ... n03888605), which is the label order ImageFolder assigns.
IMAGENETTE_CLASSES = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]


@register_metric("top1_imagenette")
def top1_imagenette(outputs: np.ndarray, labels: np.ndarray) -> float:
    """Top 1 of an ImageNet-1k classifier on Imagenette, choosing only among the ten Imagenette classes."""
    sub = np.asarray(outputs)[:, IMAGENETTE_CLASSES]
    return float(np.mean(sub.argmax(1) == np.asarray(labels)))
