"""Run an ONNX model over a dataset subset on the CPU and score it with a registered metric."""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

from ..quantize import input_spec
from .metrics import get_metric


class Evaluator:
    """Score any model on dataset[indices] with metric `metric`.

    Models whose batch dimension is fixed to 1 are run one sample at a time.
    """

    def __init__(self, dataset, indices, metric: str, batch: int = 64, threads: int | None = None):
        self.dataset = dataset
        self.indices = np.asarray(indices)
        self.metric_name = metric
        self.metric = get_metric(metric)
        self.batch = batch
        self.threads = threads

    def __call__(self, model_path) -> float:
        name, shape = input_spec(model_path)
        batch = 1 if shape and shape[0] == 1 else self.batch
        opts = ort.SessionOptions()
        if self.threads:
            opts.intra_op_num_threads = self.threads
        sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        outputs, labels = [], []
        for start in range(0, len(self.indices), batch):
            chunk = self.indices[start:start + batch]
            items = [self.dataset[int(i)] for i in chunk]
            x = np.stack([it[0] for it in items]).astype(np.float32)
            outputs.append(sess.run(None, {name: x})[0])
            labels.extend(it[1] for it in items)
        return float(self.metric(np.concatenate(outputs), np.asarray(labels)))
