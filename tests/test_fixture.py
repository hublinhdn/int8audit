import numpy as np
import onnxruntime as ort


def test_tiny_model_runs(tiny_model):
    sess = ort.InferenceSession(str(tiny_model), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(5).standard_normal((4, 3, 16, 16)).astype(np.float32)
    (out,) = sess.run(None, {"input": x})
    assert out.shape == (4, 10)
    assert np.isfinite(out).all()
