import numpy as np
import pytest

from int8audit.data import ArrayDataset
from int8audit.evaluate import Evaluator, get_metric, register_metric, retrieval_map, top1


def test_top1_half():
    logits = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], np.float32)
    assert top1(logits, np.array([0, 1, 1, 0])) == 0.5


def test_retrieval_map_perfect():
    emb = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.1, 0.99]], np.float32)
    assert retrieval_map(emb, np.array([0, 0, 1, 1])) == pytest.approx(1.0)


def test_retrieval_map_hand_computed():
    emb = np.array([[1, 0], [0, 1], [0.99, 0.1], [0.1, 0.99]], np.float32)
    # queries 0 and 1 rank their only relevant item third (AP 1/3); queries 2 and 3 rank it second (AP 1/2)
    assert retrieval_map(emb, np.array([0, 0, 1, 1])) == pytest.approx(5 / 12)


def test_unknown_metric_lists_known_names():
    with pytest.raises(KeyError) as e:
        get_metric("nope")
    assert "top1" in str(e.value)


def test_register_metric():
    @register_metric("always_one")
    def _m(outputs, labels):
        return 1.0

    assert get_metric("always_one")(None, None) == 1.0


def test_evaluator_dynamic_batch(tiny_model, tiny_data):
    x, y = tiny_data
    ev = Evaluator(ArrayDataset(x, y), np.arange(len(y)), "top1", batch=64)
    assert ev(tiny_model) == 1.0


def test_evaluator_fixed_batch(tiny_model_fixed_batch, tiny_data):
    x, y = tiny_data
    ev = Evaluator(ArrayDataset(x, y), np.arange(50), "top1", batch=64)
    assert ev(tiny_model_fixed_batch) == 1.0


def test_top1_imagenette_restricts_to_ten_classes():
    from int8audit.evaluate.metrics import IMAGENETTE_CLASSES

    logits = np.zeros((2, 1000), np.float32)
    logits[0, IMAGENETTE_CLASSES[3]] = 5.0
    logits[0, 999] = 9.0  # outside Imagenette: must be ignored
    logits[1, IMAGENETTE_CLASSES[0]] = 1.0
    assert get_metric("top1_imagenette")(logits, np.array([3, 0])) == 1.0


def test_retrieval_map_constant_embeddings_score_near_chance_in_any_order():
    labels_sorted = np.repeat(np.arange(10), 20)  # class-sorted, as ImageFolder returns them
    emb = np.ones((200, 8), np.float32)  # a collapsed model: every embedding identical
    shuffled = np.random.default_rng(0).permutation(labels_sorted)
    a = retrieval_map(emb, labels_sorted)
    b = retrieval_map(emb, shuffled)
    assert a < 0.15 and b < 0.15  # chance is about 19/199; index order must not lift the score
    assert abs(a - b) < 0.02
