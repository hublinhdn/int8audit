"""Every model int8audit runs goes through ONNX Runtime's CPU execution provider.

This is why GPU math modes such as TF32 cannot enter the published results: no GPU computes a value that
int8audit stores.
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "int8audit"


def test_every_inference_session_names_only_the_cpu_provider():
    sessions = []
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            name = getattr(node.func, "attr", getattr(node.func, "id", "")) if isinstance(node, ast.Call) else ""
            if name == "InferenceSession":
                providers = [k.value for k in node.keywords if k.arg == "providers"]
                ok = (len(providers) == 1 and isinstance(providers[0], ast.List)
                      and [getattr(e, "value", None) for e in providers[0].elts] == ["CPUExecutionProvider"])
                sessions.append((path.name, node.lineno, ok))
    assert sessions, "no InferenceSession found; the test no longer looks at the right code"
    assert [s for s in sessions if not s[2]] == []
