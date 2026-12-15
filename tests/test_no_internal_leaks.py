"""The public repository must not carry internal notes, machine paths or internal project names."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ["/Users/", "/root/", "qakd", "KDS", "Pill_Distillation", "ePillID", "—"]
VIETNAMESE = re.compile("[ăâđêôơưẠ-ỹ]", re.IGNORECASE)


def _tracked_text_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for name in out.splitlines():
        path = ROOT / name
        if path.name == Path(__file__).name or not path.is_file():
            continue
        try:
            yield name, path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def test_no_internal_strings():
    hits = [(n, s) for n, text in _tracked_text_files() for s in FORBIDDEN if s in text]
    assert not hits, hits


def test_no_vietnamese_text():
    hits = [n for n, text in _tracked_text_files() if VIETNAMESE.search(text)]
    assert not hits, hits
