"""The public repository must not carry internal notes, machine paths or internal project names."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ["/Users/", "/root/", "qakd", "KDS", "Pill_Distillation", "ePillID", "—"]
VIETNAMESE = re.compile("[ăâđêôơưẠ-ỹ]", re.IGNORECASE)


SKIP_DIRS = {".git", ".venv", "data", "models", "runs", "logs", "__pycache__", ".pytest_cache", ".ruff_cache",
             ".superpowers"}


def _file_names():
    """Tracked files in a git checkout; otherwise (an archive) every file outside generated folders."""
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return out.splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [p.relative_to(ROOT).as_posix() for p in sorted(ROOT.rglob("*"))
                if p.is_file() and not any(part in SKIP_DIRS or part.endswith(".egg-info")
                                           for part in p.relative_to(ROOT).parts)]


def _tracked_text_files():
    for name in _file_names():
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


def test_file_listing_works_outside_a_git_checkout(monkeypatch):
    # an archive from Zenodo or GitHub has no .git folder; the scan must still cover the files
    def no_git(*args, **kwargs):
        raise subprocess.CalledProcessError(128, args[0])
    monkeypatch.setattr(subprocess, "run", no_git)
    names = {n for n, _ in _tracked_text_files()}
    assert "README.md" in names and "src/int8audit/cli.py" in names
    assert not any(n.startswith((".venv/", "data/", "runs/")) for n in names)
