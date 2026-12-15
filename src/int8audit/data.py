"""Datasets and image preprocessing, implemented with Pillow and numpy only (no torch)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

_INTERP = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class Preprocess:
    """Resize the shorter side to `resize`, center-crop to `crop`, scale to [0, 1], normalize.

    With mode="squash" the whole image is resized to crop x crop instead, ignoring the aspect ratio; many
    retrieval models are trained and evaluated this way.

    Returns a float32 array of shape (3, crop, crop), the layout ONNX image models expect.
    """

    def __init__(self, resize: int, crop: int, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 interpolation: str = "bilinear", mode: str = "crop"):
        if mode not in ("crop", "squash"):
            raise ValueError(f"mode must be 'crop' or 'squash', got {mode!r}")
        if interpolation not in _INTERP:
            raise ValueError(f"interpolation must be one of {sorted(_INTERP)}, got {interpolation!r}")
        if crop > resize:
            raise ValueError(f"crop ({crop}) must not exceed resize ({resize})")
        self.resize, self.crop, self.interpolation, self.mode = resize, crop, interpolation, mode
        self.mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, np.float32).reshape(3, 1, 1)

    def __call__(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGB")
        if self.mode == "squash":
            img = img.resize((self.crop, self.crop), _INTERP[self.interpolation])
            x = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
            return ((x - self.mean) / self.std).astype(np.float32)
        w, h = img.size
        scale = self.resize / min(w, h)
        nw, nh = max(self.crop, round(w * scale)), max(self.crop, round(h * scale))
        img = img.resize((nw, nh), _INTERP[self.interpolation])
        left, top = (nw - self.crop) // 2, (nh - self.crop) // 2
        img = img.crop((left, top, left + self.crop, top + self.crop))
        x = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
        return ((x - self.mean) / self.std).astype(np.float32)


class ArrayDataset:
    """In-memory samples `x` (N, ...) with integer labels `y` (N,)."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        if len(x) != len(y):
            raise ValueError(f"x has {len(x)} samples but y has {len(y)} labels")
        self.x = np.asarray(x, np.float32)
        self.labels = np.asarray(y, np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        return self.x[i], int(self.labels[i])


class ImageFolder:
    """Images stored as root/<class>/<file>.

    Class folders whose names are all digits are labelled with that number (so `root/281/x.jpg` has
    label 281, matching ImageNet class indices); otherwise classes are labelled by sorted name order.
    """

    def __init__(self, root: str | os.PathLike, preprocess: Preprocess):
        root = Path(root)
        classes = [d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if not classes:
            raise ValueError(f"no class folders under {root}")
        numeric = all(c.isdigit() for c in classes)
        classes.sort(key=int if numeric else str)
        label_of = {c: (int(c) if numeric else i) for i, c in enumerate(classes)}
        self.paths, labels = [], []
        for c in classes:
            for f in sorted((root / c).iterdir()):
                if f.suffix.lower() in IMAGE_EXTENSIONS and not f.name.startswith("."):
                    self.paths.append(f)
                    labels.append(label_of[c])
        self.labels = np.asarray(labels, np.int64)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        with Image.open(self.paths[i]) as img:
            return self.preprocess(img), int(self.labels[i])
