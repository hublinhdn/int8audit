"""Download a public dataset used by the examples. The data is not redistributed by this repository.

    python scripts/fetch_data.py imagenette --root data
    python scripts/fetch_data.py imagenetv2 --root data

Each archive is checked before extraction: no absolute paths, no '..' components, no links,
and extraction uses Python's "data" filter.
"""
import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

SOURCES = {
    # Imagenette (fast.ai), 160 px version, ten ImageNet classes
    "imagenette": ("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz", "imagenette2-160"),
    # ImageNetV2 matched-frequency test set, 10,000 images in folders 0..999
    "imagenetv2": ("https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/"
                   "imagenetv2-matched-frequency.tar.gz", "imagenetv2-matched-frequency-format-val"),
}


def safe_extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"refusing to extract unsafe path {m.name!r}")
            if m.issym() or m.islnk():
                raise ValueError(f"refusing to extract link {m.name!r}")
        # the "data" filter also refuses device files and permission tricks; Python 3.12 and later
        tar.extractall(dest, filter="data")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(SOURCES))
    ap.add_argument("--root", default="data")
    args = ap.parse_args()
    url, folder = SOURCES[args.dataset]
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / folder).exists():
        print(f"{root / folder} already exists")
        return
    archive = root / url.rsplit("/", 1)[1]
    if not archive.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, archive)
    print(f"sha256 {hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}")
    safe_extract(archive, root)
    print(f"extracted to {root / folder}")


if __name__ == "__main__":
    main()
