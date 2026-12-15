"""Make the CUB-200-2011 test-class folder used by the retrieval example.

    python scripts/prepare_cub200.py --cub data/CUB_200_2011 --out data/cub200_test

The standard metric-learning split trains on classes 1-100 and evaluates retrieval on classes 101-200
(Wah et al., 2011). This links the 100 test-class folders of CUB_200_2011/images into one folder that
int8audit reads as an image folder. Nothing is copied. Download CUB-200-2011 from
https://data.caltech.edu/records/65de6-vp158 (non-commercial research use).
"""
import argparse
from pathlib import Path


def link_test_classes(cub: Path, out: Path) -> int:
    images = Path(cub) / "images"
    if not images.is_dir():
        raise FileNotFoundError(f"no images/ folder under {cub}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for d in sorted(images.iterdir()):
        if d.is_dir() and int(d.name.split(".")[0]) > 100:
            link = out / d.name
            if not link.exists():
                link.symlink_to(d.resolve(), target_is_directory=True)
            count += 1
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cub", required=True, help="the CUB_200_2011 folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(f"linked {link_test_classes(Path(args.cub), Path(args.out))} test classes into {args.out}")


if __name__ == "__main__":
    main()
