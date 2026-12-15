"""Export ImageNet-pretrained torchvision classifiers to ONNX (FP32, opset 17, dynamic batch, 224 x 224).

Needs the optional dependencies: pip install -e .[examples]

    python scripts/export_torchvision.py --out models
"""
import argparse
from pathlib import Path

import torch
import torchvision

MODELS = {
    "resnet18": (torchvision.models.resnet18, "ResNet18_Weights", "IMAGENET1K_V1"),
    "mobilenet_v3_large": (torchvision.models.mobilenet_v3_large, "MobileNet_V3_Large_Weights",
                           "IMAGENET1K_V2"),
    "efficientnet_b0": (torchvision.models.efficientnet_b0, "EfficientNet_B0_Weights", "IMAGENET1K_V1"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="models")
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.models.split(","):
        ctor, weights_enum, weights_name = MODELS[name]
        weights = getattr(torchvision.models, weights_enum)[weights_name]
        model = ctor(weights=weights).eval()
        path = out / f"{name}.onnx"
        torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(path), opset_version=17,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, dynamo=False)
        print(f"wrote {path} ({weights_enum}.{weights_name})")


if __name__ == "__main__":
    main()
