# Known issues

1. Latency is measured on the CPU of the machine running the audit only; phones and accelerators are not
   covered yet.
2. INT8 kernels differ between processor architectures (x86 with VNNI, ARM), so INT8 accuracy can differ
   between machines by more than rounding. Expected results of the published examples will be recorded on an
   x86 reference machine, with the measured difference on an ARM machine.
3. Models must have exactly one float32 input. Models with several inputs are rejected with an error.
4. The image preprocessing is implemented with Pillow and numpy, not torchvision. On 8,000 ImageNetV2 images
   a torchvision ResNet-18 scored 0.5719 with it and 0.5733 with torchvision's own transforms.
