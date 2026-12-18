# Known issues

1. Latency is measured on the CPU of the machine running the audit only; phones and accelerators are not
   covered yet.
2. INT8 kernels differ between processor architectures (x86 with VNNI, ARM), so INT8 accuracy can differ
   between machines by more than rounding. Expected results of the published examples are recorded on an x86
   reference machine (Intel i7-13700F); on an Apple M1 Pro INT8 accuracy differed by up to 0.00475 per
   calibration draw and per-tensor SQNR by up to 1.0 dB (REPRODUCE.md, Determinism).
3. Models must have exactly one float32 input. Models with several inputs are rejected with an error.
4. The image preprocessing is implemented with Pillow and numpy, not torchvision. On 8,000 ImageNetV2 images
   a torchvision ResNet-18 scored 0.5719 with it and 0.5733 with torchvision's own transforms.
5. A repair step whose accuracy drop lies within that machine-to-machine difference of the threshold can pass on
   one machine and fail on another: MobileNetV3-L keeping 64 tensors in FP32 dropped 0.0106 on the x86
   reference and 0.0099 on the Apple M1 Pro, against a 0.01 threshold. Read a step close to the threshold as
   borderline, not as a pass or a fail.
