#!/usr/bin/env bash
# Export the six EmbedKD demo-D1 (CUB-200-2011) checkpoints used by configs/e2_retrieval_cub.yaml to ONNX
# with EmbedKD's own deploy command (EmbedKD 0.1.3, https://github.com/hublinhdn/embedkd).
#
#   EMBEDKD=/path/to/embedkd OUT=models/embedkd_d1 bash scripts/export_embedkd.sh
#
# EMBEDKD is an EmbedKD checkout with the D1 run folders under runs/; the `embedkd` command must be on PATH.
set -euo pipefail
: "${EMBEDKD:?set EMBEDKD to the EmbedKD checkout}"
OUT="$(cd "$(dirname "${OUT:-models/embedkd_d1}")" && pwd)/$(basename "${OUT:-models/embedkd_d1}")"
mkdir -p "$OUT"
cd "$EMBEDKD"

export_one() {  # name config checkpoint [--set KEY=VALUE]
  local name=$1 config=$2 ckpt=$3; shift 3
  local tmp; tmp=$(mktemp -d)
  embedkd deploy --config "$config" --checkpoint "$ckpt" --out-dir "$tmp" "$@"
  mv "$tmp/model.onnx" "$OUT/$name.onnx"
  rm -rf "$tmp"
  echo "$name  $(sha256sum "$ckpt" | cut -c1-16)  -> $OUT/$name.onnx"
}

export_one teacher_resnet50 configs/d1_cub200_teacher.yaml runs/d1_cub200_teacher/best.pth
export_one student_no_kd    configs/d1_cub200_cosine.yaml  runs/20260718_015853_d1_student_baseline/best.pth --set distill.alpha=0
# the distillation configs name the teacher weights; deploy exports only the student but still loads them
T=teacher.weights=runs/d1_cub200_teacher/best.pth
export_one student_cosine   configs/d1_cub200_cosine.yaml  runs/20260717_164702_d1_cosine_s42/best.pth --set "$T"
export_one student_mse      configs/d1_cub200_mse.yaml     runs/20260717_165705_d1_mse_s42/best.pth --set "$T"
export_one student_kl       configs/d1_cub200_kl.yaml      runs/20260717_170709_d1_kl_s42/best.pth --set "$T"
export_one student_rkd      configs/d1_cub200_rkd.yaml     runs/20260717_172344_d1_rkd_s42/best.pth --set "$T"
