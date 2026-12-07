#!/usr/bin/env bash
# Ablation study, 5-fold location-grouped CV each. Results land in results/<tag>/summary.json.
# Run from the repo root:  bash scripts/run_ablations.sh
# WORKERS=4 keeps memory use moderate (each DataLoader worker loads its own torch + image cache).
PY=${PY:-../env/python.exe}
WORKERS=${WORKERS:-4}
run() {
  tag=$1; shift
  if [ -f "results/$tag/summary.json" ]; then echo "=== $tag (done, skipping)"; return; fi
  echo "=== $tag"
  "$PY" -u train.py --tag "$tag" --workers "$WORKERS" "$@" 2>&1 | grep --line-buffered -E "CV mean|robustness|fold [0-9]:|Error|error|saved"
}

run A_resnet18_regress_noaug   --backbone resnet18      --head regress --aug none
run B_convnext_regress_strong  --backbone convnext_tiny --head regress --aug strong
run C_convnext_anchor_noaug    --backbone convnext_tiny --head anchors --aug none   --robust
run E2_convnext_anchor_strong  --backbone convnext_tiny --head anchors --aug strong --robust
run H_convnext_anchor_strong_RANDOMSPLIT --backbone convnext_tiny --head anchors --aug strong --split random
# optional extra comparisons
if [ "${EXTRA:-0}" = "1" ]; then
  run D_convnext_anchor_basic    --backbone convnext_tiny --head anchors --aug basic
  run F_effnetv2s_anchor_strong  --backbone efficientnet_v2_s --head anchors --aug strong
  run G_resnet50_anchor_strong   --backbone resnet50      --head anchors --aug strong
fi
