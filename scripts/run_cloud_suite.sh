#!/usr/bin/env bash
set -euo pipefail

: "${TRISENSE_DATA:?请设置 TRISENSE_DATA 为官方训练集目录}"

TRISENSE_PYTHON_BIN="${TRISENSE_PYTHON_BIN:-python}"
TRISENSE_RUN_ROOT="${TRISENSE_RUN_ROOT:-runs/cloud}"
TRISENSE_SUITE="${TRISENSE_SUITE:-baseline}"

case "$TRISENSE_SUITE" in
  baseline)
    configs=(configs/baseline_all.json)
    ;;
  ablation)
    configs=(
      configs/ablation_rgb.json
      configs/ablation_rgb_ir.json
      configs/ablation_rgb_depth.json
      configs/baseline_all.json
    )
    ;;
  *)
    echo "TRISENSE_SUITE 仅支持 baseline 或 ablation" >&2
    exit 2
    ;;
esac

"$TRISENSE_PYTHON_BIN" -m trisense.environment
"$TRISENSE_PYTHON_BIN" -m trisense.analyze \
  --data "$TRISENSE_DATA" \
  --output "$TRISENSE_RUN_ROOT/data-report"
"$TRISENSE_PYTHON_BIN" -m trisense.prepare \
  --data "$TRISENSE_DATA" \
  --output "$TRISENSE_RUN_ROOT/splits" \
  --val-ratio "${TRISENSE_VAL_RATIO:-0.2}" \
  --seed "${TRISENSE_SEED:-42}"

for config in "${configs[@]}"; do
  name="$(basename "$config" .json)"
  "$TRISENSE_PYTHON_BIN" -m trisense.train \
    --config "$config" \
    --data "$TRISENSE_DATA" \
    --splits "$TRISENSE_RUN_ROOT/splits" \
    --output "$TRISENSE_RUN_ROOT/experiments/$name" \
    --seed "${TRISENSE_SEED:-42}"
done

"$TRISENSE_PYTHON_BIN" -m trisense.experiments \
  --runs "$TRISENSE_RUN_ROOT/experiments" \
  --output "$TRISENSE_RUN_ROOT/summary"

echo "训练和汇总完成：$TRISENSE_RUN_ROOT"
