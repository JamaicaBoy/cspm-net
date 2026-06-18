#!/usr/bin/env bash
set -euo pipefail

# End-to-end pipeline:
#   1. Optuna HPO
#   2. Train/evaluate with the best hyperparameters
#   3. Generate summary plots
#
# Usage:
#   bash run_all.sh
#   bash run_all.sh 透光度
#   N_TRIALS=30 NUM_RUNS=5 bash run_all.sh 透光度

export PYTHONUNBUFFERED=1

N_TRIALS="${N_TRIALS:-50}"
NUM_RUNS="${NUM_RUNS:-5}"
TIMEOUT="${TIMEOUT:-}"
DATA_DIR="${DATA_DIR:-csv_data}"
EXCEL="${EXCEL:-PC_merged_output.xlsx}"
SEG="${SEG:-segmentation_breakpoints.csv}"

LOG_ROOT="logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_ROOT"
MASTER_LOG="$LOG_ROOT/master.log"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$MASTER_LOG"
}

if [[ $# -ge 1 ]]; then
  TARGETS=("$1")
else
  TARGETS=("透光度" "雾度" "重量")
fi

log "Pipeline start"
log "targets  : ${TARGETS[*]}"
log "n_trials : $N_TRIALS"
log "num_runs : $NUM_RUNS"
log "log dir  : $LOG_ROOT"

for target in "${TARGETS[@]}"; do
  case "$target" in
    "透光度") tag="transmittance" ;;
    "雾度") tag="haze" ;;
    "重量") tag="weight" ;;
    *) tag="$target" ;;
  esac

  log "========== target=$target =========="

  HPO_LOG="$LOG_ROOT/${tag}_1_hpo.log"
  hpo_cmd=(python -u hpo.py
           --data-dir "$DATA_DIR"
           --excel-path "$EXCEL"
           --seg-path "$SEG"
           --target "$target"
           --n-trials "$N_TRIALS")
  [[ -n "$TIMEOUT" ]] && hpo_cmd+=(--timeout "$TIMEOUT")
  "${hpo_cmd[@]}" 2>&1 | tee "$HPO_LOG"

  HPO_DIR=$(ls -td "hpo/hpo_${target}_"* 2>/dev/null | head -n 1 || true)
  if [[ -z "$HPO_DIR" || ! -f "$HPO_DIR/best_params.json" ]]; then
    log "ERROR: could not find best_params.json for target=$target"
    continue
  fi

  FLAGS=$(python - "$HPO_DIR/best_params.json" <<'PYEOF'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    params = json.load(f)

for key in ("best_combined_loss", "target"):
    params.pop(key, None)

parts = []
for key, value in params.items():
    parts.append(f"--{key.replace('_', '-')}")
    parts.append(str(value))

print(" ".join(parts))
PYEOF
)

  MAIN_LOG="$LOG_ROOT/${tag}_2_train.log"
  python -u main.py \
    --data-dir "$DATA_DIR" \
    --excel-path "$EXCEL" \
    --seg-path "$SEG" \
    --target "$target" \
    $FLAGS \
    --num-runs "$NUM_RUNS" \
    2>&1 | tee "$MAIN_LOG"

  PLOT_LOG="$LOG_ROOT/${tag}_3_plot.log"
  python -u cal_error.py \
    --results-dir ./results \
    --target "$target" \
    --num-runs "$NUM_RUNS" \
    2>&1 | tee "$PLOT_LOG"
done

log "Pipeline finished"
