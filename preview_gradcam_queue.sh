#!/usr/bin/env bash
set -u
set -o pipefail

PYTHON="${PYTHON:-python}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

RUN_DIR="${RUN_DIR:-$REPO_ROOT/queue_logs/preview_$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RUN_DIR"

DELAY="${DELAY:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
JOB_INDEX=0
FAILED=0

run_job() {
  JOB_INDEX=$((JOB_INDEX + 1))
  local log_file
  log_file="$RUN_DIR/job_$(printf '%03d' "$JOB_INDEX").log"
  echo "[preview-queue] [$JOB_INDEX] $*"
  "$PYTHON" "$@" 2>&1 | tee "$log_file"
  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    echo "[preview-queue] job $JOB_INDEX FAILED (exit $status)"
    FAILED=1
    if [ "$STOP_ON_ERROR" = "1" ]; then
      exit "$status"
    fi
  fi
  if [ "$DELAY" != "0" ]; then
    sleep "$DELAY"
  fi
}

run_job preview_gradcam.py \
  --logdir log/ai33_segdep_seq1_13_12_2026-15_42_route_ringroad-711_ugm_baru_seed24 \
  --model ai33 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/ai33_segdep_seq1_13_12_2026-15_42_route_ringroad-711_ugm_baru_seed16 \
  --model ai33 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/ai33_segdep_seq1_11_12_2026-20_51_route_ringroad-711_ugm_baru_seed7 \
  --model ai33 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/xr20_segdep_seq1_11_12_2026-20_50_route_ringroad-711_ugm_baru_seed24 \
  --model xr20 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/xr20_segdep_seq1_11_12_2026-20_48_route_ringroad-711_ugm_baru_seed16 \
  --model xr20 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/xr20_segdep_seq1_11_12_2026-20_48_route_ringroad-711_ugm_baru_seed7 \
  --model xr20 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/ai23_segdep_seq1_11_12_2026-20_44_route_ringroad-711_ugm_baru_seed16 \
  --model ai23 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/ai23_segdep_seq1_11_12_2026-20_44_route_ringroad-711_ugm_baru_seed24 \
  --model ai23 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

run_job preview_gradcam.py \
  --logdir log/ai23_segdep_seq1_11_12_2026-20_43_route_ringroad-711_ugm_baru_seed7 \
  --model ai23 --route ringroad-711 --route ugm_baru \
  --mode video --wp all --dim both

exit "$FAILED"
