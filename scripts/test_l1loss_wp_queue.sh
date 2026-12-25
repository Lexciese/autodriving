#!/usr/bin/env bash
# Run test_l1loss_wp.py sequentially for multiple log runs.
#
# Edit LOGDIRS below (or LOG_ROOT) to change the queue. Jobs run one at a time
# because test_l1loss_wp.py uses a single GPU.
#
# Usage:
#   scripts/test_l1loss_wp_queue.sh [--dry-run] [--stop-on-error] [--skip-existing]
#
# Options:
#   --dry-run        Print the commands without running them.
#   --stop-on-error  Stop the queue after the first failed job.
#   --skip-existing  Skip a run when all route per-waypoint logs already exist.
#
# Environment:
#   LOG_ROOT  Directory containing the log run folders.
#             Default: /media/mf/SATA4TB/autodriving/log
#   PYTHON    Python interpreter. Default: python

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
LOG_ROOT="${LOG_ROOT:-/media/mf/SATA4TB/autodriving/log}"

# Routes are tested separately for every run.
ROUTES=(ringroad-711 ugm_baru)

# Queue order follows the supplied log list.
LOGDIRS=(
  ai23_segdep_seq1_11_12_2026-20_43_route_ringroad-711_ugm_baru_seed7
  ai23_segdep_seq1_11_12_2026-20_44_route_ringroad-711_ugm_baru_seed16
  ai23_segdep_seq1_11_12_2026-20_44_route_ringroad-711_ugm_baru_seed24
  ai33_segdep_seq1_11_12_2026-20_51_route_ringroad-711_ugm_baru_seed7
  ai33_segdep_seq1_13_12_2026-15_42_route_ringroad-711_ugm_baru_seed16
  ai33_segdep_seq1_13_12_2026-15_42_route_ringroad-711_ugm_baru_seed24
  xr20_segdep_seq1_11_12_2026-20_48_route_ringroad-711_ugm_baru_seed7
  xr20_segdep_seq1_11_12_2026-20_48_route_ringroad-711_ugm_baru_seed16
  xr20_segdep_seq1_11_12_2026-20_50_route_ringroad-711_ugm_baru_seed24
)

DRY_RUN=0
STOP_ON_ERROR=0
SKIP_EXISTING=0

usage() {
  sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while (($#)); do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --stop-on-error) STOP_ON_ERROR=1 ;;
    --skip-existing) SKIP_EXISTING=1 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ ! -f "$REPO_ROOT/test_l1loss_wp.py" ]]; then
  echo "test_l1loss_wp.py not found under $REPO_ROOT" >&2
  exit 1
fi

if [[ ! -d "$LOG_ROOT" ]]; then
  echo "LOG_ROOT is not a directory: $LOG_ROOT" >&2
  echo "Set LOG_ROOT to the directory containing the log run folders." >&2
  exit 1
fi

cd "$REPO_ROOT" || exit 1

succeeded=0
failed=0
skipped=0
planned=0
failed_jobs=()
index=0

for name in "${LOGDIRS[@]}"; do
  index=$((index + 1))
  logdir="$LOG_ROOT/$name"

  echo
  echo "=== [$index/${#LOGDIRS[@]}] $name ==="

  if [[ ! -d "$logdir" ]]; then
    echo "  missing log directory: $logdir" >&2
    failed=$((failed + 1))
    failed_jobs+=("$name (missing directory)")
    ((STOP_ON_ERROR)) && break
    continue
  fi

  missing=()
  for file in config.py best_model.pth; do
    [[ -f "$logdir/$file" ]] || missing+=("$file")
  done
  if ((${#missing[@]})); then
    echo "  incomplete log run, missing: ${missing[*]}" >&2
    failed=$((failed + 1))
    failed_jobs+=("$name (missing ${missing[*]})")
    ((STOP_ON_ERROR)) && break
    continue
  fi

  if ((SKIP_EXISTING)); then
    all_exist=1
    for route in "${ROUTES[@]}"; do
      [[ -f "$logdir/offline_test/test_log_per_wp_${route}.csv" ]] || all_exist=0
    done
    if ((all_exist)); then
      echo "  skip: all route per-waypoint logs already exist"
      skipped=$((skipped + 1))
      continue
    fi
  fi

  cmd=("$PYTHON" "$REPO_ROOT/test_l1loss_wp.py" --logdir "$logdir")
  for route in "${ROUTES[@]}"; do
    cmd+=(--route "$route")
  done

  if ((DRY_RUN)); then
    printf '  '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    planned=$((planned + 1))
    continue
  fi

  mkdir -p "$logdir/offline_test" || {
    echo "  cannot create $logdir/offline_test" >&2
    failed=$((failed + 1))
    failed_jobs+=("$name (cannot create offline_test)")
    ((STOP_ON_ERROR)) && break
    continue
  }

  job_log="$logdir/offline_test/test_l1loss_wp_queue.log"
  echo "  running: ${cmd[*]}"
  if "${cmd[@]}" 2>&1 | tee "$job_log"; then
    succeeded=$((succeeded + 1))
    echo "  done"
  else
    status=$?
    failed=$((failed + 1))
    failed_jobs+=("$name (exit $status)")
    echo "  FAILED (see $job_log)" >&2
    ((STOP_ON_ERROR)) && break
  fi
done

echo
if ((DRY_RUN)); then
  echo "Dry run: $planned job(s) planned, $skipped skipped, $failed validation error(s)."
else
  echo "Queue finished: $succeeded succeeded, $failed failed, $skipped skipped."
fi

if ((${#failed_jobs[@]})); then
  echo "Failed jobs:"
  for job in "${failed_jobs[@]}"; do
    echo "  - $job"
  done
  exit 1
fi
