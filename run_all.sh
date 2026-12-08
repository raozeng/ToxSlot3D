#!/usr/bin/env bash
# End-to-end training and evaluation entrypoint for ToxSlot3D.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

LOG_DIR="${SCRIPT_DIR}/results/logs"
PID_FILE="${LOG_DIR}/runner.pid"
MASTER_LOG="${LOG_DIR}/master_run.log"
mkdir -p "${LOG_DIR}" "${SCRIPT_DIR}/checkpoints" "${SCRIPT_DIR}/results/tables"

DEFAULT_SERVER_PY="/home/zeng/peptiphys3d_lowresource_20261102/envs/esm2_650m/bin/python"
DEFAULT_SERVER_LIB="/home/zeng/peptiphys3d_lowresource_20261102/envs/esm2_650m/lib"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    read -r -a PY_CMD <<< "${PYTHON_BIN}"
elif [[ -x "${DEFAULT_SERVER_PY}" ]]; then
    PY_CMD=("${DEFAULT_SERVER_PY}")
elif command -v python3 >/dev/null 2>&1; then
    PY_CMD=("python3")
else
    PY_CMD=("python")
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PIP_NO_INDEX=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ -d "${DEFAULT_SERVER_LIB}" ]]; then
    export LD_LIBRARY_PATH="${DEFAULT_SERVER_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

is_daemon_running() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

parse_suite_and_rerun() {
    SUITE_NAME="all"
    FORCE_FLAG=""
    EXTRA_ARGS=()
    while (( $# > 0 )); do
        case "$1" in
            all|core|ablations|baselines)
                SUITE_NAME="$1"
                ;;
            rerun|--force-rerun)
                FORCE_FLAG="--force-rerun"
                ;;
            *)
                EXTRA_ARGS+=("$1")
                ;;
        esac
        shift
    done
}

run_pipeline_foreground() {
    parse_suite_and_rerun "$@"
    echo "======================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S %z')] Starting PeptiPhys3D Unified 20-Model Pipeline"
    echo "Suite       : ${SUITE_NAME}"
    echo "Working dir : ${SCRIPT_DIR}"
    echo "Python cmd  : ${PY_CMD[*]}"
    echo "CUDA device : ${CUDA_VISIBLE_DEVICES}"
    echo "======================================================================"

    local stage5_args=()
    if [[ -n "${PEPTIPHYS3D_STAGE5_DIR:-}" ]]; then
        stage5_args=("--server-stage5-dir" "${PEPTIPHYS3D_STAGE5_DIR}")
    fi

    echo "[STEP 1/3] Hydrating & verifying full 3,850-peptide + Hemolysis-32 datasets (SHA-256 checked)..."
    if (( ${#stage5_args[@]} > 0 )); then
        "${PY_CMD[@]}" "${SCRIPT_DIR}/prepare_data.py" --mode full "${stage5_args[@]}"
    else
        "${PY_CMD[@]}" "${SCRIPT_DIR}/prepare_data.py" --mode full
    fi

    echo "[STEP 2/3] Training & evaluating suite='${SUITE_NAME}' (dual-level auto-resume enabled)..."
    local run_cmd=("${PY_CMD[@]}" "${SCRIPT_DIR}/run.py" --mode train --suite "${SUITE_NAME}")
    if [[ -n "${FORCE_FLAG}" ]]; then
        run_cmd+=("${FORCE_FLAG}")
    fi
    if (( ${#EXTRA_ARGS[@]} > 0 )); then
        run_cmd+=("${EXTRA_ARGS[@]}")
    fi
    "${run_cmd[@]}"

    echo "[STEP 3/3] Running live fold-paired significance, E1-E4 interventions, Hemolysis-32 & packaging..."
    local test_cmd=("${PY_CMD[@]}" "${SCRIPT_DIR}/test.py" --mode full --suite "${SUITE_NAME}" --verify --package)
    if (( ${#EXTRA_ARGS[@]} > 0 )); then
        test_cmd+=("${EXTRA_ARGS[@]}")
    fi
    "${test_cmd[@]}"

    echo "======================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S %z')] SUITE '${SUITE_NAME}' COMPLETED & BUNDLED SUCCESSFULLY!"
    echo "Primary archive : ${SCRIPT_DIR}/experiment_results_bundle.tar.gz"
    echo "Compat archive  : ${SCRIPT_DIR}/baselines_sota_results_bundle.tar.gz"
    echo "======================================================================"
}

launch_background_daemon() {
    if is_daemon_running; then
        local existing_pid
        existing_pid="$(cat "${PID_FILE}")"
        echo "[INFO] Experiment daemon is ALREADY running (PID=${existing_pid})."
        echo "       Check progress with: bash run_all.sh status"
        echo "       Follow live logs   : bash run_all.sh logs"
        exit 0
    fi

    echo "[LAUNCH] Starting SSH-safe background daemon..."
    nohup bash -c '
        trap "" HUP
        exec "$0" _daemon_worker "$@"
    ' "${BASH_SOURCE[0]}" "$@" >> "${MASTER_LOG}" 2>&1 < /dev/null &
    local bg_pid=$!
    disown "${bg_pid}" 2>/dev/null || true
    echo "${bg_pid}" > "${PID_FILE}"

    echo "[OK] Background daemon started with PID=${bg_pid}."
    echo "     Master log   : ${MASTER_LOG}"
    echo "     Check status : bash run_all.sh status"
    echo "     Follow logs  : bash run_all.sh logs"
    echo "     Stop safely  : bash run_all.sh stop"
}

SUBCMD="${1:-help}"
shift || true

case "${SUBCMD}" in
    _daemon_worker)
        run_pipeline_foreground "$@"
        ;;

    start)
        launch_background_daemon "$@"
        ;;

    rerun)
        launch_background_daemon rerun "$@"
        ;;

    full)
        run_pipeline_foreground "$@"
        ;;

    dry-run)
        echo "======================================================================"
        echo "[DRY-RUN] Executing isolated 20-model smoke test in ./data_dry_run"
        echo "          (./data/processed/ remains 100% untouched)"
        echo "======================================================================"
        "${PY_CMD[@]}" "${SCRIPT_DIR}/prepare_data.py" --mode dry-run --data-dir ./data_dry_run
        "${PY_CMD[@]}" "${SCRIPT_DIR}/run.py" --mode dry-run --suite all --data-dir ./data_dry_run --verify --package "$@"
        echo "[DRY-RUN] Smoke test PASSED 100% (all 20 models, E1-E4, Hemolysis-32, best.pth & bundles verified)."
        ;;

    status)
        if is_daemon_running; then
            echo "[DAEMON] RUNNING (PID=$(cat "${PID_FILE}"))"
        else
            echo "[DAEMON] NOT RUNNING"
        fi
        "${PY_CMD[@]}" "${SCRIPT_DIR}/run.py" --mode status "$@"
        ;;

    logs)
        if [[ ! -f "${MASTER_LOG}" ]]; then
            echo "[INFO] No master log found yet at ${MASTER_LOG}"
            exit 0
        fi
        tail -n 60 -f "${MASTER_LOG}"
        ;;

    verify)
        "${PY_CMD[@]}" "${SCRIPT_DIR}/test.py" --mode full --verify "$@"
        ;;

    package)
        "${PY_CMD[@]}" "${SCRIPT_DIR}/test.py" --mode full --verify --package "$@"
        ;;

    stop)
        if is_daemon_running; then
            TARGET_PID="$(cat "${PID_FILE}")"
            echo "[STOP] Sending SIGTERM to process group / PID ${TARGET_PID}..."
            pkill -TERM -P "${TARGET_PID}" 2>/dev/null || true
            kill -TERM "${TARGET_PID}" 2>/dev/null || true
            rm -f "${PID_FILE}"
            echo "[STOP] Stopped safely. Resume anytime via: bash run_all.sh start"
        else
            rm -f "${PID_FILE}"
            echo "[STOP] No active background daemon found."
        fi
        ;;

    *)
        cat <<'EOF'
Usage: bash run_all.sh <command> [all|core|ablations|baselines] [rerun] [extra run.py flags]

Commands:
  start      Launch unified 20-model (270-run) suite in SSH-safe background daemon (auto-resumes)
  full       Run unified 20-model (270-run) suite in foreground
  dry-run    Run isolated 2-epoch smoke test across all 20 models using ./data_dry_run
  rerun      Force full retraining from scratch in background (--force-rerun)
  status     Show live task completion progress across models
  logs       Tail live master execution log (results/logs/master_run.log)
  verify     Verify completed runs, live fold-paired significance, E1-E4, and zero NaN/Inf
  package    Verify and build experiment_results_bundle.tar.gz (+ checkpoints/best.pth)
  stop       Safely stop background daemon (preserves epoch & task resume checkpoints)
EOF
        exit 1
        ;;
esac
