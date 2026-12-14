#!/bin/bash
#SBATCH --job-name=LLMGE01_Server
#SBATCH -t 7:30:00
#SBATCH --nodes=1
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h200:2
#SBATCH --mem 160G
#SBATCH -c 16
#SBATCH --exclude=atl1-1-03-014-16-0,atl1-1-03-015-9-0
#SBATCH --output=run_job_outputs/server/slurm-%j.out
echo "launching LLM Server"

# Optional chained submission count to work around walltime limits
COUNT=${1:-1}
if ! [[ "$COUNT" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a positive integer restart count; got: $COUNT" >&2
    exit 2
fi

hostname

module load cuda
module load uv
cd "$SLURM_SUBMIT_DIR"
export LLMGE_PYTHON="${LLMGE_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
export LLMGE_RUN_ID="${LLMGE_RUN_ID:-${SLURM_JOB_ID}}"
if ! [[ "$LLMGE_RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "LLMGE_RUN_ID may contain only letters, numbers, '.', '_' and '-': $LLMGE_RUN_ID" >&2
    exit 2
fi
export LLMGE_CHECKPOINT_DIR="${LLMGE_CHECKPOINT_DIR:-titanic_islands_run_${LLMGE_RUN_ID}}"
export LLMGE_OUTPUT_DIR="${LLMGE_OUTPUT_DIR:-titanic_test_${LLMGE_RUN_ID}}"

if [[ "${LLMGE_TINY_TEST:-0}" == "1" ]]; then
    export LLMGE_NUM_ISLANDS=1
    export LLMGE_PROMPT_GROUPS=naslib/general
    export LLMGE_MAX_ERAS=1
    export LLMGE_NUM_GENERATIONS=1
    export LLMGE_START_POPULATION_SIZE=5
    export LLMGE_POPULATION_SIZE=5
    export LLMGE_CHECKPOINT_DIR="titanic_smoke_${SLURM_JOB_ID}"
    export LLMGE_OUTPUT_DIR="titanic_smoke_${SLURM_JOB_ID}"
fi

export LLMGE_PORT="${LLMGE_PORT:-12677}"
export LLMGE_HOSTNAME_FILE="${SLURM_SUBMIT_DIR}/hostname_${LLMGE_RUN_ID}.log"
# 7.5h limit; start no generation in the last hour.
export LLMGE_SERVER_DEADLINE=$(( $(date +%s) + 13 * 1800 ))

retry_or_die() {
    echo "$1" >&2
    local fails=$(( ${LLMGE_FAILS:-0} + 1 ))
    if (( fails < 3 )); then
        # Do not land on the machine that just failed.
        export LLMGE_BAD_NODES="${LLMGE_BAD_NODES:-atl1-1-03-014-16-0,atl1-1-03-015-9-0},$(hostname -s)"
        LLMGE_FAILS=$fails sbatch --export=ALL --exclude="$LLMGE_BAD_NODES" server.sh "$COUNT"
    fi
    exit 1
}

echo "Run ID: $LLMGE_RUN_ID"
echo "Checkpoint directory: $LLMGE_CHECKPOINT_DIR"
echo "Generated prompt/output directory: $LLMGE_OUTPUT_DIR"

if [[ ! -x "$LLMGE_PYTHON" ]]; then
    echo "Python interpreter is missing or not executable: $LLMGE_PYTHON" >&2
    exit 1
fi

echo "Checking CUDA access with $LLMGE_PYTHON"
"$LLMGE_PYTHON" - <<'PY'
import os
import torch

print(f"torch={torch.__version__} CUDA build={torch.version.cuda}")
print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access an allocated CUDA GPU.")
torch.cuda.init()
print(f"CUDA device count={torch.cuda.device_count()}")
for index in range(torch.cuda.device_count()):
    print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
torch.empty(1, device="cuda")
PY
[[ $? -eq 0 ]] || retry_or_die "CUDA check failed."

export UV_CACHE_DIR="${TMPDIR:-${SLURM_TMPDIR:-/tmp}}/uv-cache-${SLURM_JOB_ID:-$$}"
mkdir -p "$UV_CACHE_DIR"
echo "Using UV cache: $UV_CACHE_DIR"

export SERVER_HOSTNAME=$(hostname)

HOSTNAME_FILE="$LLMGE_HOSTNAME_FILE"

echo "Writing server hostname '$SERVER_HOSTNAME' to file: $HOSTNAME_FILE"
echo "$SERVER_HOSTNAME" > "$HOSTNAME_FILE"
echo "Starting LLM server on host: $SERVER_HOSTNAME (count=$COUNT)"

"$LLMGE_PYTHON" -m uvicorn server:app --host 0.0.0.0 --port "$LLMGE_PORT" --workers 1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

STARTUP_TIMEOUT=${LLM_SERVER_STARTUP_TIMEOUT:-1800}
READY=0
for ((elapsed=0; elapsed<STARTUP_TIMEOUT; elapsed+=10)); do
    if curl --silent --show-error --fail --max-time 5 \
        "http://${SERVER_HOSTNAME}:${LLMGE_PORT}/" >/dev/null; then
        READY=1
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        wait "$SERVER_PID"
        SERVER_STATUS=$?
        retry_or_die "LLM server exited before becoming ready (status $SERVER_STATUS)."
    fi
    sleep 10
done

if (( READY == 0 )); then
    retry_or_die "LLM server did not become ready within ${STARTUP_TIMEOUT}s."
fi

echo "LLM server is ready; submitting island controller (count=$COUNT)"
if ! sbatch --export=ALL island_controller.sbatch "$COUNT" "$SLURM_JOB_ID"; then
    echo "Failed to submit island controller." >&2
    exit 1
fi

wait "$SERVER_PID"
