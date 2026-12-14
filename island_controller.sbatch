#!/bin/bash
#SBATCH --job-name=IslandsController
#SBATCH -N1 -n1 -c 2
#SBATCH --mem=16G
#SBATCH --time=7:30:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=run_job_outputs/islands/Report_islands-%j.out
# Island controller arguments:
# $1 (COUNT): Number of remaining restart iterations
# $2 (PREV_SERVER_JOB_ID): Job ID of the currently-running server (to cancel)
COUNT=$1
PREV_SERVER_JOB_ID=${2:-}

cd $SLURM_SUBMIT_DIR
echo "launching AIsurBL"
echo "Started on `/bin/hostname`"
echo "$COUNT iterations remaining"

module load cuda
export LLMGE_PYTHON="${LLMGE_PYTHON:-${SLURM_SUBMIT_DIR}/.venv/bin/python}"
export LLMGE_RUN_ID="${LLMGE_RUN_ID:-${SLURM_JOB_ID}}"
export LLMGE_CHECKPOINT_DIR="${LLMGE_CHECKPOINT_DIR:-titanic_islands_run_${LLMGE_RUN_ID}}"
export LLMGE_OUTPUT_DIR="${LLMGE_OUTPUT_DIR:-titanic_test_${LLMGE_RUN_ID}}"

# LLM_Storage
export HF_HOME=/storage/ice-shared/vip-vvk/llm_storage/

# Use the checkout that submitted this controller, not a stale shared checkout.
REPO_ROOT="${SLURM_SUBMIT_DIR}"
if [[ -f "${REPO_ROOT}/islands_wrapper.py" ]]; then
    cd "${REPO_ROOT}"
else
    echo "Cannot find islands_wrapper.py in ${REPO_ROOT}" >&2
    exit 1
fi

CHECKPOINT_DIR="$LLMGE_CHECKPOINT_DIR"
mkdir -p "$CHECKPOINT_DIR"
NUM_ISLANDS="${LLMGE_NUM_ISLANDS:-3}"
PROMPT_GROUPS="${LLMGE_PROMPT_GROUPS:-naslib/efficiency,naslib/general,naslib/ranking}"
MAX_ERAS="${LLMGE_MAX_ERAS:-$COUNT}"
FAILS="${LLMGE_FAILS:-0}"

last_gen() {
    ls "$CHECKPOINT_DIR/global_data" 2>/dev/null |
        sed -n 's/^global_gen_\([0-9]*\)\.pkl$/\1/p' | sort -n | tail -1 | grep . || echo 0
}

BEFORE=$(last_gen)
TIMED_OUT=0
"$LLMGE_PYTHON" islands_wrapper.py "$CHECKPOINT_DIR" \
    --num_islands "$NUM_ISLANDS" \
    --llms llama3 \
    --prompt_groups "$PROMPT_GROUPS" \
    --max-eras "$MAX_ERAS" &
WRAPPER=$!
trap 'TIMED_OUT=1; kill -TERM "$WRAPPER" 2>/dev/null' USR1
wait "$WRAPPER"; STATUS=$?
if (( TIMED_OUT )); then wait "$WRAPPER"; fi
DONE=$(( $(last_gen) - BEFORE ))
echo "Wrapper exit status $STATUS; generations finished: $DONE"

if [[ -n "$PREV_SERVER_JOB_ID" ]]; then
    echo "Stopping server job: $PREV_SERVER_JOB_ID"
    scancel "$PREV_SERVER_JOB_ID" || true
fi

if (( DONE > 0 )); then FAILS=0; else FAILS=$((FAILS + 1)); fi
NEXT_COUNT=$((COUNT - DONE))
if [[ -e "$CHECKPOINT_DIR/STOP" ]]; then
    echo "STOP file found; not continuing."
elif (( NEXT_COUNT <= 0 )); then
    echo "Run complete."
elif (( FAILS >= 3 )); then
    echo "Three attempts in a row made no progress; giving up." >&2
    exit 1
else
    echo "Launching next server; generations remaining: $NEXT_COUNT"
    LLMGE_FAILS=$FAILS sbatch --export=ALL server.sh "$NEXT_COUNT"
fi
