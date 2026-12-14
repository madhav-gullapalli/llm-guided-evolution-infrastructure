#!/bin/bash
# Score one model on ten seeds at the full 300-evaluation budget.
#   sbatch final_eval.sbatch model seed_model            # unevolved baseline
#   sbatch final_eval.sbatch model_xXx... coevolution    # an evolved model
#SBATCH --job-name=nb301_final
#SBATCH -t 1:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --mem 64G
#SBATCH -c 12
#SBATCH -N 1
#SBATCH --array=1-10
#SBATCH --exclude=atl1-1-03-014-16-0,atl1-1-03-015-9-0
#SBATCH --output=run_job_outputs/evaluation/final-%A_%a.out
set -euo pipefail
MODEL=${1:?model module, e.g. model or model_xXx...}
TAG=${2:?name for this group of results}
cd "$SLURM_SUBMIT_DIR"
module load cuda || true
export SURROGATE_RUN_DIR="$PWD/final_eval/$TAG"
export SURROGATE_RESULTS_DIR="$PWD/final_eval/$TAG/fitness/$SLURM_ARRAY_TASK_ID"
"${LLMGE_PYTHON:-$PWD/.venv/bin/python}" sota/Surrogate/eval.py \
    --model "$MODEL" --seed "$SLURM_ARRAY_TASK_ID" --epochs 300
