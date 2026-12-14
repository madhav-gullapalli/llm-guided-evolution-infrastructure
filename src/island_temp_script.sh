#!/bin/bash
#SBATCH --job-name=IslandsController
#SBATCH -N1 --ntasks-per-node=16
#SBATCH --mem-per-gpu=16G
#SBATCH --time=4:00:00
#SBATCH --output=run_job_outputs/islands/Report_islands-%j.out
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=atl1-1-03-014-16-0
cd $SLURM_SUBMIT_DIR
echo "launching AIsurBL"
echo "Started on `/bin/hostname`"

module load cuda

export HF_HOME=/storage/ice-shared/vip-vvk/llm_storage/

# Run Python script
"$LLMGE_PYTHON" run_improved.py --checkpoints titanic_islands_run_7679774/island_llama3_naslib-ranking --global_path titanic_islands_run_7679774/global_data --llm_model llama3 --prompt_group naslib/ranking
