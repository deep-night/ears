#!/bin/bash
#SBATCH --job-name=ears_mvp
#SBATCH --gres=gpu:1
#SBATCH --partition=a100            # change to your partition name (see `gpus` output)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j_ears_mvp.log

set -e

# --- edit these ---
MODEL="Qwen/Qwen2.5-7B-Instruct"          # or Qwen/Qwen2.5-1.5B-Instruct for a quick test
CONFIG="configs/base.yaml"
# ------------------

mkdir -p logs

# If you use a venv, activate it here, e.g.:
#   source ~/venvs/ears/bin/activate
# or `module load` your CUDA/python.

# A100 supports bf16 natively. On V100, switch dtype to fp16 in configs/base.yaml.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

python scripts/train_consolidate.py \
    --config "$CONFIG" \
    --model "$MODEL" \
    --output-dir "outputs/$(date +%Y%m%d_%H%M%S)"
