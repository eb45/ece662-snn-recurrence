#!/bin/bash
#SBATCH --job-name=dvs_cache
#SBATCH --output=logs/dvs_cache_%j.out
#SBATCH --error=logs/dvs_cache_%j.err
#SBATCH --account=users
#SBATCH --partition=compsci
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00

# Folder containing dvs_data.py. Defaults to wherever you ran sbatch.
# If you submit from somewhere else, replace this with the full path to your 662 folder.
PROJECT_DIR="${SLURM_SUBMIT_DIR}"

ENV_ROOT="/home/users/acc123/venvs/ece662-py312"
DATA_ROOT="/home/users/acc123/dvs128_gesture"

cd "$PROJECT_DIR" || exit 1
source "$ENV_ROOT/bin/activate"

python dvs_data.py --root "$DATA_ROOT"