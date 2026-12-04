#!/bin/bash
#SBATCH --job-name=dl
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage (from the repo folder on the server):
#   mkdir -p logs
#   sbatch --job-name=point --time=01:00:00 slurm/run_python.sh src/train_point.py FD001
cd /data/teams/team6/uncertainty-aware-predictive-maintenance
/data/teams/team6/venv/bin/python "$@"