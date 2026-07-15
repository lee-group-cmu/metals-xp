#!/bin/bash
# =============================================================================
# SLURM SUBMISSION SCRIPT — Wright Cluster (CMU StatDS)
# Submit : sbatch scripts/submit_pipeline_andrae.sh
# Monitor: tail -f data/runs/andrae_no_split_v1_3PARAMS/andrae_no_split_v1_3PARAMS.log
#          squeue -u $USER
# =============================================================================

#SBATCH --partition=statds
#SBATCH --job-name=andrae-no-split-subsample

# ── Resources ─────────────────────────────────────────────────────────────────
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --time=48:00:00

# ── Output / notifications ────────────────────────────────────────────────────
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --mail-user=jdingram@andrew.cmu.edu
#SBATCH --mail-type=BEGIN,END,FAIL

ANDREW_ID="jdingram"
ENV_NAME="parametric-cd"
PYTHON="/home/export/${ANDREW_ID}/.conda/envs/${ENV_NAME}/bin/python"

# =============================================================================
# RUN
# =============================================================================
echo "========================================"
echo "Job ID     : ${SLURM_JOB_ID}"
echo "Node       : $(hostname)"
echo "Start time : $(date)"
echo "Python     : ${PYTHON}"
echo "========================================"

cd /home/export/${ANDREW_ID}/main/metals-xp || exit 1

srun "${PYTHON}" scripts/run_pipeline_andrae_4params.py

echo "========================================"
echo "End time : $(date)"
echo "========================================"
