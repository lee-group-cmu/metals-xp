#!/bin/bash
# =============================================================================
# SLURM SUBMISSION SCRIPT — Wright Cluster (CMU StatDS)
# Submit: sbatch scripts/submit_pipeline.sh
# Monitor: tail -f data/runs/<RUN_NAME>/<RUN_NAME>.log
#          squeue -u $USER
# =============================================================================

#SBATCH --partition=statds
#SBATCH --job-name=xp-npe-no-bias

# ── Resources ─────────────────────────────────────────────────────────────────
#SBATCH --gres=gpu:0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G

#SBATCH --time=48:00:00

# ── Output / notifications ────────────────────────────────────────────────────
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

#SBATCH --mail-user=jdingram@andrew.cmu.edu
#SBATCH --mail-type=BEGIN,END,FAIL

ANDREW_ID="jdingram"
ENV_NAME="parametric-cd"       # name of your conda environment

PYTHON="/home/export/${ANDREW_ID}/.conda/envs/${ENV_NAME}/bin/python"

# =============================================================================
# RUN
# =============================================================================

echo "========================================"
echo "Job ID     : ${SLURM_JOB_ID}"
echo "Node       : $(hostname)"
echo "GPUs       : ${CUDA_VISIBLE_DEVICES}"
echo "Start time : $(date)"
echo "Python     : ${PYTHON}"
echo "========================================"

cd /home/export/${ANDREW_ID}/main/metals-xp || exit 1

srun "${PYTHON}" scripts/run_pipeline_no_selection_bias.py

echo "========================================"
echo "End time : $(date)"
echo "========================================"