#!/bin/bash
# =============================================================================
# SLURM SUBMISSION SCRIPT — Wright Cluster (CMU StatDS)
# v6 experiment suite — variant: calib_mm3s
# Submit : sbatch scripts/submit_v6_calib_mm3s.sh
# Monitor: tail -f data/runs/andrae_v6_3p_calib_mm3s/andrae_v6_3p_calib_mm3s.log
#          squeue -u $USER
# =============================================================================

#SBATCH --partition=statds
#SBATCH --job-name=v6-mm3s

# ── Resources ─────────────────────────────────────────────────────────────────
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=4G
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

srun "${PYTHON}" scripts/run_pipeline_andrae_3params_v6_calib_mm3s.py

echo "========================================"
echo "End time : $(date)"
echo "========================================"
