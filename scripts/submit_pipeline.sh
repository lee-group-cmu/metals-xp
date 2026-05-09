#!/bin/bash
# =============================================================================
# SLURM SUBMISSION SCRIPT — Wright Cluster (CMU StatDS)
# Submit: sbatch scripts/submit_pipeline.sh
# Monitor: tail -f data/runs/<RUN_NAME>/<RUN_NAME>.log
#          squeue -u $USER
# =============================================================================

# ── Partition & job identity ──────────────────────────────────────────────────
#SBATCH --partition=statds
#SBATCH --job-name=xp-npe-lf2i

# ── Resources ─────────────────────────────────────────────────────────────────
# 1 GPU for NPE (MAF) training and calibration network training.
# L40 has 48 GB VRAM; 1 is sufficient unless the MAF is very large.
#SBATCH --gres=gpu:1

# CPUs: joblib inside lf2i uses n_jobs=-2 (all but one core).
# 16 gives a good balance between posterior-evaluation parallelism and fairness.
# Increase to 32 if posterior evaluation is the bottleneck.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32

# Memory per CPU. 16 CPUs × 8 GB = 128 GB total.
# The full dataset + tensors for NPE training fit comfortably here.
# Reduce to 4G if the run is small/subsampled; increase to 16G for full data.
#SBATCH --mem-per-cpu=3G

# Wall-clock limit (max 48:00:00 on Wright).
# Full run (no subsampling) can approach 24 h; set conservatively.
# Adjust downward once you know typical runtime to improve scheduling.
#SBATCH --time=48:00:00

# ── Output / notifications ────────────────────────────────────────────────────
# Slurm stdout/stderr — useful as a fallback if the run log fails to open.
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

#SBATCH --mail-user=jdingram@andrew.cmu.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# =============================================================================
# ENVIRONMENT — edit ANDREW_ID and ENV_NAME for your setup
# Compute nodes do not have conda; use the full path to the Python executable.
# Run `which python` inside your activated conda env on the head node to get it.
# =============================================================================

ANDREW_ID="jdingram"
ENV_NAME="parametric-cd"       # name of your conda environment

PYTHON="/home/export/${ANDREW_ID}/.conda/envs/${ENV_NAME}/bin/python"

# =============================================================================
# RUN
# =============================================================================

# Print job context to Slurm log for debugging
echo "========================================"
echo "Job ID     : ${SLURM_JOB_ID}"
echo "Node       : $(hostname)"
echo "GPUs       : ${CUDA_VISIBLE_DEVICES}"
echo "Start time : $(date)"
echo "Python     : ${PYTHON}"
echo "========================================"

# Navigate to project root (adjust if your repo lives elsewhere)
cd /home/export/${ANDREW_ID}/main/metals-xp || exit 1

srun "${PYTHON}" scripts/run_pipeline.py

echo "========================================"
echo "End time : $(date)"
echo "========================================"

# NOTES:
# - load in the trained NPE, use no GPU