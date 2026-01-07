#!/bin/bash
#$ -N dpqc_plot
#$ -cwd
#$ -l h_rt=02:00:00
#$ -l h_vmem=16G
#$ -o /dev/null
#$ -e /dev/null

# --- Create a per-run log + output directory ---
RUN_TAG=$(date +%Y-%m-%d_%H-%M-%S)
RUN_DIR=logs/${JOB_NAME}_${RUN_TAG}_${JOB_ID}
mkdir -p "$RUN_DIR"

# Redirect stdout/stderr into the per-run directory
exec > "$RUN_DIR/stdout.out"
exec 2> "$RUN_DIR/stderr.err"

# --- Safety: limit threads ---
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false

# --- Activate environment ---
source ~/projects/DynParQCircLearning/eddie_DPQC_venv/bin/activate

# --- Log metadata (so you can always identify a run) ---
echo "========== RUN METADATA =========="
echo "Job name:   ${JOB_NAME}"
echo "Job ID:     ${JOB_ID}"
echo "Host:       $(hostname)"
echo "Start time: $(date)"
if command -v git >/dev/null 2>&1; then
  echo "Git commit: $(git rev-parse HEAD 2>/dev/null || echo 'N/A')"
  echo "Git status: $(git status --porcelain 2>/dev/null | wc -l | tr -d ' ') files changed"
fi
echo "Run dir:    ${RUN_DIR}"
echo "=================================="

# Tell Python where to write plots for this run
export DPQC_OUTDIR="$RUN_DIR/plots"

# --- Run code ---
python -m src.examples.plot_training_tc

echo "End time:   $(date)"