#!/bin/bash
#$ -N dpqc_plot
#$ -cwd
#$ -l h_rt=02:00:00
#$ -l h_vmem=16G
#$ -o logs/$JOB_NAME.$JOB_ID.out
#$ -e logs/$JOB_NAME.$JOB_ID.err

# --- Safety: limit threads ---
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false

# --- Activate environment ---
source ~/projects/DynParQCircLearning/eddie_DPQC_venv/bin/activate

# --- Run code ---
python -m src.examples.plot_training_tc