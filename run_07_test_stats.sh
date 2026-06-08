#!/bin/bash
#SBATCH --account=m3246
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/test_stats_w%x_b%a_%A.out
#SBATCH --error=logs/test_stats_w%x_b%a_%A.err

module load conda
eval "$(conda shell.bash hook)"
conda activate rikab

WINDOW=$1
PYTHON=python

cd /global/cfs/cdirs/m3246/rikab/dimuon_scan

$PYTHON 07_test_statistics.py \
    -win $WINDOW \
    -b $SLURM_ARRAY_TASK_ID \
    -fit 5 \
    -train_samesign \
    -name lowmass_scan_2026_03_11_HLT_Mu30_TkMu11
