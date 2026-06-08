#!/bin/bash
#SBATCH --account=m3246
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/toy_%x_b%a.out
#SBATCH --error=logs/toy_%x_b%a.err

module load conda
eval "$(conda shell.bash hook)"
conda activate rikab

MODE=$1
PYTHON=python

cd /global/cfs/cdirs/m3246/rikab/poisson_likelihoods

$PYTHON toy.py --mode $MODE --bootstrap $SLURM_ARRAY_TASK_ID
