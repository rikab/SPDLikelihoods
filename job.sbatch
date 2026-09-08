#!/bin/bash
#SBATCH --account=pi-rmastand    # <-- change to an allowed account
#SBATCH --job-name=poisson
#SBATCH --partition=gpu    # <-- change to an allowed partition
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --time=15:00:00
#SBATCH --array=1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=rmastand@rcc.uchicago.edu  # Where to send email

source /software/python-miniforge-25.3.0-el8-x86_64/etc/profile.d/conda.sh
conda activate /project/rmastand/envs/poisson_likelihoods_env/
cd /home/rmastand/poisson_likelihoods

commands=(




    "python run_lhco.py --TRIAL_START 21 --TRIAL_STOP 22 --OVERSAMPLE 1 --B 10000 --DEBUG"
    "python run_lhco.py --TRIAL_START 29 --TRIAL_STOP 30 --OVERSAMPLE 1 --B 10000 --DEBUG"
    "python run_lhco.py --TRIAL_START 34 --TRIAL_STOP 35 --OVERSAMPLE 1 --B 10000 --DEBUG"
    "python run_lhco.py --TRIAL_START 51 --TRIAL_STOP 52 --OVERSAMPLE 1 --B 10000 --DEBUG"
    "python run_lhco.py --TRIAL_START 99 --TRIAL_STOP 100 --OVERSAMPLE 1 --B 10000 --DEBUG"
    "python run_lhco.py --TRIAL_START 5 --TRIAL_STOP 6 --OVERSAMPLE 1 --B 10000 --DEBUG"
    #"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 100 --OVERSAMPLE 1 --B 121352"



  )

exec ${commands[$SLURM_ARRAY_TASK_ID]}

