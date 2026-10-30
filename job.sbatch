#!/bin/bash
#SBATCH --account=pi-rmastand   # <-- change to an allowed account
#SBATCH --job-name=poisson
#SBATCH --partition=gpu    # <-- change to an allowed partition
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --array=0-11
#SBATCH --mail-type=ALL
#SBATCH --mail-user=rmastand@rcc.uchicago.edu  # Where to send email

source /software/python-miniforge-25.3.0-el8-x86_64/etc/profile.d/conda.sh
conda activate /project/rmastand/envs/poisson_likelihoods_env/
#conda activate /project/rmastand/envs/muon_collider_env/


# cd /home/rmastand/poisson_likelihoods
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0.1  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0.01  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0.006  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0.004  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0.003  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0.002  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0.001  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0  --FIT_FUNC poly_background_7 --TEST_FRAC 0.1 --STAGE consolidate

# # python run_lhco.py --TRIAL_START 200 --TRIAL_STOP 400 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0  --FIT_FUNC poly_background_7 --TEST_FRAC 0.75 --STAGE consolidate
# python run_lhco.py --TRIAL_START 400 --TRIAL_STOP 600 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0  --FIT_FUNC poly_background_7 --TEST_FRAC 0.75 --STAGE consolidate
# python run_lhco.py --TRIAL_START 600 --TRIAL_STOP 800 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0  --FIT_FUNC poly_background_7 --TEST_FRAC 0.75 --STAGE consolidate
# python run_lhco.py --TRIAL_START 800 --TRIAL_STOP 1000 --OVERSAMPLE 1 --BACKGROUND 121352 --MU 0  --FIT_FUNC poly_background_7 --TEST_FRAC 0.75 --STAGE consolidate


# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 1000 --OVERSAMPLE 2 --BACKGROUND 121351 --MU 0  --FIT_FUNC poly_background_7 --TEST_FRAC 0.5  --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 1000 --OVERSAMPLE 2 --BACKGROUND 121351 --MU 0  --FIT_FUNC poly_background_7 --TEST_FRAC 0.001  --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121351 --MU 0.006  --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121351 --MU 0.006  --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 --STAGE consolidate



# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 1000 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_5 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 1000 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_5 --TEST_FRAC 0.001 --STAGE consolidate


# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x  --MU 0.006  --FIT_FUNC poly_background_5 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0.006  --FIT_FUNC poly_background_5 --TEST_FRAC 0.001 --STAGE consolidate


# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.002 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.002 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 --STAGE consolidate

# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.003 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.003 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 --STAGE consolidate

# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.004 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.004 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 --STAGE consolidate

# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.006 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.006 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 --STAGE consolidate

# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.01 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.01 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 --STAGE consolidate

# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.1 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 --STAGE consolidate
# python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.1 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 --STAGE consolidate




RUN="python run_lhco.py --OVERSAMPLE 2 --BACKGROUND 121352 --FIT_FUNC poly_background_7"
commands=()

# signal scan at 1x, every mu at every test frac (indices 0-39)
for mu in 0.001 0.002 0.003 0.004 0.006 0.01 0.025 0.05 0.075 0.1; do
  for tf in 0.5 0.7 0.9 0.0001; do
    commands+=("$RUN --TRIAL_START 0 --TRIAL_STOP 10 --DATASET_FRAC 1 --B_TAG 1x --MU $mu --TEST_FRAC $tf")
  done
done

# null at 0p1x, 100 toys per job (indices 40-59)
#for tf in 0.5 0.7 0.9 0.0001; do
for tf in 0.7 0.9 0.0001; do
  for start in $(seq 0 100 900); do
    commands+=("$RUN --TRIAL_START $start --TRIAL_STOP $((start + 100)) --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --TEST_FRAC $tf")
  done
done

# 70 total


exec ${commands[$SLURM_ARRAY_TASK_ID]}
