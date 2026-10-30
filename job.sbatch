#!/bin/bash
#SBATCH --account=pi-rmastand   # <-- change to an allowed account
#SBATCH --job-name=poisson
#SBATCH --partition=gpu    # <-- change to an allowed partition
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --array=33-35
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




commands=(




"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG B_1x --MU 0.001 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG B_1x --MU 0.001 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 "

"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.002 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.002 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 "

"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.003 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.003 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 "

"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.004 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.004 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 "

"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.006 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.006 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 "

"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.01 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.01 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 "

"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.1 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 10 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 1 --B_TAG 1x --MU 0.1 --FIT_FUNC poly_background_7 --TEST_FRAC 0.0001 "



"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 100 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 100 --TRIAL_STOP 200 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 200 --TRIAL_STOP 300 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 300 --TRIAL_STOP 400 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 400 --TRIAL_STOP 500 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 500 --TRIAL_STOP 600 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "
"python run_lhco.py --TRIAL_START 600 --TRIAL_STOP 700 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5"
"python run_lhco.py --TRIAL_START 700 --TRIAL_STOP 800 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5"
"python run_lhco.py --TRIAL_START 800 --TRIAL_STOP 900 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5"
"python run_lhco.py --TRIAL_START 900 --TRIAL_STOP 1000 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.5 "


"python run_lhco.py --TRIAL_START 0 --TRIAL_STOP 100 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 "
"python run_lhco.py --TRIAL_START 100 --TRIAL_STOP 200 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 "
"python run_lhco.py --TRIAL_START 200 --TRIAL_STOP 300 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 "
"python run_lhco.py --TRIAL_START 300 --TRIAL_STOP 400 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 "
"python run_lhco.py --TRIAL_START 400 --TRIAL_STOP 500 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 "
"python run_lhco.py --TRIAL_START 500 --TRIAL_STOP 600 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 "
"python run_lhco.py --TRIAL_START 600 --TRIAL_STOP 700 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001"
"python run_lhco.py --TRIAL_START 700 --TRIAL_STOP 800 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001"
"python run_lhco.py --TRIAL_START 800 --TRIAL_STOP 900 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001"
"python run_lhco.py --TRIAL_START 900 --TRIAL_STOP 1000 --OVERSAMPLE 2 --BACKGROUND 121352 --DATASET_FRAC 0.1 --B_TAG 0p1x --MU 0 --FIT_FUNC poly_background_7 --TEST_FRAC 0.001 "


# 33


  )

exec ${commands[$SLURM_ARRAY_TASK_ID]}

