# fit the mu = 0 weight noise to C / (training size) and write the optimal test fraction per B
import json
import os
import subprocess
from multiprocessing import Pool

import numpy as np
from scipy.stats import expon, norm, rayleigh

import scan_config as sc

# toys per (mode, C, B) for the fit, few since only the median noise is needed
N_FIT_TOYS = 15

# training fraction of run_toys' default split
TRAIN_FRAC = 0.45

# fits never use a C below this when setting the test fraction
C_FLOOR = 1.0

FIT_ROOT = os.path.join(sc.SCAN_ROOT, "cfit")


# background density of the feature on the grid
def background_density(mode, C, grid):

    if mode == "gaussian":
        return norm.pdf(grid, -C / 2, 1)
    if mode == "rayleigh":
        return rayleigh.pdf(grid, scale=1)
    return expon.pdf(grid)


# BDT weights file of one fit job
def bdt_weights_path(mode, C, background):

    return os.path.join(FIT_ROOT, mode, f"B{background:g}", f"bdt_weights_{sc.stem(mode, 0.0, C)}.npz")


# run the null toys of one (mode, C, B) unless they are already on disk
def run_fit_job(job):

    # skip jobs already on disk
    mode, C, background = job
    if os.path.exists(bdt_weights_path(mode, C, background)):
        return job

    # same settings as the scan, default split, seeds clear of the scan's
    fpr_grid = ",".join(f"{f:g}" for f in sc.FPR_GRID)
    seed = sc.seed_for(mode, C, background, 0.0, 0) + 90000000
    outdir = os.path.dirname(bdt_weights_path(mode, C, background))
    command = f"python3 run_toys.py --mode {mode} --mu 0.0 --background {background:g} --C {C:g} --kmode {sc.KMODE} --ntoys {N_FIT_TOYS} --n-lambda {sc.N_LAMBDA} --n-kappa {sc.N_KAPPA} --n-bins {sc.N_BINS} --n-sr-bins {sc.N_SR_BINS} --rrm-noise {sc.RRM_NOISE!r} --fpr-grid {fpr_grid} --seed {seed} --outdir {outdir}"
    subprocess.run(command, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    return job


# median over toys of E_B[w^2] / E_B[w]^2 - 1
def weight_noise(mode, C, background):

    # grid and per-toy BDT weights
    with np.load(bdt_weights_path(mode, C, background)) as saved:
        grid = saved["grid"].astype(float)
        r_hat = saved["r_hat"].astype(float)
    p_B = background_density(mode, C, grid)
    return float(np.median(np.sum(p_B * r_hat**2, axis=1) * np.sum(p_B) / np.sum(p_B * r_hat, axis=1)**2 - 1))


# optimal test fraction for the correction 1 + C / ((1 - f) B)
def optimal_test_frac(C, background):

    ratio = C / background
    return (1 + ratio) - np.sqrt(ratio * (1 + ratio))


def main():

    # every fit job in parallel
    jobs = [(mode, C, background) for mode in sc.MODES for C in sc.SCAN_CS[mode] for background in sc.BACKGROUNDS]
    with Pool(min(len(jobs), 22)) as pool:
        pool.map(run_fit_job, jobs, chunksize=1)

    # C from the log-mean of noise times training size over every B with nonzero noise, slope fixed at -1
    table = {}
    for mode in sc.MODES:
        for C_toy in sc.SCAN_CS[mode]:
            noise = {background: weight_noise(mode, C_toy, background) for background in sc.BACKGROUNDS}
            times_n = {background: noise[background] * TRAIN_FRAC * background for background in sc.BACKGROUNDS}
            C_fit = float(np.exp(np.mean(np.log([value for value in times_n.values() if value > 0]))))
            C_used = max(C_fit, C_FLOOR)
            table[f"{mode}_C{C_toy:g}"] = {"C_fit": C_fit, "C_used": C_used, "n_fit_toys": N_FIT_TOYS, "noise": {f"{b:g}": noise[b] for b in sc.BACKGROUNDS}, "noise_times_n": {f"{b:g}": times_n[b] for b in sc.BACKGROUNDS}, "test_frac": {f"{b:g}": round(float(optimal_test_frac(C_used, b)), 4) for b in sc.BACKGROUNDS}}
            print(f"{mode:9s} C={C_toy:<5g} noise x n at B = " + " ".join(f"{times_n[b]:.3f}" for b in sc.BACKGROUNDS) + f"  C fit {C_fit:.3f}, used {C_used:.3f}, test fraction " + " ".join(f"{table[f'{mode}_C{C_toy:g}']['test_frac'][f'{b:g}']:.4f}" for b in sc.BACKGROUNDS))

    with open(sc.OPTIMAL_FILE, "w") as f:
        json.dump(table, f, indent=2)
    print(f"saved {sc.OPTIMAL_FILE}")


if __name__ == "__main__":
    main()
