#!/usr/bin/env python
# coding: utf-8

import numpy as np

from scipy.special import loggamma as loggamma
from scipy.optimize import minimize_scalar
from scipy.optimize import minimize
from scipy.optimize import LinearConstraint


from scipy.special import xlogy


import tqdm
import pickle
import xgboost as xgb

import argparse
import os
import sys
import time


# ##############################
# ########## ARGPARSE ##########
# ##############################

parser = argparse.ArgumentParser()
parser.add_argument("-m", "--mode", type=str, required=True, choices=["binary", "gaussian", "rayleigh"])
parser.add_argument("-b", "--bootstrap", type=int, required=True)
parser.add_argument("-o", "--out_dir", type=str, default="/global/cfs/cdirs/m3246/rikab/poisson_likelihoods/data")
args = parser.parse_args()

mode = args.mode
bootstrap = args.bootstrap
out_dir = args.out_dir



N_lambdas = 5
N_alphas = 0


output_path = f"{out_dir}/{mode}_boot{bootstrap:04d}_lambdas{N_lambdas}_alphas{N_alphas}.pkl"

# # Skip if already done
# if os.path.exists(output_path):
#     print(f"Output already exists: {output_path}, skipping.")
#     sys.exit(0)

np.random.seed(bootstrap + {"binary": 0, "gaussian": 10_000_000, "rayleigh": 20_000_000}[mode])

print(f"Mode {mode}, Bootstrap {bootstrap}")


# ##############################
# ########## HELPERS ###########
# ##############################

def binned_likelihood(data_counts, lambdas, alphas=None):

    if alphas is None:
        alphas = np.ones_like(lambdas)

    # Clip to avoid log(0) when optimizer probes infeasible points
    lambdas = np.maximum(lambdas, 1e-12)
    alphas = np.maximum(alphas, 1e-12)

    logL = - np.sum(lambdas / alphas) + np.sum(data_counts / alphas * np.nan_to_num(np.log(lambdas / alphas))) - np.sum(loggamma(data_counts / alphas + 1))
    logL = logL - np.sum(np.log(alphas))

    return logL

def estimate_kappa(weights):
    return np.mean(weights**2) / np.mean(weights)


# #################################
# ########## BIN SETUP ############
# #################################

n_bins = 500 + 1
n_sr_bins = 5 # should be odd
middle_bin_indices = np.arange(n_bins // 2 - n_sr_bins // 2, n_bins // 2 + n_sr_bins // 2 + 1)


bins = np.linspace(-1, 1, n_bins+1)
bin_centers = 0.5 * (bins[1:] + bins[:-1])


middle_bin_centers = bin_centers[middle_bin_indices]
middle_bin_edges = np.concatenate((bins[middle_bin_indices] , [bins[middle_bin_indices[-1] + 1]] ))


# Generate (m, x) pairs
def generate(bins, B, S, C = 2, mode = 'binary'):
    bg_samples = []

    for i in range(bin_centers.shape[0]):
        n_bkg = np.random.poisson(B)
        if mode == 'gaussian':
            xs = np.random.normal(-C/2, 1, n_bkg)
        elif mode == "rayleigh":
            xs = np.random.rayleigh(1, n_bkg)
        else:
            r = np.random.rand(n_bkg)
            xs = (r < 0.5).astype(float) * -1 + (r >= 0.5).astype(float) * 1
        mass = bin_centers[i] * np.ones_like(xs)

        bg_samples.append(np.vstack([mass, xs]).T)
    bg_samples = np.vstack(bg_samples)


    sg_samples = []
    for i in range(middle_bin_indices.shape[0]):
        bin_idx = middle_bin_indices[i]
        n_sig = np.random.poisson(S )
        if mode == 'gaussian':
            xs = np.random.normal(+C/2, 1, n_sig)
        elif mode == "rayleigh":
            xs = np.random.rayleigh(C, n_sig)
        else:
            r = np.random.rand(n_sig)
            xs = (r < 1/(C + 1)).astype(float) * -1 + (r >= 1/(C + 1)).astype(float) * 1
        mass = bin_centers[bin_idx] * np.ones_like(xs)
        sg_samples.append(np.vstack([mass, xs]).T)

    sg_samples = np.vstack(sg_samples)

    return bg_samples, sg_samples, np.vstack([bg_samples, sg_samples])


# #################################
# ########## WEIGHTS ##############
# #################################

def calc_ell(x, C = 2, mode = 'binary'):

    if mode == 'gaussian':
        return np.exp(C * x)

    if mode == "rayleigh":
        return 1/C**2 * np.exp(x**2 * (1 - 1/C**2)/2)


    return (2/(C+1)) * (x < 0) + (2 * C/(C+1)) * (x > 0)

def calc_r(x, mu, C = 2, mode = 'binary'):

    return (1 - mu) + mu * calc_ell(x, C, mode)


def calc_l_hat(r, mu_hat):

    return (r - 1 + mu_hat) / mu_hat


# #####################################
# ########## LIKELIHOOD FIT ###########
# #####################################

from scipy.special import eval_legendre

# Unnormalized Legendre basis (P_0=1, so c_0 = physical rate)
def legendre_basis(n, x):
    return np.column_stack([eval_legendre(j, x) for j in range(n)])

def poly_background(coeffs, x=bin_centers):
    return legendre_basis(len(coeffs), x) @ np.asarray(coeffs)


# Alternate hypothesis
def alt_fit_likelihood(params, weighted_data_counts, weights=None, N_lambda=0, N_alpha=0):

    n_lam = N_lambda + 1
    n_alp = N_alpha + 1

    lambda_coeffs = params[:n_lam]
    alpha_coeffs = params[n_lam : n_lam + n_alp]
    lambdaS = params[n_lam + n_alp]
    k = params[n_lam + n_alp + 1]

    A_lambda = legendre_basis(n_lam, bin_centers)
    A_alpha = legendre_basis(n_alp, bin_centers)

    lambdas = (A_lambda @ lambda_coeffs).copy()

    # Poisson case
    if weights is None:
        alphas = np.ones_like(lambdas)
        k = 0
    else:
        alphas = (A_alpha @ alpha_coeffs).copy()

    lambdas[middle_bin_indices] += lambdaS
    alphas[middle_bin_indices] /= (1 + k)

    L = binned_likelihood(weighted_data_counts, lambdas, alphas)
    return -2 * L


# Null hypothesis = alt with lambdaS = k = 0
def null_fit_likelihood(params, weighted_data_counts, weights=None, N_lambda=0, N_alpha=0):

    n_lam = N_lambda + 1
    n_alp = N_alpha + 1

    _params = list(params[:n_lam + n_alp]) + [0, 0]
    return alt_fit_likelihood(_params, weighted_data_counts, weights, N_lambda, N_alpha)


# Perform the minimizations
def calc_test_statistic(data, weights, null_x0=None, method="SLSQP", N_lambda=0, N_alpha=0):

    n_lam = N_lambda + 1
    n_alp = N_alpha + 1

    if null_x0 is None:
        null_x0 = (0, 1)

    # Initial guess: constant polynomial at null_x0 values
    lambda_x0 = [null_x0[0]] + [0.0] * N_lambda
    alpha_x0 = [null_x0[1]] + [0.0] * N_alpha
    x0_null = lambda_x0 + alpha_x0

    counts, _ = np.histogram(data[:, 0], bins=bins, weights=weights)

    # Bounds
    lambda_bounds = [(0.0, None)] + [(None, None)] * N_lambda
    alpha_bounds = [(0.0, None)] + [(None, None)] * N_alpha
    null_bounds = lambda_bounds + alpha_bounds
    alt_bounds = null_bounds + [(0, None), (None, 0)]

    if method == "SLSQP":
        opts = {"ftol": 1e-12, "maxiter": 20000}

        # Positivity constraint: polynomial >= 0 at all bins
        A_lambda = legendre_basis(n_lam, bin_centers)
        A_alpha = legendre_basis(n_alp, bin_centers)

        C_lambda_null = np.hstack([A_lambda, np.zeros((len(bin_centers), n_alp))])
        C_alpha_null = np.hstack([np.zeros((len(bin_centers), n_lam)), A_alpha])
        C_null = np.vstack([C_lambda_null, C_alpha_null])

        C_lambda_alt = np.hstack([A_lambda, np.zeros((len(bin_centers), n_alp + 2))])
        C_alpha_alt = np.hstack([np.zeros((len(bin_centers), n_lam)), A_alpha, np.zeros((len(bin_centers), 2))])
        C_alt = np.vstack([C_lambda_alt, C_alpha_alt])

        null_kw = dict(bounds=null_bounds, constraints=LinearConstraint(C_null, lb=0, ub=np.inf))
        alt_kw = dict(bounds=alt_bounds, constraints=LinearConstraint(C_alt, lb=0, ub=np.inf))

    elif method == "L-BFGS-B":
        opts = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200000, "maxcor": 100}
        null_kw = dict(bounds=null_bounds)
        alt_kw = dict(bounds=alt_bounds)

    else:
        opts = {"xatol": 1e-6, "fatol": 1e-3, "maxiter": 10000}
        null_kw = dict(bounds=null_bounds)
        alt_kw = dict(bounds=alt_bounds)

    # Null fit
    result_null_t = minimize(fun=null_fit_likelihood, x0=x0_null, args=(counts, weights, N_lambda, N_alpha),
                             method=method, options=opts, **null_kw)

    # Alt fit, seeded from null result
    params0_alt = list(result_null_t.x) + [0.01, -.01]
    result_alt_t = minimize(fun=alt_fit_likelihood, x0=params0_alt, args=(counts, weights, N_lambda, N_alpha),
                            method=method, options=opts, **alt_kw)

    # Format results
    null_m2L = result_null_t.fun
    alt_m2L = result_alt_t.fun
    null_lambda_coeffs = result_null_t.x[:n_lam]
    alt_lambda_coeffs = result_alt_t.x[:n_lam]

    info_dict = {"null_lambdaB": np.sum(poly_background(null_lambda_coeffs)[middle_bin_indices]),
                 "null_lambda_coeffs": null_lambda_coeffs,
                 "null_alphaB": result_null_t.x[n_lam],
                 "null_alpha_coeffs": result_null_t.x[n_lam : n_lam + n_alp],
                 "null_m2L": result_null_t.fun,
                 "alt_lambdaB": np.sum(poly_background(alt_lambda_coeffs)[middle_bin_indices]),
                 "alt_lambda_coeffs": alt_lambda_coeffs,
                 "alt_alphaB": result_alt_t.x[n_lam],
                 "alt_alpha_coeffs": result_alt_t.x[n_lam : n_lam + n_alp],
                 "alt_lambdaS": result_alt_t.x[n_lam + n_alp] * len(middle_bin_indices),
                 "alt_k": result_alt_t.x[n_lam + n_alp + 1],
                 "alt_m2L": result_alt_t.fun,
                 "t": null_m2L - alt_m2L}

    t = null_m2L - alt_m2L
    return t, info_dict


# #####################################
# ########## CONFIGURATION ############
# #####################################

# Test names need to be in the same order as the tests in `run_single_toy` below
TEST_NAMES = ["Poisson",
            #   "Cut-and-Count",
            #   r"$\ell$-Weights",
            #   r"$r$-Weights",
              "PRL-Style",
            #   r"PRL-Noisy",
              r"BDT-$r$-Weights",
              r"BDT-$\ell$-Weights",
]

hyperparams_dict = {
    "n_ensemble": 10,
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.1,
    "subsample": 0.7,
    "early_stopping_rounds": 10,
    "min_split_loss": 0,
    "max_delta_step": 0,
    "sampling_method": "uniform",
}

# Helper Functions
def Theta(x):
    return (x > 0)

def ReLU(x):
    return x * Theta(x)

total_SR_signals = [0, ]
total_SR_backgrounds = [100, ]
C_binary = 2
C_gaussian = 1
C_rayleigh = np.sqrt(1.96)
rrm_noise = 0.001


# ###########################################
# ########## RUN SINGLE TOY #################
# ###########################################

def run_single_toy(true_S, true_B, true_C = 2, rrm_noise = 0, mode = 'binary'):

    # Tuple of all test infos, in the same order as TEST_NAMES
    results_tuple = ()

    # Generate samples
    bg_samples, sg_samples, data_samples = generate(bins, true_B, true_S, C = true_C, mode = mode)
    true_mu = true_S / (true_S + true_B)

    # Get all weight functions of interest
    ells = calc_ell(data_samples[:,1], true_C, mode) * np.exp(rrm_noise * np.random.normal(size = len(data_samples[:,1])))
    rs = calc_r(data_samples[:,1], true_mu, true_C, mode) * np.exp(rrm_noise * np.random.normal(size = len(data_samples[:,1])))

    # Normalize weights by their mean in the SR.
    sr_mask = np.isin(np.digitize(data_samples[:, 0], bins), middle_bin_indices + 1)
    eps_sr = 1e-12

    def normalize_by_sr_mean(weights):
        if np.any(sr_mask):
            sr_mean = np.mean(weights[sr_mask])
            if np.isfinite(sr_mean) and np.abs(sr_mean) > eps_sr:
                return weights / sr_mean
        return weights

    ells = normalize_by_sr_mean(ells)
    rs = normalize_by_sr_mean(rs)

    # Test 0: Poisson
    null_x0 = (true_B, 0)
    poisson_t, poisson_info = calc_test_statistic(data_samples, None, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)
    results_tuple += (poisson_info,)

    # # Test 1: Cut-and-Count (Approx FPR ~ 50%)
    # data_cut = data_samples[rs > rs.mean()]
    # null_x0 = (true_B * np.mean(rs > rs.mean()), 0)
    # cut_t, cut_info = calc_test_statistic(data_cut, None, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)
    # results_tuple += (cut_info,)

    # # Test 2: \ell-Weights
    # null_x0 = (true_B * np.mean(ells), estimate_kappa(ells))
    # ell_t, ell_info = calc_test_statistic(data_samples, ells, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)
    # results_tuple += (ell_info,)

    # # Test 3: r-Weights
    # null_x0 = (true_B * np.mean(rs), estimate_kappa(rs))
    # r_t, r_info = calc_test_statistic(data_samples, rs, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)
    # results_tuple += (r_info,)

    # Test 6: PRL-Style
    null_x0 = (true_B * np.mean(ells), estimate_kappa(ells))
    estimated_lambdaB, estimated_lambdaS = poisson_info["alt_lambdaB"], poisson_info["alt_lambdaS"]
    estimated_mu = estimated_lambdaS / (estimated_lambdaS + estimated_lambdaB)
    results_tuple += (poisson_info,)

    if estimated_mu > 1e-3:

        prl_ells = (rs -1 + estimated_mu+  1e-9) / (estimated_mu + 1e-9)
        prl_ells = normalize_by_sr_mean(prl_ells)
        prl_ells = ReLU(prl_ells)
        prl_t, prl_info = calc_test_statistic(data_samples, prl_ells, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)

    else:

        prl_t = poisson_t
        prl_info = poisson_info

    # # Test 8: PRL-Style on Auxilliary Set
    # null_x0 = (true_B * np.mean(ells), estimate_kappa(ells))
    # estimated_lambdaB, estimated_lambdaS = poisson_info["alt_lambdaB"], poisson_info["alt_lambdaS"]
    # estimated_mu = estimated_lambdaS / (estimated_lambdaS + estimated_lambdaB)

    # sigma = 1
    # if estimated_mu > 1e-3:
    #     prl_ells = (rs * np.exp(sigma * np.random.normal(size = len(data_samples[:,1]))) -1 + estimated_mu+  1e-9) / (estimated_mu + 1e-9)
    #     prl_ells = normalize_by_sr_mean(prl_ells)
    #     prl_ells = ReLU(prl_ells)
    #     prl_t, aux_prl_info = calc_test_statistic(data_samples, prl_ells, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)
    # else:
    #     prl_t = poisson_t
    #     aux_prl_info = poisson_info
    # results_tuple += (aux_prl_info,)


    # ##########################
    # ########### BDT ##########
    # ##########################

    n_folds = 5
    fold_idx = np.arange(len(data_samples)) % n_folds
    np.random.shuffle(fold_idx)  # randomize which events land in which fold

    scores_fold = np.empty((len(data_samples), hyperparams_dict["n_ensemble"]))

    for fold in range(n_folds):

        test_mask = (fold_idx == fold)
        train_mask = ~test_mask

        # SR-only cut (same as before) applied to both train and test data
        data_train_fold = data_samples[train_mask]
        data_test_fold = data_samples[test_mask]

        if n_folds == 1:
            _, data_train_fold, _ = generate(bins, true_B, true_S, C=true_C, mode=mode)
            data_test_fold = data_samples

        # Fresh backgrounds for this fold (train + val)
        bg_bdt_train, _, _ = generate(bins, true_B, true_S, C=true_C, mode=mode)
        bg_bdt_val, _, _ = generate(bins, true_B, true_S, C=true_C, mode=mode)

        # Restrict everything to the SR in mass
        in_sr = lambda arr: arr[np.isin(np.digitize(arr[:, 0], bins), middle_bin_indices + 1)]
        bg_bdt_train = in_sr(bg_bdt_train)
        bg_bdt_val = in_sr(bg_bdt_val)
        data_train_sr = in_sr(data_train_fold)
        # NOTE: test set is NOT SR-restricted — we need scores for every event in data_samples

        X_train = np.vstack([bg_bdt_train[:, 1:], data_train_sr[:, 1:]])
        Y_train = np.concatenate([np.zeros(len(bg_bdt_train)), np.ones(len(data_train_sr))])
        w_train = np.concatenate([np.ones(len(bg_bdt_train)) * len(data_train_sr) / len(bg_bdt_train),
                                np.ones(len(data_train_sr))])

        # Val: same recipe on the held-out bg + a SR-restricted slice of the train data
        X_val = np.vstack([bg_bdt_val[:, 1:], data_train_sr[:, 1:]])
        Y_val = np.concatenate([np.zeros(len(bg_bdt_val)), np.ones(len(data_train_sr))])
        w_val = np.concatenate([np.ones(len(bg_bdt_val)) * len(data_train_sr) / len(bg_bdt_val),
                                np.ones(len(data_train_sr))])

        # Predict on this fold's held-out slice of data_samples (no SR cut on test)
        X_test_fold = data_test_fold[:, 1:]

        for i_tree in range(hyperparams_dict["n_ensemble"]):
            bst_i = xgb.XGBClassifier(
                n_estimators=hyperparams_dict["n_estimators"],
                max_depth=hyperparams_dict["max_depth"],
                learning_rate=hyperparams_dict["learning_rate"],
                min_split_loss=hyperparams_dict["min_split_loss"],
                max_delta_step=hyperparams_dict["max_delta_step"],
                subsample=hyperparams_dict["subsample"],
                early_stopping_rounds=hyperparams_dict["early_stopping_rounds"],
                sampling_method=hyperparams_dict["sampling_method"],
                tree_method="hist",
                objective="binary:logistic",
                random_state=i_tree + 1 + 1000 * fold + 10000 * bootstrap,
                eval_metric="logloss")

            bst_i.fit(X_train, Y_train, sample_weight=w_train,
                    eval_set=[(X_train, Y_train), (X_val, Y_val)],
                    sample_weight_eval_set=[w_train, w_val],
                    verbose=False)

            scores_fold[test_mask, i_tree] = bst_i.predict_proba(
                X_test_fold, iteration_range=(0, bst_i.best_iteration))[:, 1]

    # Turn the scores into r- and ell- weights, using the estimated mu from the PRL-style fit
    mean_scores = scores_fold.mean(axis=1)
    bdt_rs = mean_scores / (1 - mean_scores + 1e-12)
    bdt_ells = ((bdt_rs - (1 - estimated_mu)) / estimated_mu)
    bdt_rs = normalize_by_sr_mean(bdt_rs)
    bdt_ells = normalize_by_sr_mean(bdt_ells)
    bdt_ells = ReLU(bdt_ells)

    # Test: BDT r-Weights
    null_x0 = (true_B * np.mean(bdt_rs), estimate_kappa(bdt_rs))
    bdt_r_t, bdt_r_info = calc_test_statistic(data_samples, bdt_rs, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)
    bdt_r_info["bdt_rs"] = bdt_rs
    results_tuple += (bdt_r_info,)

    # Test: BDT ell-Weights
    null_x0 = (true_B * np.mean(bdt_ells), estimate_kappa(bdt_ells))
    if estimated_mu > 1e-3:
        null_x0 = (true_B * np.mean(bdt_ells), estimate_kappa(bdt_ells))
        bdt_ell_t, bdt_ell_info = calc_test_statistic(data_samples, bdt_ells, null_x0, N_lambda=N_lambdas, N_alpha=N_alphas)
    else:
        bdt_ell_t = poisson_t
        bdt_ell_info = poisson_info
    bdt_ell_info["bdt_ells"] = bdt_ells
    results_tuple += (bdt_ell_info,)

    return results_tuple




# #################################
# ########## MAIN #################
# #################################

start_time = time.time()

if mode == "binary":
    true_C = C_binary
elif mode == "gaussian":
    true_C = C_gaussian
else:
    true_C = C_rayleigh

results_per_signal = []
for s, b in zip(total_SR_signals, total_SR_backgrounds):
    if mode == "gaussian":
        s_per_bin = s / n_sr_bins
        b_per_bin = b / n_sr_bins
    else:
        s_per_bin = s // n_sr_bins
        b_per_bin = b // n_sr_bins

    print(f"Running S={s}, B={b}...")
    infos = run_single_toy(s_per_bin, b_per_bin, true_C=true_C, rrm_noise=rrm_noise, mode=mode)
    per_test = {name: info for name, info in zip(TEST_NAMES, infos)}
    results_per_signal.append(per_test)

    current_time = time.time()
    elapsed_time = current_time - start_time
    print(f"Finished S={s}, B={b} in {elapsed_time:.2f} seconds\n")

os.makedirs(out_dir, exist_ok=True)
with open(output_path, "wb") as f:
    pickle.dump({
        "mode": mode,
        "bootstrap": bootstrap,
        "total_SR_signals": total_SR_signals,
        "total_SR_backgrounds": total_SR_backgrounds,
        "results_per_signal": results_per_signal,
    }, f)

print(f"Saved results to {output_path}")
print(f"Total elapsed time: {time.time() - start_time:.2f} seconds")

