# Train script (needs the LHCO data and a GPU): runs one LHCO pseudoexperiment and saves
# everything the plot needs to plot_notebooks/lhco_single_trial_plot_data.npz
# Plot with plot_notebooks/lhco_single_trial_plot.ipynb (needs no data)
#
# Usage: python run_lhco_single_trial.py [--TRIAL 0] [--MU 0.1] ...

import argparse
import os

import numpy as np
from sklearn.utils import shuffle
from sklearn.metrics import roc_curve

from utils.stats import calc_test_statistic, estimate_kappa, per_bin_kappa, ReLU, fpr_threshold
from utils.bdt import bdt_scores, score_to_ratio
from utils.lhco import pull_total_data, pull_total_labels, generate_IAD_data, pull_standard_test_set
from utils.stats import poly_background, ATLAS_bkg, ATLAS_bkg_2, ATLAS_bkg_3, ATLAS_bkg_4, ATLAS_bkg_5, ATLAS_bkg_6, ATLAS_bkg_7, ATLAS_bkg_8, exp_poly_background

np.seterr(divide='ignore', over='ignore', invalid='ignore')

parser = argparse.ArgumentParser()
parser.add_argument("--OVERSAMPLE", type=int, default=2)
parser.add_argument("--TRIAL", type=int, default=0)  # the single pseudoexperiment to run
parser.add_argument("--BACKGROUND", type=int, default=121352)  # original number of SR bkg events
parser.add_argument("--DATASET_FRAC", type=float, default=1)  # expected SR bkg = BACKGROUND * DATASET_FRAC
parser.add_argument("--B_TAG", type=str, default="1x")  # label for the B_{...} data folder, e.g. 0p1x
parser.add_argument("--MU", type=str, default="0.1")
parser.add_argument("--FIT_FUNC", type=str, default="poly_background_7")
parser.add_argument("--NUM_BINS_TOTAL", type=int, default=225)
parser.add_argument("--NUM_BINS_SR", type=int, default=75)
parser.add_argument("--n_alphas", type=int, default=0)
parser.add_argument("--MODE", type=str, default="iad")
parser.add_argument("--DEBUG", action="store_true")
parser.add_argument("--TEST_FRAC", type=float, default=0.7)
parser.add_argument("--PLOT_FILE", type=str, default="plot_notebooks/lhco_single_trial_plot_data.npz")
args = parser.parse_args()

n_bins = args.NUM_BINS_TOTAL
n_sr_bins = args.NUM_BINS_SR # should be odd
ONE_SR_BIN = True

ff_dict = {
    "poly_background_3":poly_background,
    "poly_background_5":poly_background,
    "poly_background_7":poly_background,
    "poly_background_9":poly_background,
    "poly_background_11":poly_background,
    "ATLAS_bkg":ATLAS_bkg,
    "ATLAS_bkg_2":ATLAS_bkg_2,
    "ATLAS_bkg_3":ATLAS_bkg_3,
    "ATLAS_bkg_4":ATLAS_bkg_4,
    "ATLAS_bkg_5":ATLAS_bkg_5,
    "ATLAS_bkg_6":ATLAS_bkg_6,
    "ATLAS_bkg_7":ATLAS_bkg_7,
    "ATLAS_bkg_8":ATLAS_bkg_8,
    "exp_poly_background_3":exp_poly_background,
    "exp_poly_background_5":exp_poly_background,
    "exp_poly_background_7":exp_poly_background,
    "exp_poly_background_9":exp_poly_background,
    "exp_poly_background_11":exp_poly_background,
}

fit_function = ff_dict[args.FIT_FUNC]
if args.FIT_FUNC.startswith("poly_background_") or args.FIT_FUNC.startswith("exp_poly_background_"):
    n_lambdas = int(args.FIT_FUNC.split("_")[-1])
else:
    n_lambdas = 21

# Toy settings

OVERSAMPLE = args.OVERSAMPLE
MODE = args.MODE
MU = args.MU
background_tag = args.B_TAG if args.B_TAG is not None else args.BACKGROUND # used only to locate data / name outputs
background = args.BACKGROUND * args.DATASET_FRAC # expected number of SR bkg events
signal = float(MU) / (1 - float(MU)) * background
TRAIN_VAL_SPLIT = 0.5

# Geometry

middle_bin_indices = np.arange(n_bins // 2 - n_sr_bins // 2, n_bins // 2 + n_sr_bins // 2 + 1)

bins = np.linspace(-1, 1, n_bins+1)
bin_centers = 0.5 * (bins[1:] + bins[:-1])

middle_bin_centers = bin_centers[middle_bin_indices]
middle_bin_edges = np.concatenate((bins[middle_bin_indices] , [bins[middle_bin_indices[-1] + 1]] ))

def bin_info():

    return {'n_bins': n_bins, 'n_sr_bins': n_sr_bins, 'bins': bins, 'bin_centers': bin_centers, 'middle_bin_indices': middle_bin_indices, 'middle_bin_centers': middle_bin_centers, 'middle_bin_edges': middle_bin_edges}

# IMPORTANT: lambda is divided by the bins
true_S = signal / n_sr_bins
true_B = background / n_sr_bins

# BDT parameters

hyperparams_dict = {
    "n_ensemble": 50,
    "n_estimators": 200,
    "learning_rate": 0.1,
    "max_depth": 0,  # no depth limit (xgboost's lossguide default is 6)
    "early_stopping_rounds": 10,
    "max_leaves":31,
    "grow_policy": "lossguide",
}

FPR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5]

# standard test set (SR events, never trained on)
sts_features, sts_labels = pull_standard_test_set()

# Test names in the order run_single_toy fills them
TEST_NAMES = ["Poisson",
              "Cut-and-Count", # Deprecated
              r"$\ell$-Weights",
              r"$r$-Weights",
              "PRL-Style",
              r"PRL-Noisy", # Deprecated
              "BDT-Cut-and-Count", # Deprecated
              r"BDT-$r$-Weights",
              r"BDT-$\ell$-Weights",
]


def template_mean_scale(template_weights):

    # the SB can be signal contaminated, so normalize by the mean weight of the S=0 background template instead
    scale = np.mean(template_weights)
    if np.isfinite(scale) and np.abs(scale) > 1e-12:
        return scale
    return 1.0


# Run all the tests on one dataset
def run_tests(
        data_samples,
        ells,
        rs,
        std_scaler,
        mm_scaler,
        true_B,
        N_lambdas,
        N_kappas,
        kmode = "fixed",
        skip_bdt = True,
        fpr_grid = None,
        true_S = None,
        mode = "iad",
        oversample = 5,
        TRIAL=0,
        seed=1,
        debug=False,
        test_frac=0.5,
        data_labels=None
        ):


    current_bin_info = bin_info()

    # ########## Test: Poisson ##########
    null_x0 = (true_B, 0)
    poisson_t, poisson_info = calc_test_statistic(data_samples, None, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, lambda_fn=fit_function, debug=debug, trial=TRIAL, name="Poisson", mu=MU, one_sr_bin=ONE_SR_BIN)

    # Save the non-BDT tests
    out = {TEST_NAMES[0]: poisson_info,
    }

    # ################################
    # ########### BDT Tests ##########
    # ################################

    fpr_grid = FPR_GRID if fpr_grid is None else fpr_grid


    # TRAIN THE BDTS
    # "IAD" datasets: SR data vs an oversampled S=0 template, train and val
    _, bkg_samples = generate_IAD_data(MU, TRIAL, background_tag, oversample, mode, std_scaler, mm_scaler)


    # now we need to split into train-test-val

    # Define SR and SB from data_samples using mass column (col 0) and middle_bin_indices as SR bin edges
    sr_mask     = (data_samples[:, 0] >= middle_bin_edges[0]) & (data_samples[:, 0] <= middle_bin_edges[-1])
    SR_set = data_samples[sr_mask, :]
    SB_set = data_samples[~sr_mask, :]
    SR_lab = data_labels[sr_mask]
    SB_lab = data_labels[~sr_mask]

    # shuffle before splitting, the labels follow their events
    SR_set, SR_lab = shuffle(SR_set, SR_lab, random_state=seed)
    SB_set, SB_lab = shuffle(SB_set, SB_lab, random_state=seed)
    bkg_samples   = shuffle(bkg_samples,    random_state=seed)

    # split SR and bkg into train / val / test
    n_SR  = len(SR_set)
    n_SB = len(SB_set)
    n_bkg = len(bkg_samples)

    rng = np.random.default_rng(seed)

    # Test split for data: each event is independently assigned to test with probability test_frac (Binomial draw)
    sr_test_mask  = rng.random(n_SR)  < test_frac
    sb_test_mask  = rng.random(n_SB)  < test_frac

    # same test draw for the S=0 template, drawn after the data masks so the data splits are unchanged
    bkg_test_mask = rng.random(n_bkg) < test_frac

    SR_test  = SR_set[sr_test_mask]
    SR_rem   = SR_set[~sr_test_mask]

    SB_test  = SB_set[sb_test_mask]

    bkg_test = bkg_samples[bkg_test_mask]
    bkg_rem  = bkg_samples[~bkg_test_mask]

    # truth labels of the test events, in the row order of X_test
    y_test = np.concatenate([SR_lab[sr_test_mask], SB_lab[sb_test_mask]])

    # Train-val split is always 50-50 of the remaining (non-test) events
    sr_train_end  = int(len(SR_rem)  * TRAIN_VAL_SPLIT)
    bk_train_end  = int(len(bkg_rem) * TRAIN_VAL_SPLIT)

    SR_train  = SR_rem[:sr_train_end]
    SR_val    = SR_rem[sr_train_end:]

    bkg_train = bkg_rem[:bk_train_end]
    bkg_val   = bkg_rem[bk_train_end:]


    # define training sets for the BDT, all with mass features first
    X_test      = np.concatenate([SR_test, SB_test])
    X_train = np.concatenate([SR_train, bkg_train])
    Y_train = np.concatenate([np.ones(len(SR_train)), np.zeros(len(bkg_train))]).reshape(-1, 1)
    X_val   = np.concatenate([SR_val,   bkg_val])
    Y_val   = np.concatenate([np.ones(len(SR_val)),   np.zeros(len(bkg_val))  ]).reshape(-1, 1)

    # raw BDT scores on the toy data and the held-out S=0 template test split, plus the weight grid when logging
    # standard test set, scaled with this toy's feature scaler (mass, the last column, is not a BDT input)
    X_sts = std_scaler.transform(sts_features[:, :-1])
    bdt_out = bdt_scores(X_train[:, 1:], Y_train, X_val[:, 1:], Y_val, X_test[:, 1:], hyperparams_dict, X_template=bkg_test[:, 1:], X_sts=X_sts, seed=seed)

    # scores to density ratios
    bdt_rs = score_to_ratio(bdt_out["scores"])

    data_samples_test = X_test


    sb_mask = (data_samples_test[:, 0] < middle_bin_edges[0]) | (data_samples_test[:, 0] > middle_bin_edges[-1])
    sr_mask = ~sb_mask
    # template (S=0 background) r weights, the mean of which sets the r normalization
    template_rs = score_to_ratio(bdt_out["template_scores"])
    r_scale = template_mean_scale(template_rs)
    bdt_rs = bdt_rs / r_scale
    template_rs = template_rs / r_scale

    # ########## Test: BDT r-Weights ##########
    null_x0 = (true_B * test_frac * np.mean(bdt_rs), estimate_kappa(bdt_rs))
    bdt_r_t, bdt_r_info = calc_test_statistic(data_samples_test, bdt_rs, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, lambda_fn=fit_function, debug=debug, trial=TRIAL, name="BDT-r-Weights", mu=MU, one_sr_bin=ONE_SR_BIN)
    bdt_r_info["kappa_per_bin"] = per_bin_kappa(data_samples_test[:, 0], bdt_rs, current_bin_info["bins"])


    # estimate mu from the train set ONLY (train + val, both SR and SB; test events excluded)
    SB_rem = SB_set[~sb_test_mask]
    data_samples_trainval = np.concatenate([SR_rem, SB_rem])
    train_frac = 1 - test_frac
    null_x0_mu = (true_B * train_frac, 0)

    _, poisson_info_train = calc_test_statistic(data_samples_trainval, None, current_bin_info, null_x0_mu, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, lambda_fn=fit_function, debug=debug, trial=TRIAL, name="Poisson-Train", mu=MU, one_sr_bin=ONE_SR_BIN)
    estimated_lambdaB, estimated_lambdaS = poisson_info_train["alt_lambdaB"], poisson_info_train["alt_lambdaS"]
    estimated_mu = estimated_lambdaS / (estimated_lambdaS + estimated_lambdaB)

    # ########## Test: BDT ell-Weights ##########
    if estimated_mu > 1e-6:
        bdt_ells = ReLU(bdt_rs - 1 + estimated_mu + 1e-9) / (estimated_mu + 1e-9)

        # same ReLU map on the template r weights, whose mean sets the ell normalization
        template_ells = ReLU(template_rs - 1 + estimated_mu + 1e-9) / (estimated_mu + 1e-9)
        ell_scale = template_mean_scale(template_ells)
        bdt_ells = bdt_ells / ell_scale
    else:
        bdt_ells = np.zeros_like(bdt_rs)

    # fall back to BDT-r when mu-hat is tiny or the ReLU clips every event (degenerate classifier)
    if np.any(bdt_ells > 0):
        if debug:
            print(f"BDT-ell: {np.sum(bdt_ells > 0)} / {len(bdt_ells)} events have nonzero weight")

        null_x0 = (true_B * test_frac * np.mean(bdt_ells), estimate_kappa(bdt_ells))

        bdt_ell_t, bdt_ell_info = calc_test_statistic(data_samples_test, bdt_ells, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, lambda_fn=fit_function, debug=debug, trial=TRIAL, name="BDT-ell-Weights", mu=MU, one_sr_bin=ONE_SR_BIN)
        bdt_ell_info["kappa_per_bin"] = per_bin_kappa(data_samples_test[:, 0], bdt_ells, current_bin_info["bins"])
    else:
        if debug:
            print(f"BDT-ell: All events clipped to zero weight, falling back to BDT-r")
        bdt_ell_t = bdt_r_t
        bdt_ell_info = bdt_r_info


    # E[w] and E[w^2] of the weights each test used, over the SR signal and SR background test events (y_test, sr_mask are in the row order of data_samples_test)
    def weight_moments(weights):
        sig = (y_test == 1) & sr_mask
        bkg = (y_test == 0) & sr_mask
        return {"sig_mean_w": float(np.mean(weights[sig])) if sig.any() else np.nan,
                "sig_mean_w2": float(np.mean(weights[sig]**2)) if sig.any() else np.nan,
                "bkg_mean_w": float(np.mean(weights[bkg])) if bkg.any() else np.nan,
                "bkg_mean_w2": float(np.mean(weights[bkg]**2)) if bkg.any() else np.nan}

    # the BDT-ell fallback to BDT-r used the r weights, so its moments are those
    ell_weights_used = bdt_ells if np.any(bdt_ells > 0) else bdt_rs

    # the same moments on the standard test set (labels 1 = signal, every event in the SR), for the weight SIC = E_sig[w] / sqrt(E_bkg[w^2])
    def sts_weight_moments(weights):
        sig = sts_labels == 1
        bkg = sts_labels == 0
        return {"sts_sig_mean_w": float(np.mean(weights[sig])) if sig.any() else np.nan,
                "sts_sig_mean_w2": float(np.mean(weights[sig]**2)) if sig.any() else np.nan,
                "sts_bkg_mean_w": float(np.mean(weights[bkg])) if bkg.any() else np.nan,
                "sts_bkg_mean_w2": float(np.mean(weights[bkg]**2)) if bkg.any() else np.nan}

    # STS scores through the same score -> ratio -> template-mean maps as bdt_rs and bdt_ells
    sts_rs = score_to_ratio(bdt_out["sts_scores"]) / r_scale
    sts_ells = ReLU(sts_rs - 1 + estimated_mu + 1e-9) / (estimated_mu + 1e-9) / ell_scale if np.any(bdt_ells > 0) else sts_rs

    # copies, since the fallback aliases bdt_ell_info to bdt_r_info
    out[TEST_NAMES[7]] = {**bdt_r_info, **weight_moments(bdt_rs), **sts_weight_moments(sts_rs)}
    out[TEST_NAMES[8]] = {**bdt_ell_info, **weight_moments(ell_weights_used), **sts_weight_moments(sts_ells)}

    # ########## FPR-scanned cut on the BDT score ##########
    for fpr in fpr_grid:

        # held out dataset to compute the FPR
        threshold = fpr_threshold(template_rs, fpr)

        keep = bdt_rs > threshold
        null_x0 = (true_B * test_frac * np.mean(keep), 0)
        fpr_t, fpr_info = calc_test_statistic(data_samples_test[keep], None, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, lambda_fn=fit_function, one_sr_bin=ONE_SR_BIN)


        # signal efficiency of the same cut, SR signal only (the SR is where the BDT is trained, and the template is SR background)
        sig_sr = (y_test == 1) & sr_mask
        fpr_info["eps_sig"] = float(np.mean(keep[sig_sr])) if sig_sr.any() else np.nan
        fpr_info["n_sig_sr_test"] = int(sig_sr.sum())

        fpr_info["fpr_nominal"] = fpr
        fpr_info["fpr_realized"] = float(np.mean(template_rs > threshold))
        fpr_info["n_selected"] = int(keep.sum())
        fpr_info["n_total"] = int(len(bdt_rs))
        tmp = f"BDT-Cut-FPR{fpr:g}"
        out[tmp] = fpr_info

    # ########## ROC of the BDT score on the standard test set, for the max SIC in the notebook ##########
    # STS events are all in the SR and were never trained/validated on; raw ensemble-mean BDT scores, so thresholds are in score space
    fpr, tpr, thresholds = roc_curve(sts_labels, bdt_out["sts_scores"])
    out["BDT-ROC"] = {"fpr": fpr, "tpr": tpr, "thresholds": thresholds}

    # what the feature plot needs (test events, their weights, the template weights, labels, SR mask)
    # physical-space (unstandardized) test events, same layout as X_test: mass first, then the 4 BDT features
    X_test_phys = np.concatenate([mm_scaler.inverse_transform(X_test[:, :1]), std_scaler.inverse_transform(X_test[:, 1:])], axis=1)
    out["features"] = {"X_test": X_test, "X_test_phys": X_test_phys, "bdt_rs": bdt_rs, "bdt_ells": bdt_ells, "template_rs": template_rs, "y_test": y_test, "sr_mask": sr_mask}

    return out


# Generate one toy and run all the tests on it
def run_single_toy(MU, TRIAL, N_lambdas = 5, N_kappas = 5, kmode = "fixed", skip_bdt = False, fpr_grid = None, mode=MODE, oversample=OVERSAMPLE, debug=False):

    seed = TRIAL + 1
    np.random.seed(seed)
    data_samples, std_scaler, mm_scaler = pull_total_data(MU, TRIAL, background_tag)
    data_labels = pull_total_labels(MU, TRIAL, background_tag)
    return run_tests(data_samples, None, None, std_scaler, mm_scaler, true_B, N_lambdas, N_kappas, kmode, skip_bdt, fpr_grid, true_S, mode, oversample, TRIAL, seed=seed, debug=debug, test_frac=args.TEST_FRAC, data_labels=data_labels)


if __name__ == "__main__":
    result = run_single_toy(MU, args.TRIAL, N_lambdas = n_lambdas, N_kappas = args.n_alphas, kmode = "fixed", skip_bdt = False, fpr_grid = FPR_GRID, debug=args.DEBUG)
    np.savez(args.PLOT_FILE, **result["features"])
    print(f"Saved plot data to {args.PLOT_FILE}")
