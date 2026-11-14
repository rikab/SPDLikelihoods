# Generic imports
import os
from sklearn.utils import shuffle
from sklearn.metrics import roc_curve

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2, wasserstein_distance
from tqdm import tqdm
from rikabplotlib.plot_utils import newplot, hist_with_errors, hist_with_outline
use_tex = False
import argparse

from utils.stats import calc_test_statistic, consolidate_dicts, estimate_kappa, per_bin_kappa, ReLU, fpr_threshold, curve_fit_m_inv

from utils.bdt import bdt_scores, score_to_ratio
from utils.lhco import pull_total_data, pull_total_labels, generate_IAD_data, pull_standard_test_set

from utils.stats import legendre_basis, poly_background, ATLAS_bkg, ATLAS_bkg_2, ATLAS_bkg_3, ATLAS_bkg_4, ATLAS_bkg_5, ATLAS_bkg_6, ATLAS_bkg_7, ATLAS_bkg_8, exp_poly_background, clip_weights

np.seterr(divide='ignore', over='ignore', invalid='ignore')


parser = argparse.ArgumentParser()
parser.add_argument("--OVERSAMPLE", type=int, default=1)
parser.add_argument("--TRIAL_START", type=int, default=0)
parser.add_argument("--TRIAL_STOP", type=int, default=1)

parser.add_argument("--BACKGROUND", type=int, default=121352)#121352) # original number of SR bkg events
parser.add_argument("--DATASET_FRAC", type=float, default=1.0) # expected SR bkg = BACKGROUND * DATASET_FRAC
parser.add_argument("--B_TAG", type=str, default=None) # label for the B_{...} data folder / output names, e.g. 0p1x; defaults to BACKGROUND
parser.add_argument("--MU", type=str, default="0")
parser.add_argument("--FIT_FUNC", type=str, default="poly_background_11")
parser.add_argument("--NUM_BINS_TOTAL", type=int, default=225)
parser.add_argument("--NUM_BINS_SR", type=int, default=75)
parser.add_argument("--n_alphas", type=int, default=0)


#parser.add_argument("--PLOTS_DIR", type=str, default="plots_335_75")

parser.add_argument("--MODE", type=str, default="iad")
parser.add_argument("--STAGE", type=str, default="run", choices=["run", "consolidate"])
parser.add_argument("--DEBUG", action="store_true", default=False)
parser.add_argument("--TEST_FRAC", type=float, default=0.5)
# Run only trial TRIAL_START and save what plot_notebooks/lhco_single_trial_plot.ipynb needs to PLOT_FILE
parser.add_argument("--SINGLE_TRIAL_WITH_PLOTS", action="store_true", default=False)
parser.add_argument("--PLOT_FILE", type=str, default="plot_notebooks/lhco_single_trial_plot_data.npz")

# the single-trial plot uses its own settings as defaults (explicit command-line values still win)
if parser.parse_known_args()[0].SINGLE_TRIAL_WITH_PLOTS:
    parser.set_defaults(OVERSAMPLE=2, B_TAG="1x", MU="0.1", FIT_FUNC="poly_background_7", TEST_FRAC=0.7)

args = parser.parse_args()
n_bins = args.NUM_BINS_TOTAL
n_sr_bins = args.NUM_BINS_SR # 15*5 # should be odd
N_TRIALS = args.TRIAL_STOP - args.TRIAL_START
SUFFIX = ""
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

plots_dir = f"plots_{args.NUM_BINS_TOTAL}_{args.NUM_BINS_SR}{SUFFIX}"
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

pickles_dir = f"pickles_{args.NUM_BINS_TOTAL}_{args.NUM_BINS_SR}{SUFFIX}"
if not os.path.exists(pickles_dir):
    os.makedirs(pickles_dir)
    

fit_function = ff_dict[args.FIT_FUNC]
if args.FIT_FUNC == "poly_background_3":
    n_lambdas = 3
elif args.FIT_FUNC == "poly_background_5":
    n_lambdas = 5
elif args.FIT_FUNC == "poly_background_7":
    n_lambdas = 7
elif args.FIT_FUNC == "poly_background_9":
    n_lambdas = 9
elif args.FIT_FUNC == "poly_background_11":
    n_lambdas = 11
elif args.FIT_FUNC.startswith("exp_poly_background_"):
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

# Fit settings



# Geometry

middle_bin_indices = np.arange(n_bins // 2 - n_sr_bins // 2, n_bins // 2 + n_sr_bins // 2 + 1)

bins = np.linspace(-1, 1, n_bins+1)
bin_centers = 0.5 * (bins[1:] + bins[:-1])

middle_bin_centers = bin_centers[middle_bin_indices]
middle_bin_edges = np.concatenate((bins[middle_bin_indices] , [bins[middle_bin_indices[-1] + 1]] ))

# @RADHA, is there a better way to do this global bin info
def bin_info():

    return {'n_bins': n_bins, 'n_sr_bins': n_sr_bins, 'bins': bins, 'bin_centers': bin_centers, 'middle_bin_indices': middle_bin_indices, 'middle_bin_centers': middle_bin_centers, 'middle_bin_edges': middle_bin_edges}

data_samples, _, _ = pull_total_data(MU, 0, background_tag)


# IMPORTANT: lambda is divided by the bins
true_S = signal / n_sr_bins
true_B = background / n_sr_bins

# BDT parameters

#Original hyperparameters
hyperparams_dict = {
    "n_ensemble": 50,
    "n_estimators": 200,
    "learning_rate": 0.1,
    "max_depth": 0,  # no depth limit (xgboost's lossguide default is 6)
    "early_stopping_rounds": 10,
       "max_leaves":31,
      "grow_policy": "lossguide",
}

# hyperparams_dict = {
#     "n_ensemble": 100,
#     "n_estimators": 100,
#     "max_depth": 1,
#     "learning_rate": 0.1,
#     "subsample": 0.7,
#     "early_stopping_rounds": 10,
#     "min_split_loss": 0,
#     "max_delta_step": 0,
#     "sampling_method": "uniform",
# }


FPR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5]

# standard test set (SR events, never trained on), only needed when running the BDTs
if args.STAGE == "run":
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
    # import matplotlib.pyplot as plt
    # plt.figure()
    # popt =  curve_fit_m_inv(data_samples[:,0],
    #                        None, 
    #                        current_bin_info["middle_bin_edges"][0], 
    #                        current_bin_info["middle_bin_edges"][-1], 
    #                        current_bin_info["bins"][0], 
    #                        current_bin_info["bins"][-1], 
    #                        current_bin_info["bins"][1] - current_bin_info["bins"][0], 
    #                        N_lambda=9)


    # SB_LEFT = current_bin_info["bins"][0]
    # SB_RIGHT = current_bin_info["bins"][-1]
    # SR_LEFT = current_bin_info["middle_bin_edges"][0]
    # SR_RIGHT = current_bin_info["middle_bin_edges"][-1]
    # bin_width = current_bin_info["bins"][1] - current_bin_info["bins"][0]
    # N_SB_RIGHT_BINS = round((SB_RIGHT - SR_RIGHT) / bin_width)
    # N_SB_LEFT_BINS = round((SR_LEFT - SB_LEFT) / bin_width)
    # N_BINS_TOTAL = N_SB_LEFT_BINS + N_SB_RIGHT_BINS
    # bins_SB_left = np.linspace(SB_LEFT, SR_LEFT, N_SB_LEFT_BINS+1)
    # bins_SB_right = np.linspace(SR_RIGHT, SB_RIGHT, N_SB_RIGHT_BINS+1)
    # bins = np.concatenate([bins_SB_left, bins_SB_right])
    # bin_centers = 0.5*np.concatenate([bins_SB_left[1:] + bins_SB_left[:-1], bins_SB_right[1:] + bins_SB_right[:-1]])
    # counts = np.concatenate([np.histogram(data_samples[:,0], bins=bins_SB_left)[0],np.histogram(data_samples[:,0], bins=bins_SB_right)[0]])
    # plt.step(bin_centers, counts, where='mid', color='black', label="Toy data")
    # plt.plot(current_bin_info["bin_centers"], poly_background(popt, current_bin_info["bin_centers"]), color='blue')
    # plt.savefig(f"tmp.png")
    # exit()

    # bin info for the fits, from the module geometry
    

    # ########## Test: Poisson ##########
    null_x0 = (true_B, 0)
    poisson_t, poisson_info = calc_test_statistic(data_samples, None, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, lambda_fn=fit_function, debug=debug, trial=TRIAL, name="Poisson", mu=MU, one_sr_bin=ONE_SR_BIN)

    # # ########## Test: Cut-and-Count (Approx FPR ~ 50%) ##########
    # data_cut = data_samples[rs > rs.mean()]
    # null_x0 = (true_B * np.mean(rs > rs.mean()), 0)
    # cut_t, cut_info = calc_test_statistic(data_cut, None, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode)

    # # ########## Test: \ell-Weights ##########
    # null_x0 = (true_B * np.mean(ells), estimate_kappa(ells))
    # ell_t, ell_info = calc_test_statistic(data_samples, ells, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode)

    # # ########## Test: r-Weights ##########
    # null_x0 = (true_B * np.mean(rs), estimate_kappa(rs))
    # r_t, r_info = calc_test_statistic(data_samples, rs, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode)

    # # ########## Test: PRL-Style ##########
    # null_x0 = (true_B * np.mean(ells), estimate_kappa(ells))
    # estimated_lambdaB, estimated_lambdaS = poisson_info["alt_lambdaB"], poisson_info["alt_lambdaS"]
    # estimated_mu = estimated_lambdaS / (estimated_lambdaS + estimated_lambdaB)
    
    # if estimated_mu > 1e-3:
    #     prl_ells = ReLU(rs - 1 + estimated_mu + 1e-9) / (estimated_mu + 1e-9)
    #     prl_t, prl_info = calc_test_statistic(data_samples, prl_ells, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, lambda_fn=fit_function)
    # else:
    #     prl_t = poisson_t
    #     prl_info = poisson_info
        

    # Save the non-BDT tests
    out = {TEST_NAMES[0]: poisson_info,
        #    TEST_NAMES[1]: cut_info,
           # TEST_NAMES[2]: ell_info,
           # TEST_NAMES[3]: r_info,
           # TEST_NAMES[4]: prl_info,
           # TEST_NAMES[5]: aux_prl_info,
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
    if debug:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.hist(bdt_rs[sb_mask], bins = 50, histtype = 'stepfilled', color = 'blue', label = "BDT-Weights (SB)", alpha = 0.5)
        plt.hist(bdt_rs[sr_mask], bins = 50, histtype = 'stepfilled', color = 'green', label = "BDT-Weights (SR)", alpha = 0.5)
        plt.xlabel('BDT Score')
        plt.ylabel('Events')
        plt.yscale("log")
        plt.legend()
        plt.savefig(f"trial_{TRIAL}_MU{MU}_bdt_r_weights_hist_prenormalization.png")
        plt.close()
    # template (S=0 background) r weights, the mean of which sets the r normalization
    template_rs = score_to_ratio(bdt_out["template_scores"])
    r_scale = template_mean_scale(template_rs)
    bdt_rs = bdt_rs / r_scale
    template_rs = template_rs / r_scale
    # bdt_rs, clip_cutoff, clip_scale = clip_weights(bdt_rs, return_params=True)
    if debug:
        #histogram the bdt r, ell weights separately in the SB, SR
        plt.figure()
        plt.hist(bdt_rs[sb_mask], bins = 50, histtype = 'stepfilled', color = 'blue', label = "BDT-Weights (SB)", alpha = 0.5)
        plt.hist(bdt_rs[sr_mask], bins = 50, histtype = 'stepfilled', color = 'green', label = "BDT-Weights (SR)", alpha = 0.5)
        plt.xlabel('BDT Score')
        plt.ylabel('Events')
        plt.yscale("log")
        plt.legend()
        plt.savefig(f"trial_{TRIAL}_MU{MU}_bdt_r_weights_hist_postnormalization.png")
        plt.close()


    
    
    # template_rs went through the same normalization as bdt_rs above (clipping is off), so the FPR threshold lives in the space it is applied in
    # template_rs = np.minimum(template_rs / r_scale, clip_cutoff) * clip_scale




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





        #bdt_ells = np.clip(bdt_ells, 0, 2)
        if debug:
                import matplotlib.pyplot as plt
                plt.figure()
                plt.hist(bdt_ells[sb_mask], bins = 100, histtype = 'stepfilled', color = 'blue', label = "BDT-Weights (SB)", alpha = 0.5, density=True)
                plt.hist(bdt_ells[sr_mask], bins = 100, histtype = 'stepfilled', color = 'green', label = "BDT-Weights (SR)", alpha = 0.5, density=True)
                plt.xlabel('BDT Score')
                plt.ylabel('Events')
                plt.legend()
                plt.yscale("log")
                plt.savefig(f"trial_{TRIAL}_MU{MU}_bdt_ell_weights_hist_prenormalization.png")
                plt.close()
        # same ReLU map on the template r weights, whose mean sets the ell normalization
        template_ells = ReLU(template_rs - 1 + estimated_mu + 1e-9) / (estimated_mu + 1e-9)
        ell_scale = template_mean_scale(template_ells)
        bdt_ells = bdt_ells / ell_scale
        # bdt_ells = clip_weights(bdt_ells)
        if debug:
            #histogram the bdt r, ell weights separately in the SB, SR
            plt.figure()
            plt.hist(bdt_ells[sb_mask], bins = 100, histtype = 'stepfilled', color = 'blue', label = "BDT-Weights (SB)", alpha = 0.5, density=True)
            plt.hist(bdt_ells[sr_mask], bins = 100, histtype = 'stepfilled', color = 'green', label = "BDT-Weights (SR)", alpha = 0.5, density=True)
            plt.xlabel('BDT Score')
            plt.ylabel('Events')
            plt.legend()
            plt.yscale("log")
            plt.savefig(f"trial_{TRIAL}_MU{MU}_bdt_ell_weights_hist_postnormalization.png")
            plt.close()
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
        # bdt_ell_t = poisson_t
        # bdt_ell_info = poisson_info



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

    # what the single-trial feature plot needs (test events, their weights, the template weights, labels, SR mask)
    if args.SINGLE_TRIAL_WITH_PLOTS:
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


import pickle

def trial_path(trial):
    return f"{pickles_dir}/trial_B{background_tag}_MU{args.MU}_func{args.FIT_FUNC}_mode{args.MODE}_oversample{args.OVERSAMPLE}_nalpha{args.n_alphas}_testfrac{args.TEST_FRAC}_{trial}.pkl"


# ============================================================
# PART 1: RUN RESULTS
# Run each toy, compute test statistics, save one pickle per trial
# ============================================================

if args.SINGLE_TRIAL_WITH_PLOTS:

    result = run_single_toy(MU, args.TRIAL_START, N_lambdas = n_lambdas, N_kappas = args.n_alphas, kmode = "fixed", skip_bdt = False, fpr_grid = FPR_GRID, debug=args.DEBUG)
    np.savez(args.PLOT_FILE, **result["features"])
    print(f"Saved plot data to {args.PLOT_FILE}")

elif args.STAGE == "run":

    for TRIAL in tqdm(range(args.TRIAL_START, args.TRIAL_STOP), desc="Running toys"):
        result = run_single_toy(MU, TRIAL, N_lambdas = n_lambdas, N_kappas = args.n_alphas, kmode = "fixed", skip_bdt = False, fpr_grid = FPR_GRID, debug=args.DEBUG)
        with open(trial_path(TRIAL), "wb") as f:
            pickle.dump(result, f)


    print(f"Saved {args.TRIAL_STOP - args.TRIAL_START} trial pickles to {plots_dir}/")


# ============================================================
# PART 2: CONSOLIDATE RESULTS
# Load per-trial pickles for TRIAL_START..TRIAL_STOP,
# consolidate across toys, generate plots
# ============================================================

elif args.STAGE == "consolidate":

    results_dict = {}
    n_ell_fallback = 0
    for TRIAL in tqdm(range(args.TRIAL_START, args.TRIAL_STOP), desc="Loading trials"):
        with open(trial_path(TRIAL), "rb") as f:
            result = pickle.load(f)
        # Fix: trials where bdt_ell fell back to bdt_r (same object in pickle) should use Poisson instead
        # bdt_ell_key = TEST_NAMES[8]
        # bdt_r_key = TEST_NAMES[7]
        # if bdt_ell_key in result and bdt_r_key in result and "Poisson" in result:
        #     if result[bdt_ell_key] is result[bdt_r_key]:
        #         poisson_copy = dict(result["Poisson"])
        #         # kappa_per_bin is expected by consolidate_dicts; fill with NaN for fallback trials
        #         ref_kpb = result[bdt_r_key].get("kappa_per_bin")
        #         if ref_kpb is not None:
        #             poisson_copy["kappa_per_bin"] = np.full_like(ref_kpb, np.nan)
        #         result[bdt_ell_key] = poisson_copy
        #         n_ell_fallback += 1
        for key in result:
            results_dict.setdefault(key, []).append(result[key])
    if n_ell_fallback > 0:
        print(f"Fixed {n_ell_fallback} trials where BDT-ell fell back to BDT-r → replaced with Poisson")
    print(f"Loaded {args.TRIAL_STOP - args.TRIAL_START} trials from {plots_dir}/")

    # ROC curves are ragged across toys, so they stay a per-toy list outside consolidate_dicts
    roc_list = results_dict.pop("BDT-ROC", None)

    results_dict_consolidated = {key: consolidate_dicts(results_dict[key]) for key in results_dict}

    current_bin_info = bin_info()

    def reference_sample(n):
        u = (np.arange(n) + 0.5) / n
        return np.concatenate([np.zeros(n), chi2.ppf(u, 1)])

    for test_name in results_dict.keys():

        if not isinstance(results_dict_consolidated[test_name], dict):
            continue

        test_info = results_dict[test_name][0]

        test_t_raw = results_dict_consolidated[test_name]["t"]

        # print the largest 4 test_t_raw values for debugging
        print(f"Debug: Largest 4 test_t_raw values for {test_name}: {np.sort(test_t_raw)[-4:]}")
        # also print out the trials where the largest 4 test_t_raw values came from
        largest_indices = np.argsort(test_t_raw)[-4:]
        print(largest_indices)
        n_bad_t = int(np.sum(~np.isfinite(test_t_raw)))
        test_t = test_t_raw[np.isfinite(test_t_raw)]

        if "alt_seed_used" in results_dict_consolidated[test_name]:
            _seeds = results_dict_consolidated[test_name]["alt_seed_used"]
            _n_total = len(_seeds)
            for _lbl in ["null", "prefit", "random"]:
                _n = int(np.sum(_seeds == _lbl))
                print(f"  alt seed [{_lbl}]: {_n}/{_n_total} ({100*_n/_n_total:.1f}%)")

        safe_test_name = test_name.replace("$", "").replace("\\", "").replace("{", "").replace("}", "")
        string = f"n_trials_{N_TRIALS}_B_{background_tag}_MU_{args.MU}_func_str_{args.FIT_FUNC}_mode_{args.MODE}_oversample_{args.OVERSAMPLE}_nalpha_{args.n_alphas}_testfrac{args.TEST_FRAC}_test_{safe_test_name}"

        # mass histogram
        fig, ax = newplot("full", use_tex=use_tex)
        plt.hist(data_samples[:,0], bins = bins, histtype = 'stepfilled', color = 'gray', label = "Toy data", alpha = 0.5)
        plt.plot(bin_centers, fit_function(test_info["null_lambda_coeffs"], bin_centers), color = 'blue', label = f"Null fit, $\hat{{\lambda}}_B$ = {test_info['null_lambdaB']:.2f}")
        plt.plot(bin_centers, fit_function(test_info["alt_lambda_coeffs"], bin_centers), color = 'red', label = f"Alt fit, $\hat{{\lambda}}_B$ = {test_info['alt_lambdaB']:.2f}, $\hat{{\lambda}}_S$ = {test_info['alt_lambdaS']:.2f}")
        plt.xlabel('Mass [GeV]')
        plt.ylabel('Events')
        plt.legend()
        plt.savefig(f"{plots_dir}/{string}_mass.png")
        plt.close()

        # # pull plot
        # fig, ax = newplot("full", use_tex=use_tex)

        # plt.axhline(0, color='black')
        # plt.axhline(-1, color='grey')
        # plt.axhline(1, color='grey')
        # data_counts, _ = np.histogram(data_samples[:, 0], bins=bins)
        # null_fit = fit_function(poisson_info["null_lambda_coeffs"], bin_centers)
        # pull = (data_counts - null_fit) / np.sqrt(null_fit)
        # pull_err = np.sqrt(data_counts) / np.sqrt(null_fit)
        # plt.errorbar(bin_centers, pull,yerr=pull_err,fmt='o',)
        # plt.xlabel('Mass [GeV]')
        # plt.ylabel('pull')
        # plt.savefig(f"{plots_dir}/{string}_pull")
        # plt.close()

        # total = len(pull)
        # within_1sig = np.sum((pull >= -1) & (pull <= 1))
        # within_2sig = np.sum((pull >= -2) & (pull <= 2))
        # within_3sig = np.sum((pull >= -3) & (pull <= 3))

        # Test Stat
        fig, ax = newplot("full", use_tex=use_tex)
        plt.hist(test_t, bins = 100, histtype = 'stepfilled', color = 'gray', label = test_name, alpha = 0.5, density=True)
        # plt.hist(results_dict_consolidated["BDT-$r$-Weights"]["t"], bins = 30, histtype = 'stepfilled', color = 'blue', label = "BDT-$r$-Weights", alpha = 0.5)
        # plt.hist(results_dict_consolidated["BDT-$\ell$-Weights"]["t"], bins = 30, histtype = 'stepfilled', color = 'red', label = "BDT-$\ell$-Weights", alpha = 0.5)
        x = np.linspace(0, np.max(test_t), 300)
        plt.plot(x, chi2(1).pdf(x)*0.5, label="target")
        plt.axvline(signal**2 / background, color='red', linestyle='--', label=r"$S^2/B$" + f" = {signal**2 / background:.2f}")
        plt.yscale("log")
        plt.legend(title = r"$\mu =$" + f"{true_S / (true_S + true_B):.3f}")
        plt.savefig(f"{plots_dir}/{string}_results.png")
        plt.close()

        # plot the cdf
        fig, ax = newplot("full", use_tex=use_tex)
        t = np.sort(test_t)
        y = np.arange(1, len(t) + 1) / len(t)
        ax.step(t, y, where="post", label=test_name)
        x = np.linspace(0, np.max(test_t), 300)
        plt.plot(x, 0.5+chi2(1).cdf(x)*0.5, label="target")
        #plt.yscale("log")
        plt.legend(title = r"$\mu =$" + f"{true_S / (true_S + true_B):.3f}")
        plt.savefig(f"{plots_dir}/{string}_cdf.png")
        plt.close()

        with open(f"{plots_dir}/{string}.txt", "w") as ofile:
            n_t = len(test_t)
            se_mean = np.std(test_t) / np.sqrt(n_t)
            se_median = np.sqrt(np.pi / 2) * np.std(test_t) / np.sqrt(n_t)
            ofile.write(f"Mean: {np.mean(test_t):.6f} +/- {se_mean:.6f}\n")
            ofile.write(f"Median: {np.median(test_t):.6f} +/- {se_median:.6f}\n")
            ofile.write(f"W1: {wasserstein_distance(test_t, reference_sample(len(test_t)))}\n")
            ofile.write(f"\ncoeffs null: " + ", ".join([str(x) for x in test_info["null_lambda_coeffs"]]))
            ofile.write(f"\ncoeffs alt: " + ", ".join([str(x) for x in test_info["alt_lambda_coeffs"]]))
            ofile.write("\nnull LL: " + str(test_info["null_m2L"]))
            ofile.write("\nalt LL: " + str(test_info["alt_m2L"]))
            ofile.write("\n")
            # ofile.write(f"\nwithin 1sig: {within_1sig/total}")
            # ofile.write(f"\nwithin 2sig: {within_2sig/total}")
            # ofile.write(f"\nwithin 3sig: {within_3sig/total}")
            # ofile.write(f"\ntotal: {total}")
            ofile.write(f"\nn_bad_t: {n_bad_t} / {N_TRIALS}")
            ofile.write(f"\ntest_t: {test_t[:10]}")

        trial_ts = np.array([[i, float(t)] for i, t in enumerate(test_t_raw)])
        np.savetxt(f"{plots_dir}/{string}_trials.txt", trial_ts, fmt=["% d", "%.8e"], header="n_trial t")

    # Save scan-format merged pickle (compatible with scan_plots.ipynb / summary_plots.ipynb)
    scan_data_dir = os.path.join("data", args.MODE, f"B{background_tag}")
    os.makedirs(scan_data_dir, exist_ok=True)
    stem = f"{args.MODE}_mu{args.MU}_kfixed_{args.FIT_FUNC}_bins{args.NUM_BINS_TOTAL}_{args.NUM_BINS_SR}{SUFFIX}_kappa{args.n_alphas}_testfrac{args.TEST_FRAC}"
    merged_path = os.path.join(scan_data_dir, f"results_{stem}.pkl")
    payload = {
        "config": {
            "ntoys": N_TRIALS,
            "n_sr_bins": n_sr_bins,
            "n_bins": n_bins,
            "oversample": OVERSAMPLE,
        },
        "results": results_dict_consolidated,
        "test_names": list(results_dict_consolidated.keys()),
        "roc": roc_list,
    }
    with open(merged_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved scan-format merged pickle to {merged_path}")


        