# #############################
# ########## IMPORTS ##########
# #############################

import argparse
import os
import pickle

import numpy as np
import tqdm
import xgboost as xgb

from utils.stats import calc_test_statistic, calc_np_test_statistic, estimate_kappa, fpr_threshold, consolidate_dicts, ReLU

from utils.toy_data import background_features, calc_r, generate, generate_IAD_data, calc_ell, default_C

from utils.bdt import bdt_scores, score_to_ratio


n_bins = 500 + 1
n_sr_bins = 101 # should be odd
middle_bin_indices = np.arange(n_bins // 2 - n_sr_bins // 2, n_bins // 2 + n_sr_bins // 2 + 1)

bins = np.linspace(-1, 1, n_bins+1)
bin_centers = 0.5 * (bins[1:] + bins[:-1])

middle_bin_centers = bin_centers[middle_bin_indices]
middle_bin_edges = np.concatenate((bins[middle_bin_indices] , [bins[middle_bin_indices[-1] + 1]] ))


FPR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5]

# Test names in the order run_single_toy fills them
TEST_NAMES = ["Poisson",
              "Cut-and-Count",
              r"$\ell$-Weights",
              r"$r$-Weights",
              "PRL-Style",
              r"PRL-Noisy",
              "BDT-Cut-and-Count",
              r"BDT-$r$-Weights",
              r"BDT-$\ell$-Weights",
              r"NP-$\ell$",
              r"NP-BDT-$\ell$",
]


hyperparams_dict = {
    "n_ensemble": 30,
    "n_estimators": 100,
    "max_depth": 1,
    "learning_rate": 0.1,
    "subsample": 0.7,
    "early_stopping_rounds": 10,
    "min_split_loss": 0,
    "max_delta_step": 0,
    "sampling_method": "uniform",
    "train_frac": 0.45,
    "val_frac": 0.1,
    "test_frac": 0.45,
}

# x grid the per-toy learned BDT weight is logged on
bdt_weight_grid = np.linspace(-5, 5, 201)

# per-toy BDT weight logging, overwritten in main
save_bdt_weights = False
bdt_weight_log = []
bdt_loss_log = []


# ###################################
# ########## MAIN FUNCTION ##########
# ###################################
def main():




    global save_bdt_weights, bdt_weight_log, bdt_loss_log

    # Command-line interface: every test knob is an argument
    parser = argparse.ArgumentParser(description="Run toy pseudoexperiments and save all results.")

    # Model options
    parser.add_argument("--mode", default="gaussian", choices=["gaussian", "bump", "rayleigh"], help="toy model")
    parser.add_argument("--C", type=float, default=None, help="separation parameter C (defaults per mode)")

    # Signal and background options
    parser.add_argument("--mu", type=float, default=None, help="signal fraction S/(S+B); sets the signal to mu*B/(1-mu)")
    parser.add_argument("--background", type=float, default=100.0, help="total background events across the SR")

    # Toy generation options
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--ntoys", type=int, default=1000, help="number of pseudoexperiments")
    parser.add_argument("--rrm-noise", type=float, default=0.001, help="lognormal noise on the weights")

    # Likelihood ratio options
    parser.add_argument("--kmode", default="fixed", choices=["free", "fixed", "profile"], help="pin k=0 (fixed), profile k in the alt only (free), or profile k in both null and alt (profile)")
    parser.add_argument("--n-lambda", type=int, default=5, help="Legendre degree for the lambda polynomial")
    parser.add_argument("--n-kappa", type=int, default=5, help="Legendre degree for the kappa polynomial")

    # BDT options
    parser.add_argument("--skip-bdt", action="store_true", help="skip the BDT tests (run them separately)")
    parser.add_argument("--oversample", type=int, default=5, help="S=0 events per real SR event in BDT training and validation, and the BDT-Cut template size relative to B")
    parser.add_argument("--fpr-grid", default=",".join(f"{f:g}" for f in FPR_GRID), help="comma-separated background efficiencies for the cut-and-count scan")

    # Binning options
    parser.add_argument("--n-bins", type=int, default=501, help="number of mass bins")
    parser.add_argument("--n-sr-bins", type=int, default=101, help="number of signal-region bins (odd)")

    # Output options
    parser.add_argument("--outdir", default="results", help="directory for the output pickle")
    parser.add_argument("--bdt-dir", default=None, help="directory for the BDT weights file (defaults to --outdir)")
    parser.add_argument("--checkpoint-every", type=int, default=100, help="toys between resume checkpoints")

    parser.add_argument("--shard", type=int, default=None, help="shard index, appended to the output filenames")
    parser.add_argument("--test-frac", type=float, default=None, help="test fraction f, the rest split 80/20 into train and val; default train 0.45, val 0.1, test 0.45")

    args = parser.parse_args()


    # test fraction f, the rest 80/20 into train and val
    if args.test_frac is not None:
        hyperparams_dict["test_frac"] = args.test_frac
        hyperparams_dict["train_frac"] = 0.8 * (1 - args.test_frac)
        hyperparams_dict["val_frac"] = 0.2 * (1 - args.test_frac)

    # collect arguments
    C = args.C if args.C is not None else default_C(args.mode)
    fpr_grid = [float(f) for f in args.fpr_grid.split(",") if f.strip()]

    mu = args.mu if args.mu is not None else 0.0
    background = args.background
    signal = mu * background / (1 - mu) if mu > 0 else 0.0

    # Convert SR totals to per-bin rates
    true_S = signal / args.n_sr_bins
    true_B = background / args.n_sr_bins

    # log the per-toy learned BDT weight 
    save_bdt_weights = not args.skip_bdt
    bdt_weight_log = []
    bdt_loss_log = []

    # Global variable fuckery for binning
    global n_bins, n_sr_bins, middle_bin_indices, bins, bin_centers, middle_bin_centers, middle_bin_edges

    n_bins = args.n_bins
    n_sr_bins = args.n_sr_bins
    middle_bin_indices = np.arange(n_bins // 2 - n_sr_bins // 2, n_bins // 2 + n_sr_bins // 2 + 1)

    bins = np.linspace(-1, 1, n_bins+1)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])

    middle_bin_centers = bin_centers[middle_bin_indices]
    middle_bin_edges = np.concatenate((bins[middle_bin_indices] , [bins[middle_bin_indices[-1] + 1]] ))

    # seed the global numpy RNG
    if args.seed is not None:
        np.random.seed(args.seed)


    # config record, also the fingerprint a checkpoint is validated against
    config = {"mode": args.mode, "mu": mu, "signal": signal, "background": args.background, "C": C,
              "ntoys": args.ntoys, "kmode": args.kmode, "rrm_noise": args.rrm_noise,
              "n_lambda": args.n_lambda, "n_kappa": args.n_kappa,
              "n_bins": args.n_bins, "n_sr_bins": args.n_sr_bins, "seed": args.seed,
              "oversample": args.oversample,
              "fpr_grid": fpr_grid, "shard": args.shard, "skip_bdt": args.skip_bdt,
              "hyperparams": dict(hyperparams_dict)}
    fingerprint = repr(sorted((k, repr(v)) for k, v in config.items()))


    # Output directories and filenames
    os.makedirs(args.outdir, exist_ok=True)
    bdt_dir = args.bdt_dir if args.bdt_dir is not None else args.outdir
    os.makedirs(bdt_dir, exist_ok=True)


    # Run the configuration
    print(f"Running {args.ntoys} toys: mode={args.mode}, mu={mu:.4g}, S={signal:g}, B={args.background:g}, C={C}, kmode={args.kmode}, oversample={args.oversample}, skip_bdt={args.skip_bdt}")

    # filenames tag mu, the k-mode, the polynomial degrees, and the shard
    shard_tag = "" if args.shard is None else f"_sh{args.shard}"
    stem = f"{args.mode}_C{C:g}_mu{mu:.4g}_k{args.kmode}_lam{args.n_lambda}_kappa{args.n_kappa}{shard_tag}"
    outpath = os.path.join(args.outdir, f"results_{stem}.pkl")
    ckpt_path = os.path.join(args.outdir, f"results_{stem}.ckpt")

    results = run_toys(args.ntoys, true_S, true_B, C, args.rrm_noise, args.mode, args.n_lambda, args.n_kappa, args.kmode, args.skip_bdt, fpr_grid, checkpoint_path=ckpt_path, fingerprint=fingerprint, checkpoint_every=args.checkpoint_every, oversample=args.oversample)

    payload = {"results": results, "config": config, "test_names": list(results)}

    with open(outpath, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved {outpath}")

    # save the per-toy learned BDT weights and member-0 loss curves
    if save_bdt_weights and bdt_weight_log:
        n_est = hyperparams_dict["n_estimators"]
        def pad_loss(curve):

            out = np.full(n_est, np.nan)
            out[:len(curve)] = curve
            return out
        wpath = os.path.join(bdt_dir, f"bdt_weights_{stem}.npz")
        np.savez(wpath,
                 grid=bdt_weight_grid.astype(np.float32),
                 r_hat=np.array(bdt_weight_log, dtype=np.float32),
                 loss_train=np.array([pad_loss(tr) for tr, va in bdt_loss_log], dtype=np.float32),
                 loss_val=np.array([pad_loss(va) for tr, va in bdt_loss_log], dtype=np.float32))
        print(f"Saved {wpath}")

    # the run is safely on disk, so the resume state is no longer needed
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)


# ###################################
# ########## GENERATE TOYS ##########
# ###################################

# Generate one toy and its weights
def generate_toy(true_S, true_B, true_C = 2, rrm_noise = 0, mode = 'gaussian'):

    # Get the bin info
    current_bin_info = bin_info()

    # Generate samples
    bg_samples, sg_samples, data_samples = generate(current_bin_info, true_B, true_S, C = true_C, mode = mode)
    true_mu = true_S / (true_S + true_B)

    # Get all weight functions of interest
    ells = calc_ell(data_samples[:,1], true_C, mode) * np.exp(rrm_noise * np.random.normal(size = len(data_samples[:,1])))
    rs = calc_r(data_samples[:,1], true_mu, true_C, mode) * np.exp(rrm_noise * np.random.normal(size = len(data_samples[:,1])))

    return data_samples, ells, rs


# S=0 sample in the SR bins only
def generate_sr_background(true_B, true_C, mode, oversample):

    sr_bin_info = {"bin_centers": middle_bin_centers, "middle_bin_indices": np.arange(len(middle_bin_centers))}
    return generate(sr_bin_info, oversample * true_B, 0.0, C=true_C, mode=mode)[0]


# SB mean of a weight, 1 when it is zero or not finite
def sb_mean(weights, sb_mask):

    mean = np.mean(weights[sb_mask]) if np.any(sb_mask) else np.nan
    return mean if np.isfinite(mean) and np.abs(mean) > 1e-12 else 1.0


# train, val, test pieces of one sample, each event assigned by its own coin flip
def split_train_val_test(samples, train_frac, test_frac):

    # global RNG so checkpoints reproduce the split, binomial counts keep the pieces Poisson
    u = np.random.rand(len(samples))
    return samples[u < train_frac], samples[(u >= train_frac) & (u < 1 - test_frac)], samples[u >= 1 - test_frac]


# Test: BDT ell-Weights
def bdt_ell_test(bdt_rs, estimated_mu, sb_mask, data_samples_test, true_B, N_lambdas, N_kappas, kmode, fallback_info):

    # BDT ell-weights
    bdt_ells = np.zeros_like(bdt_rs)
    if estimated_mu > 1e-3:
        bdt_ells = ReLU(bdt_rs - 1 + estimated_mu + 1e-9) / (estimated_mu + 1e-9)
        bdt_ells = bdt_ells / sb_mean(bdt_ells, sb_mask)

    # BDT-r fallback
    if not np.any(bdt_ells > 0):
        return bdt_ells, fallback_info

    # test statistic
    null_x0 = (true_B * hyperparams_dict["test_frac"] * np.mean(bdt_ells), estimate_kappa(bdt_ells))
    return bdt_ells, calc_test_statistic(data_samples_test, bdt_ells, bin_info(), null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)[1]


# Test: Poisson-Test and Poisson-Train+Val
def split_poisson_tests(data_samples, test_index, true_B, N_lambdas, N_kappas, kmode):

    # test split rows and fraction
    test_mask = np.zeros(len(data_samples), dtype=bool)
    test_mask[test_index] = True
    test_frac = hyperparams_dict["test_frac"]

    # Poisson test on each part
    infos = {}
    for name, mask, fraction in [("Poisson-Test", test_mask, test_frac), ("Poisson-Train+Val", ~test_mask, 1 - test_frac)]:
        infos[name] = calc_test_statistic(data_samples[mask], None, bin_info(), (true_B * fraction, 0), N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)[1]
    return infos


# mu-hat of a Poisson test
def poisson_mu(info):
    return info["alt_lambdaS"] / (info["alt_lambdaS"] + info["alt_lambdaB"])

# #########################
# ########## RUN ##########
# #########################


# Generate one toy and run all the tests on it
def run_single_toy(true_S, true_B, true_C = 2, rrm_noise = 0, mode = 'gaussian', N_lambdas = 5, N_kappas = 5, kmode = "fixed", skip_bdt = False, fpr_grid = None, oversample = 5):

    data_samples, ells, rs = generate_toy(true_S, true_B, true_C, rrm_noise, mode)
    return run_tests(data_samples, ells, rs, true_B, N_lambdas, N_kappas, kmode, skip_bdt, fpr_grid, true_S, true_C, mode, oversample)

# Run all the tests on one dataset
def run_tests(data_samples, ells, rs, true_B, N_lambdas = 5, N_kappas = 5, kmode = "free", skip_bdt = True, fpr_grid = None, true_S = None, true_C = None, mode = None, oversample = 5):

    # bin info for the fits, from the module geometry
    current_bin_info = bin_info()

    # ########## Test: Poisson ##########
    null_x0 = (true_B, 0)
    poisson_t, poisson_info = calc_test_statistic(data_samples, None, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)

    # ########## Test: Cut-and-Count (Approx FPR ~ 50%) ##########
    data_cut = data_samples[rs > rs.mean()]
    null_x0 = (true_B * np.mean(rs > rs.mean()), 0)
    cut_t, cut_info = calc_test_statistic(data_cut, None, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)

    # split fractions
    train_frac = hyperparams_dict["train_frac"]
    test_frac = hyperparams_dict["test_frac"]

    # split indices of the toy's SR and SB, same window as run_lhco.py
    sr_mask = (data_samples[:, 0] >= middle_bin_edges[0]) & (data_samples[:, 0] <= middle_bin_edges[-1])
    sr_train_index, sr_val_index, sr_test_index = split_train_val_test(np.flatnonzero(sr_mask), train_frac, test_frac)
    sb_test_index = split_train_val_test(np.flatnonzero(~sr_mask), train_frac, test_frac)[2]

    # test split
    test_index = np.concatenate([sr_test_index, sb_test_index])
    data_samples_test = data_samples[test_index]
    ells_test, rs_test = ells[test_index], rs[test_index]

    # Test: Poisson-Test and Poisson-Train+Val
    split_poisson_infos = split_poisson_tests(data_samples, test_index, true_B, N_lambdas, N_kappas, kmode)

    # ########## Test: \ell-Weights ##########
    null_x0 = (true_B * test_frac * np.mean(ells_test), estimate_kappa(ells_test))
    ell_t, ell_info = calc_test_statistic(data_samples_test, ells_test, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)

    # ########## Test: NP-ell ##########
    np_ell_t, np_ell_info = calc_np_test_statistic(data_samples_test, ells_test, current_bin_info, true_B * test_frac * current_bin_info['n_sr_bins'])

    # ########## Test: r-Weights ##########
    null_x0 = (true_B * test_frac * np.mean(rs_test), estimate_kappa(rs_test))
    r_t, r_info = calc_test_statistic(data_samples_test, rs_test, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)

    # ########## Test: PRL-Style ##########
    null_x0 = (true_B * test_frac * np.mean(ells_test), estimate_kappa(ells_test))
    estimated_lambdaB, estimated_lambdaS = poisson_info["alt_lambdaB"], poisson_info["alt_lambdaS"]
    estimated_mu = estimated_lambdaS / (estimated_lambdaS + estimated_lambdaB)

    if estimated_mu > 1e-3:
        prl_ells = ReLU(rs_test - 1 + estimated_mu + 1e-9) / (estimated_mu + 1e-9)
        prl_t, prl_info = calc_test_statistic(data_samples_test, prl_ells, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)
    else:
        prl_t = poisson_t
        prl_info = poisson_info
        

    
    # non-BDT test results
    out = {TEST_NAMES[0]: poisson_info, **split_poisson_infos,
        #    TEST_NAMES[1]: cut_info,
           TEST_NAMES[2]: ell_info,
           TEST_NAMES[3]: r_info,
           TEST_NAMES[4]: prl_info,
        #    TEST_NAMES[5]: aux_prl_info,
           TEST_NAMES[9]: np_ell_info,
    }

    # stop before the BDT tests when they are run separately
    if skip_bdt:
        return out


    # ################################
    # ########### BDT Tests ##########
    # ################################

    fpr_grid = FPR_GRID if fpr_grid is None else fpr_grid

    # independent S=0 template in the SR for the FPR thresholds
    X_template = generate_sr_background(true_B, true_C, mode, oversample)[:, 1:]

    # SR training and validation events from the split indices
    SR_train = data_samples[sr_train_index]
    SR_val = data_samples[sr_val_index]

    # S=0 class, exactly oversample times the real SR events of each piece
    bkg_train = background_features(oversample * len(SR_train), true_C, mode).reshape(-1, 1)
    bkg_val = background_features(oversample * len(SR_val), true_C, mode).reshape(-1, 1)

    # SR data against the S=0 class, mass column dropped
    X_train = np.concatenate([SR_train[:, 1:], bkg_train])
    Y_train = np.concatenate([np.ones(len(SR_train)), np.zeros(len(bkg_train))]).reshape(-1, 1)
    X_val = np.concatenate([SR_val[:, 1:], bkg_val])
    Y_val = np.concatenate([np.ones(len(SR_val)), np.zeros(len(bkg_val))]).reshape(-1, 1)

    # BDT scores on the test split, the template, and the weight grid when logging
    X_grid = bdt_weight_grid.reshape(-1, 1) if save_bdt_weights else None
    bdt_seed = np.random.randint(1000000)
    if len(SR_train) > 0 and len(SR_val) > 0 and len(bkg_train) > 0:
        bdt_out = bdt_scores(X_train, Y_train, X_val, Y_val, data_samples_test[:, 1:], hyperparams_dict, X_template=X_template, X_grid=X_grid, return_history=True, seed=bdt_seed, loss_plot_path=None)
    else:
        bdt_out = {"scores": np.full(len(data_samples_test), 0.5), "template_scores": np.full(len(X_template), 0.5), "grid_scores": np.full(len(bdt_weight_grid), 0.5), "histories": {0: {"train": [[]], "val": [[]]}}}

    # scores to density ratios, rescaled so the test split's SB mean r is 1
    sb_mask = (data_samples_test[:, 0] < middle_bin_edges[0]) | (data_samples_test[:, 0] > middle_bin_edges[-1])
    bdt_rs = score_to_ratio(bdt_out["scores"])
    sb_scale = sb_mean(bdt_rs, sb_mask)
    bdt_rs = bdt_rs / sb_scale
    template_rs = score_to_ratio(bdt_out["template_scores"]) / sb_scale

    # log the learned weight on the grid and the loss curves of fold 0, member 0
    if save_bdt_weights:
        bdt_weight_log.append(score_to_ratio(bdt_out["grid_scores"]) / sb_scale)
        bdt_loss_log.append((bdt_out["histories"][0]["train"][0], bdt_out["histories"][0]["val"][0]))

    # Test: BDT r-Weights
    null_x0 = (true_B * test_frac * np.mean(bdt_rs), estimate_kappa(bdt_rs))
    bdt_r_t, bdt_r_info = calc_test_statistic(data_samples_test, bdt_rs, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)

    # Test: BDT ell-Weights
    bdt_ells, bdt_ell_info = bdt_ell_test(bdt_rs, poisson_mu(split_poisson_infos["Poisson-Train+Val"]), sb_mask, data_samples_test, true_B, N_lambdas, N_kappas, kmode, bdt_r_info)

    # Test: BDT ell-Weights, each Poisson mu-hat
    for name, info in split_poisson_infos.items():
        out[r"BDT-$\ell$-Weights (" + name + ")"] = bdt_ell_test(bdt_rs, poisson_mu(info), sb_mask, data_samples_test, true_B, N_lambdas, N_kappas, kmode, bdt_r_info)[1]


    out[TEST_NAMES[7]] = bdt_r_info
    out[TEST_NAMES[8]] = bdt_ell_info

    # ########## Test: NP-BDT-ell ##########
    np_bdt_ell_t, np_bdt_ell_info = calc_np_test_statistic(data_samples_test, bdt_ells, current_bin_info, true_B * test_frac * current_bin_info['n_sr_bins'])
    np_bdt_ell_info["estimated_mu"] = poisson_mu(split_poisson_infos["Poisson-Train+Val"])
    out[TEST_NAMES[10]] = np_bdt_ell_info

    # FPR-scanned cut on the BDT score, thresholds from the S=0 template
    for fpr in fpr_grid:

        threshold = fpr_threshold(template_rs, fpr)
        keep = bdt_rs > threshold
        null_x0 = (true_B * test_frac * np.mean(keep), 0)
        fpr_t, fpr_info = calc_test_statistic(data_samples_test[keep], None, current_bin_info, null_x0, N_lambda=N_lambdas, N_kappa=N_kappas, kmode=kmode, pin_kappa=True, one_sr_bin=False)

        # in-sample template efficiency (validates the threshold) and the data efficiency
        fpr_info["fpr_nominal"] = fpr
        fpr_info["fpr_realized"] = float(np.mean(template_rs > threshold))
        fpr_info["n_selected"] = int(keep.sum())
        fpr_info["n_total"] = int(len(bdt_rs))
        out[f"BDT-Cut-FPR{fpr:g}"] = fpr_info

    return out



# Function to loop over the above thing and format nicely
def run_toys(N_toys, true_S, true_B, true_C = 2, rrm_noise = 0, mode = 'gaussian', N_lambdas = 0, N_kappas = 0, kmode = "fixed", skip_bdt = False, fpr_grid = None, checkpoint_path = None, fingerprint = None, checkpoint_every = 100, oversample = 5):

    global bdt_weight_log, bdt_loss_log

    # drop the BDT tests when they are run separately
    fpr_grid = FPR_GRID if fpr_grid is None else fpr_grid
    active_names = TEST_NAMES[:6] if skip_bdt else all_test_names(fpr_grid)

    results_dict = {}
    start_toy = 0

    # resume mid-run from the checkpoint's RNG state
    if checkpoint_path is not None:
        payload = load_checkpoint(checkpoint_path, fingerprint)
        if payload is not None:
            results_dict = payload["results_dict"]
            start_toy = payload["toys_done"]
            np.random.set_state(payload["rng_state"])
            bdt_weight_log[:] = payload["bdt_weight_log"]
            bdt_loss_log[:] = payload["bdt_loss_log"]
            print(f"resuming from {checkpoint_path} at toy {start_toy}/{N_toys}")

    for toy in tqdm.tqdm(range(start_toy, N_toys), initial=start_toy, total=N_toys):

        r = run_single_toy(true_S, true_B, true_C, rrm_noise, mode, N_lambdas, N_kappas, kmode, skip_bdt, fpr_grid, oversample)

        for key in r:
            results_dict.setdefault(key, []).append(r[key])

        # checkpoint on a fixed cadence, so a kill costs at most checkpoint_every toys
        if checkpoint_path is not None and (toy + 1) % checkpoint_every == 0 and (toy + 1) < N_toys:
            save_checkpoint(checkpoint_path, fingerprint, toy + 1, results_dict)

    # Consolodate dictionaries to format results
    results_dict_consolidated = {key : consolidate_dicts(results_dict[key]) for key in results_dict}
    return results_dict_consolidated


# ##############################
# ########## BINNING ###########
# ##############################
def bin_info():

    return {'n_bins': n_bins, 'n_sr_bins': n_sr_bins, 'bins': bins, 'bin_centers': bin_centers, 'middle_bin_indices': middle_bin_indices, 'middle_bin_centers': middle_bin_centers, 'middle_bin_edges': middle_bin_edges}


# ####################################################
# ########## SAVING AND LOADING CHECKPOINTS ##########
# ####################################################

def save_checkpoint(path, fingerprint, toys_done, results_dict):

    payload = {"fingerprint": fingerprint,
               "toys_done": toys_done,
               "results_dict": results_dict,
               "rng_state": np.random.get_state(),
               "bdt_weight_log": bdt_weight_log,
               "bdt_loss_log": bdt_loss_log,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


# load a checkpoint, or None when it is missing, unreadable, or from a different config
def load_checkpoint(path, fingerprint):

    if not os.path.exists(path):
        return None

    try:
        with open(path, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return None

    if payload.get("fingerprint") != fingerprint:
        return None

    return payload


# ######################################
# ########## HELPER FUNCTIONS ##########
# ######################################

# pickle key for one FPR member
def fpr_test_name(fpr):

    return f"BDT-Cut-FPR{fpr:g}"


def all_test_names(fpr_grid=None):

    fpr_grid = FPR_GRID if fpr_grid is None else fpr_grid
    return TEST_NAMES + [fpr_test_name(fpr) for fpr in fpr_grid]


if __name__ == "__main__":
    main()