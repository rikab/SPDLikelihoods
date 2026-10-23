import json
import os
import numpy as np


# toy models
MODES = ["gaussian", "bump", "rayleigh",]

# separation C values per mode, veryhighC last so the existing seeds keep their index
MODE_CS = {"gaussian": [2.0, 1.0, 2.2], "bump": [3.0, 2.0, 4.0], "rayleigh": [1.2, 1.4, 1.41]}

# C values that get scanned, highC and veryhighC; lowC stays in MODE_CS for the seed index
SCAN_CS = {"gaussian": [2.0, 2.2], "bump": [3.0, 4.0], "rayleigh": [1.4, 1.41]}

# added to every seed, change per run
SEED_OFFSET = 730000003

# SR background totals
BACKGROUNDS = [10.0, 100.0, 1000.0, 10000.0]

# signal fraction mu = S/(S+B)
MUS = [0.0] + [float(m) for m in np.logspace(-3, -1 / 3, 9)] 

# toys, first pass of the highC and veryhighC runs
NTOYS_NULL = 1000
NTOYS_SIGNAL = 200

# fit and bin settings
KMODE = "fixed"
N_LAMBDA = 0
N_KAPPA = 0
N_BINS = 501
N_SR_BINS = 5
RRM_NOISE = 0.001 # deprecated
FPR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5] 

# test fraction of this run
SPLITS = ["0.45", "0.75", "0.9", "optimal"]
SPLIT = os.environ.get("SCAN_SPLIT", "0.45")

# one data root per test fraction, under this rerun's directory
SCAN_ROOT = "data_oct2026"
SPLIT_ROOT = {split: os.path.join(SCAN_ROOT, f"f{split}") for split in SPLITS}
DATA_ROOT = os.environ.get("SCAN_DATA_ROOT", SPLIT_ROOT[SPLIT])

# fitted constant and optimal test fractions, written by fit_test_fraction.py
OPTIMAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), SCAN_ROOT, "optimal_test_fraction.json")

# toys per job
SHARD_TOYS = 500


# ##############################################
# ########## CPU AND COMPUTE SETTINGS ##########
# ##############################################

# toys for one mu point
def ntoys_for(mu):

    return NTOYS_NULL if mu == 0.0 else NTOYS_SIGNAL


# number of shards one mu point is split into
def n_shards(mu):

    return int(np.ceil(ntoys_for(mu) / SHARD_TOYS))


# toys in a given shard, so an uneven split still sums to the total
def shard_ntoys(mu, shard):

    total = ntoys_for(mu)
    return min(SHARD_TOYS, total - shard * SHARD_TOYS)


# deterministic and collision-free across the whole grid
def seed_for(mode, C, background, mu, shard):

    return SEED_OFFSET + 1000000 + 10000000 * MODE_CS[mode].index(C) + 100000 * MODES.index(mode) + 10000 * BACKGROUNDS.index(background) + 100 * mu_index(mu) + shard


# test fraction of one job, None keeps run_toys' default split
def test_frac_for(mode, C, background):

    # 0.45 keeps run_toys' default 0.45 / 0.1 / 0.45 split
    if SPLIT == "0.45":
        return None
    if SPLIT != "optimal":
        return float(SPLIT)

    # per-B optimal fraction from the saved fit
    with open(OPTIMAL_FILE) as f:
        table = json.load(f)
    return table[f"{mode}_C{C:g}"]["test_frac"][f"{background:g}"]


# index of a mu value, matched by value rather than identity
def mu_index(mu):

    return int(np.argmin(np.abs(np.asarray(MUS) - mu)))


# directory holding one (mode, background) combination
def combo_dir(mode, background):

    return os.path.join(DATA_ROOT, mode, f"B{background:g}")


def shard_dir(mode, background):

    return os.path.join(combo_dir(mode, background), "shards")


def bdt_dir(mode, background):

    return os.path.join(combo_dir(mode, background), "bdt")


def log_dir(mode, background):

    return os.path.join(shard_dir(mode, background), "logs")


# filename stem with the C tag, matching what run_toys.main builds
def stem(mode, mu, C, shard=None):

    poly_tag = f"lam{N_LAMBDA}_kappa{N_KAPPA}"
    shard_tag = "" if shard is None else f"_sh{shard}"
    return f"{mode}_C{C:g}_mu{mu:.4g}_k{KMODE}_{poly_tag}{shard_tag}"


def shard_pickle(mode, C, background, mu, shard):

    return os.path.join(shard_dir(mode, background), f"results_{stem(mode, mu, C, shard)}.pkl")


def shard_checkpoint(mode, C, background, mu, shard):

    return os.path.join(shard_dir(mode, background), f"results_{stem(mode, mu, C, shard)}.ckpt")


# BDT weights file of one shard
def shard_bdt_weights(mode, C, background, mu, shard):

    return os.path.join(shard_dir(mode, background), f"bdt_weights_{stem(mode, mu, C, shard)}.npz")


# merged results pickle
def merged_pickle(mode, C, background, mu):

    return os.path.join(combo_dir(mode, background), f"results_{stem(mode, mu, C)}.pkl")


# merged BDT weights file
def merged_bdt_weights(mode, C, background, mu):

    return os.path.join(bdt_dir(mode, background), f"bdt_weights_{stem(mode, mu, C)}.npz")


# every (mode, C, background, mu, shard) in the scan
def iter_shards():

    for mode in MODES:
        for C in SCAN_CS[mode]:
            for background in BACKGROUNDS:
                for mu in MUS:
                    for shard in range(n_shards(mu)):
                        yield mode, C, background, mu, shard


# every (mode, C, background, mu) configuration
def iter_configs():

    for mode in MODES:
        for C in SCAN_CS[mode]:
            for background in BACKGROUNDS:
                for mu in MUS:
                    yield mode, C, background, mu
