import os
import numpy as np


# toy models
MODES = ["gaussian", "bump", "rayleigh",]

# separation C values per mode
MODE_CS = {"gaussian": [2.0, 1.0], "bump": [3.0, 2.0], "rayleigh": [1.2, 1.4]}

# added to every seed, change per run
SEED_OFFSET = 730000003

# SR background totals
BACKGROUNDS = [10.0, 100.0, 1000.0, 10000.0]

# signal fraction mu = S/(S+B)
MUS = [0.0] + [float(m) for m in np.logspace(-3, -1 / 3, 9)] 

# toys
NTOYS_NULL = 5000
NTOYS_SIGNAL = 1000

# fit and bin settings
KMODE = "fixed"
N_LAMBDA = 0
N_KAPPA = 0
N_BINS = 501
N_SR_BINS = 5
RRM_NOISE = 0.001 # deprecated
FPR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5] 

# output directories
DATA_ROOT = os.environ.get("SCAN_DATA_ROOT", "data")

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


def shard_sidecar(mode, C, background, mu, shard):

    return os.path.join(shard_dir(mode, background), f"bdt_weights_{stem(mode, mu, C, shard)}.npz")


def merged_pickle(mode, C, background, mu):

    return os.path.join(combo_dir(mode, background), f"results_{stem(mode, mu, C)}.pkl")


def merged_sidecar(mode, C, background, mu):

    return os.path.join(bdt_dir(mode, background), f"bdt_weights_{stem(mode, mu, C)}.npz")


# every (mode, C, background, mu, shard) in the scan
def iter_shards():

    for mode in MODES:
        for C in MODE_CS[mode]:
            for background in BACKGROUNDS:
                for mu in MUS:
                    for shard in range(n_shards(mu)):
                        yield mode, C, background, mu, shard


# every (mode, C, background, mu) configuration
def iter_configs():

    for mode in MODES:
        for C in MODE_CS[mode]:
            for background in BACKGROUNDS:
                for mu in MUS:
                    yield mode, C, background, mu
