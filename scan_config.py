import os
import numpy as np


# toy models
MODES = ["gaussian", "bump", "rayleigh",]

# separation C values per mode, veryhighC last so the existing seeds keep their index
MODE_CS = {"gaussian": [2.0, 1.0, 2.2], "bump": [3.0, 2.0, 4.0], "rayleigh": [1.2, 1.4, 1.41]}

# C values that get scanned, veryhighC only; the others stay in MODE_CS for the seed index
SCAN_CS = {"gaussian": [2.2], "bump": [4.0], "rayleigh": [1.41]}

# added to every seed, change per run
SEED_OFFSET = 760000000

# SR background totals
BACKGROUNDS = [10.0, 100.0, 1000.0, 10000.0]

# signal fraction mu = S/(S+B)
MUS = [0.0] + [float(m) for m in np.logspace(-3, -1 / 3, 9)] 

# toys, production run
NTOYS_NULL = 5000
NTOYS_SIGNAL = 500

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


# ##############################################
# ########## CPU AND COMPUTE SETTINGS ##########
# ##############################################

# toys for one mu point
def ntoys_for(mu):

    return NTOYS_NULL if mu == 0.0 else NTOYS_SIGNAL


# index of a mu value, matched by value rather than identity
def mu_index(mu):

    return int(np.argmin(np.abs(np.asarray(MUS) - mu)))


# filename stem with the C tag, matching what run_toys.main builds
def stem(mode, mu, C, shard=None):

    poly_tag = f"lam{N_LAMBDA}_kappa{N_KAPPA}"
    shard_tag = "" if shard is None else f"_sh{shard}"
    return f"{mode}_C{C:g}_mu{mu:.4g}_k{KMODE}_{poly_tag}{shard_tag}"
