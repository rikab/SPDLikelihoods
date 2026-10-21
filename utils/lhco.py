import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import yaml
with open("configs.yaml", "r") as f:
    configs = yaml.safe_load(f)

def get_data_instantiations(
    mu, 
    B, 
    bkg_pool, 
    extra_bkg_pool,
    sig_pool, 
    SR_LOW=3300, 
    SR_HIGH=3700, 
    SB_LOW=2900, 
    SB_HIGH=4100,
    oversample_values=[1],
    seed=42,
    fixed_bkg=False, # if True, use the entire set of bkg events
    replace=False,
    S_pool_SR_full=None, # SR signal pool size before removing the standard test set; keeps the SB/SR signal ratio unchanged,
    verbose=False
):

    """
    mu = S / (S + B), in the SR
    """

    stats_dict = {}

    # split the pools into SR and SB
    SB_mask_bkg = ((bkg_pool["mjj"] >= SB_LOW) & (bkg_pool["mjj"] < SR_LOW)) | ((bkg_pool["mjj"] > SR_HIGH) & (bkg_pool["mjj"] <= SB_HIGH))
    SR_mask_bkg = (bkg_pool["mjj"] > SR_LOW) & (bkg_pool["mjj"] < SR_HIGH)

    SR_mask_extra_bkg = (extra_bkg_pool["mjj"] >= SR_LOW) & (extra_bkg_pool["mjj"] <= SR_HIGH)
    
    SB_mask_sig = ((sig_pool["mjj"] >= SB_LOW) & (sig_pool["mjj"] < SR_LOW)) | ((sig_pool["mjj"] > SR_HIGH) & (sig_pool["mjj"] <= SB_HIGH))
    SR_mask_sig = (sig_pool["mjj"] > SR_LOW) & (sig_pool["mjj"] < SR_HIGH)

    B_pool_SB = bkg_pool[SB_mask_bkg].shape[0]
    B_pool_SR = bkg_pool[SR_mask_bkg].shape[0]

    S_pool_SB = sig_pool[SB_mask_sig].shape[0]
    S_pool_SR = sig_pool[SR_mask_sig].shape[0]

    np.random.seed(seed)

    if not fixed_bkg:
        B_instantiation_SR = np.random.poisson(B)
    else: 
        B_instantiation_SR = B

    S = mu * B / (1.0 - mu)

        
     
        
    S_instantiation_SR = np.random.poisson(S)
    if verbose:
        print(f"Instantiated {B_instantiation_SR} bkg events and {S_instantiation_SR} sig events in SR (target mu = {mu})")
    stats_dict["B_instantiation_SR"] = B_instantiation_SR
    stats_dict["S_instantiation_SR"] = S_instantiation_SR
   
    #print(f"Actual mu: {S_instantiation_SR / (S_instantiation_SR + B_instantiation_SR)} (target: {mu}) in SR")
    stats_dict["actual_mu"] = S_instantiation_SR / (S_instantiation_SR + B_instantiation_SR)

    B_instantiation_SB = int((B_instantiation_SR / B_pool_SR) * B_pool_SB)
    S_SR_ref = S_pool_SR if S_pool_SR_full is None else S_pool_SR_full
    S_instantiation_SB = int((S_instantiation_SR / S_SR_ref) * S_pool_SB)
    stats_dict["B_instantiation_SB"] = B_instantiation_SB
    stats_dict["S_instantiation_SB"] = S_instantiation_SB

    if verbose:
        print(f"Instantiated {B_instantiation_SB} bkg events and {S_instantiation_SB} sig events in SB (target mu = {mu})")

    
    bkg_samples_SR_indices = np.random.choice(bkg_pool[SR_mask_bkg].shape[0], size=B_instantiation_SR, replace=replace)
    bkg_samples_SR = bkg_pool.loc[SR_mask_bkg].iloc[bkg_samples_SR_indices]
    bkg_samples_SB_indices = np.random.choice(bkg_pool[SB_mask_bkg].shape[0], size=B_instantiation_SB, replace=replace)
    bkg_samples_SB = bkg_pool.loc[SB_mask_bkg].iloc[bkg_samples_SB_indices]

    oversampled_IAD_dict = {}

    for o in oversample_values:
        extra_bkg_samples_SR_indices = np.random.choice(extra_bkg_pool[SR_mask_extra_bkg].shape[0], size=o*B_instantiation_SR, replace=replace)
        extra_bkg_samples_SR = extra_bkg_pool.loc[SR_mask_extra_bkg].iloc[extra_bkg_samples_SR_indices]
        oversampled_IAD_dict[o] = extra_bkg_samples_SR
    
    sig_samples_SR_indices = np.random.choice(sig_pool[SR_mask_sig].shape[0], size=S_instantiation_SR, replace=replace)
    sig_samples_SR = sig_pool.loc[SR_mask_sig].iloc[sig_samples_SR_indices]
    sig_samples_SB_indices = np.random.choice(sig_pool[SB_mask_sig].shape[0], size=S_instantiation_SB, replace=replace)
    sig_samples_SB = sig_pool.loc[SB_mask_sig].iloc[sig_samples_SB_indices]

    return bkg_samples_SR, bkg_samples_SB, sig_samples_SR, sig_samples_SB, oversampled_IAD_dict, stats_dict

        



def pull_SR_data(MU, TRIAL, BACKGROUND):

    tmp = configs["PATH_TO_PSEUDOEXPERIMENTS_OUTPUT"]
    PATH_TO_DATA = f"{tmp}/B_{BACKGROUND}/mu_{MU}/trial_{TRIAL}/"
    #PATH_TO_DATA = f"/pscratch/sd/r/rmastand/dimuonAD/lhco_studies/data_toy/B_{BACKGROUND}/trial_{TRIAL}/"
    SR_bkg = np.load(f"{PATH_TO_DATA}/bkg_samples_SR.npy")
    SR_sig = np.load(f"{PATH_TO_DATA}/sig_samples_SR.npy")
    SR_data = np.concatenate([SR_bkg, SR_sig])
    # move the mass feature to the beginning
    SR_data = np.concatenate([SR_data[:,-1].reshape(-1,1), SR_data[:,0:-1]], axis=1)

    return SR_data


def pull_total_data(MU, TRIAL, BACKGROUND):
    tmp = configs["PATH_TO_PSEUDOEXPERIMENTS_OUTPUT"]
    PATH_TO_DATA = f"{tmp}/B_{BACKGROUND}/mu_{MU}/trial_{TRIAL}/"
    #PATH_TO_DATA = f"/pscratch/sd/r/rmastand/dimuonAD/lhco_studies/data_toy/B_{BACKGROUND}/trial_{TRIAL}/"
    SR_bkg = np.load(f"{PATH_TO_DATA}/bkg_samples_SR.npy")
    SR_sig = np.load(f"{PATH_TO_DATA}/sig_samples_SR.npy")
    SB_bkg = np.load(f"{PATH_TO_DATA}/bkg_samples_SB.npy")
    SB_sig = np.load(f"{PATH_TO_DATA}/sig_samples_SB.npy")

    SR_data = np.concatenate([SR_bkg, SR_sig])
    SB_data = np.concatenate([SB_bkg, SB_sig])

    # train feature scalers
    std_scaler = StandardScaler()
    mm_scaler = MinMaxScaler(feature_range=(-1,1))
    
    SB_data[:,:-1] = std_scaler.fit_transform(SB_data[:,:-1])
    SR_data[:,:-1] = std_scaler.transform(SR_data[:,:-1])

    SB_data[:,-1] = mm_scaler.fit_transform(SB_data[:,-1].reshape(-1,1)).reshape(-1,)
    SR_data[:,-1] = mm_scaler.transform(SR_data[:,-1].reshape(-1,1)).reshape(-1,)



    data = np.concatenate([SB_data, SR_data])
    # move the mass feature to the beginning
    data = np.concatenate([data[:,-1].reshape(-1,1), data[:,0:-1]], axis=1)
    return data, std_scaler, mm_scaler

# 1 for signal, 0 for background, in the row order of pull_total_data
def pull_total_labels(MU, TRIAL, BACKGROUND):
    tmp = configs["PATH_TO_PSEUDOEXPERIMENTS_OUTPUT"]
    PATH_TO_DATA = f"{tmp}/B_{BACKGROUND}/mu_{MU}/trial_{TRIAL}/"

    # SB (bkg, sig) then SR (bkg, sig), as concatenated there
    counts = [len(np.load(f"{PATH_TO_DATA}/{name}.npy", mmap_mode="r")) for name in ["bkg_samples_SB", "sig_samples_SB", "bkg_samples_SR", "sig_samples_SR"]]
    return np.concatenate([np.full(n, flag) for n, flag in zip(counts, [0, 1, 0, 1])])

def pull_standard_test_set():
    """Standard test set (never trained/validated on): raw features in features_to_plot order (mass last), and labels (1 = signal, 0 = background)."""
    sts = np.load(f"{configs['PATH_TO_STANDARD_TEST_SET']}/standard_test_set.npz")
    return sts["features"], sts["labels"]

def generate_IAD_data(MU, TRIAL, BACKGROUND, oversample, mode, std_scaler, mm_scaler):

    tmp = configs["PATH_TO_PSEUDOEXPERIMENTS_OUTPUT"]
    PATH_TO_DATA = f"{tmp}/B_{BACKGROUND}/mu_{MU}/trial_{TRIAL}/"
    #PATH_TO_DATA = f"/pscratch/sd/r/rmastand/dimuonAD/lhco_studies/data_toy/B_{BACKGROUND}/trial_{TRIAL}/"

    SR_data = pull_SR_data(MU, TRIAL, BACKGROUND)

    if mode == "iad":
        bkg_samples = np.load(f"{PATH_TO_DATA}/bkg_IAD_oversample_{oversample}.npy")
    elif mode == "cathode":
        bkg_samples = []
        for seed in range(5):
            bkg_samples.append(np.load(f"{PATH_TO_DATA}/seed{seed}/SR_samples_{oversample}.npy"))
        bkg_samples = np.concatenate(bkg_samples)
        
    bkg_samples = np.concatenate([bkg_samples[:,-1].reshape(-1,1), bkg_samples[:,0:-1]], axis=1)

    bkg_samples[:,1:] = std_scaler.transform(bkg_samples[:,1:])
    SR_data[:,1:] = std_scaler.transform(SR_data[:,1:])
    bkg_samples[:,0] = mm_scaler.transform(bkg_samples[:,0].reshape(-1,1)).reshape(-1,)
    SR_data[:,0] = mm_scaler.transform(SR_data[:,0].reshape(-1,1)).reshape(-1,)

    #print(f"Data has shape {SR_data.shape}, bkg samples have shape {bkg_samples.shape} (oversampling factor {oversample})")

    #SR_data_train, SR_data_val = train_test_split(SR_data, test_size = 0.8)
    #bkg_samples_train, bkg_samples_val = train_test_split(bkg_samples, test_size = 0.8)
    
    # stacked features, labels, and oversample-corrected weights
    # X_train = np.vstack([bkg_samples_train[:, 1:], SR_data_train[:, 1:]])
    # Y_train = np.concatenate([np.zeros(len(bkg_samples_train)), np.ones(len(SR_data_train))])
    # w_train = np.concatenate([np.full(len(bkg_samples_train), 1.0 / oversample), np.ones(len(SR_data_train))])

    # X_val = np.vstack([bkg_samples_val[:, 1:], SR_data_val[:, 1:]])
    # Y_val = np.concatenate([np.zeros(len(bkg_samples_val)), np.ones(len(SR_data_val))])
    # w_val = np.concatenate([np.full(len(bkg_samples_val), 1.0 / oversample), np.ones(len(SR_data_val))])

    # held-out S=0 template features, scored downstream to calibrate the FPR cut thresholds
    #X_template = bkg_samples_val[:, 1:]

    return SR_data, bkg_samples
