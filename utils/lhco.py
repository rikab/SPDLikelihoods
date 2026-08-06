import numpy as np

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
    seed=42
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


    S = mu * B / (1.0 - mu)

    np.random.seed(seed)

    B_instantiation_SR = np.random.poisson(B)
    S_instantiation_SR = np.random.poisson(S)
    stats_dict["B_instantiation_SR"] = B_instantiation_SR
    stats_dict["S_instantiation_SR"] = S_instantiation_SR
   
    print(f"Actual mu: {S_instantiation_SR / (S_instantiation_SR + B_instantiation_SR)} (target: {mu}) in SR")
    stats_dict["actual_mu"] = S_instantiation_SR / (S_instantiation_SR + B_instantiation_SR)

    B_instantiation_SB = int((B_instantiation_SR / B_pool_SR) * B_pool_SB)
    S_instantiation_SB = int((S_instantiation_SR / S_pool_SR) * S_pool_SB)
    stats_dict["B_instantiation_SB"] = B_instantiation_SB
    stats_dict["S_instantiation_SB"] = S_instantiation_SB

    
    bkg_samples_SR_indices = np.random.choice(bkg_pool[SR_mask_bkg].shape[0], size=B_instantiation_SR, replace=False)
    bkg_samples_SR = bkg_pool.loc[SR_mask_bkg].iloc[bkg_samples_SR_indices]
    bkg_samples_SB_indices = np.random.choice(bkg_pool[SB_mask_bkg].shape[0], size=B_instantiation_SB, replace=False)
    bkg_samples_SB = bkg_pool.loc[SB_mask_bkg].iloc[bkg_samples_SB_indices]

    oversampled_IAD_dict = {}

    for o in oversample_values:
        extra_bkg_samples_SR_indices = np.random.choice(extra_bkg_pool[SR_mask_extra_bkg].shape[0], size=o*B_instantiation_SR, replace=False)
        extra_bkg_samples_SR = extra_bkg_pool.loc[SR_mask_extra_bkg].iloc[extra_bkg_samples_SR_indices]
        oversampled_IAD_dict[o] = extra_bkg_samples_SR
    
    sig_samples_SR_indices = np.random.choice(sig_pool[SR_mask_sig].shape[0], size=S_instantiation_SR, replace=False)
    sig_samples_SR = sig_pool.loc[SR_mask_sig].iloc[sig_samples_SR_indices]
    sig_samples_SB_indices = np.random.choice(sig_pool[SB_mask_sig].shape[0], size=S_instantiation_SB, replace=False)
    sig_samples_SB = sig_pool.loc[SB_mask_sig].iloc[sig_samples_SB_indices]

    return bkg_samples_SR, bkg_samples_SB, sig_samples_SR, sig_samples_SB, oversampled_IAD_dict, stats_dict

        
