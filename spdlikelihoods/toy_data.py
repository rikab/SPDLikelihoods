import numpy as np
from scipy.stats import norm, truncnorm



# exactly n feature values from the toy's background law
def background_features(n, C, mode):

    if mode == "gaussian":
        return np.random.normal(-C / 2, 1, n)
    if mode == "rayleigh":
        return np.random.rayleigh(1, n)
    if mode == "bump":
        return np.random.exponential(1, n)

    # binary toy, -1 and +1 with equal odds
    r = np.random.rand(n)
    return (r < 0.5).astype(float) * -1 + (r >= 0.5).astype(float) * 1


# generate a toy dataset with Poisson counts per mass bin
def generate(bin_info, B, S, C = 2, mode = 'binary'):

    bg_samples = []

    # Unpack bin info
    bin_centers = bin_info['bin_centers']
    middle_bin_indices = bin_info['middle_bin_indices']

    # Poisson count per mass bin, then that many background draws
    for i in range(bin_centers.shape[0]):
        n_bkg = np.random.poisson(B)
        xs = background_features(n_bkg, C, mode)
        mass = bin_centers[i] * np.ones_like(xs)

        bg_samples.append(np.vstack([mass, xs]).T)
    bg_samples = np.vstack(bg_samples)

    # signal draws in middle bins
    sg_samples = []
    for i in range(middle_bin_indices.shape[0]):
        bin_idx = middle_bin_indices[i]
        n_sig = np.random.poisson(S)
        if mode == 'gaussian':
            xs = np.random.normal(+C/2, 1, n_sig)
        elif mode == "rayleigh":
            xs = np.random.rayleigh(C, n_sig)
        elif mode == "bump":
            xs = truncnorm.rvs(-C, np.inf, loc=C, size=n_sig)
        else:
            r = np.random.rand(n_sig)
            xs = (r < 1/(C + 1)).astype(float) * -1 + (r >= 1/(C + 1)).astype(float) * 1
        mass = bin_centers[bin_idx] * np.ones_like(xs)
        sg_samples.append(np.vstack([mass, xs]).T)

    sg_samples = np.vstack(sg_samples)

    return bg_samples, sg_samples, np.vstack([bg_samples, sg_samples])

# SR window cut on the mass column
def sr_window(samples, bin_info):

    # SR edges from the bin geometry
    bins = bin_info['bins']
    middle_bin_indices = bin_info['middle_bin_indices']
    sr_lo = bins[middle_bin_indices[0]]
    sr_hi = bins[middle_bin_indices[-1] + 1]

    m = samples[:, 0]
    return samples[(m >= sr_lo) & (m < sr_hi)]


# CATHODE datasets for the BDT: SR data (with signal) vs an oversampled S=0 template, train and val
def generate_IAD_data(true_S, true_B, bin_info, C = 2, mode = 'binary', oversample = 5):

    # strip the seed so the four draws are independent
    cathode_bin_info = {k: v for k, v in bin_info.items() if k != 'random_seed'}

    # fresh frozen-classifier samples: SR data and a separate S=0 template
    data_cathode_train = generate(cathode_bin_info, true_B, true_S, C=C, mode=mode)[2]
    bg0_cathode_train = generate(cathode_bin_info, oversample * true_B, 0.0, C=C, mode=mode)[0]
    data_cathode_val = generate(cathode_bin_info, true_B, true_S, C=C, mode=mode)[2]
    bg0_cathode_val = generate(cathode_bin_info, oversample * true_B, 0.0, C=C, mode=mode)[0]

    # keep only the SR window
    sr_data_train = sr_window(data_cathode_train, bin_info)
    sr_bg0_train = sr_window(bg0_cathode_train, bin_info)
    sr_data_val = sr_window(data_cathode_val, bin_info)
    sr_bg0_val = sr_window(bg0_cathode_val, bin_info)

    # stacked features, labels, and oversample-corrected weights
    X_train = np.vstack([sr_bg0_train[:, 1:], sr_data_train[:, 1:]])
    Y_train = np.concatenate([np.zeros(len(sr_bg0_train)), np.ones(len(sr_data_train))])
    w_train = np.concatenate([np.full(len(sr_bg0_train), 1.0 / oversample), np.ones(len(sr_data_train))])

    X_val = np.vstack([sr_bg0_val[:, 1:], sr_data_val[:, 1:]])
    Y_val = np.concatenate([np.zeros(len(sr_bg0_val)), np.ones(len(sr_data_val))])
    w_val = np.concatenate([np.full(len(sr_bg0_val), 1.0 / oversample), np.ones(len(sr_data_val))])

    # held-out S=0 template features, scored downstream to calibrate the FPR cut thresholds
    X_template = sr_bg0_val[:, 1:]

    return X_train, Y_train, w_train, X_val, Y_val, w_val, X_template


# Likelihood ratios


def calc_ell(x, C = 2, mode = 'binary'):

    if mode == 'gaussian':
        return np.exp(C * x)

    if mode == "rayleigh":
        return 1/C**2 * np.exp(x**2 * (1 - 1/C**2)/2)

    if mode == "bump":
        return np.exp(C + 0.5 - (x - C - 1)**2 / 2) / (np.sqrt(2 * np.pi) * norm.cdf(C))

    return (2/(C+1)) * (x < 0) + (2 * C/(C+1)) * (x > 0)

def calc_r(x, mu, C = 2, mode = 'binary'):

    return (1 - mu) + mu * calc_ell(x, C, mode)



def default_C(mode):

    if mode == "gaussian":
        return 1.0
    if mode == "rayleigh":
        return np.sqrt(1.96)
    if mode == "bump":
        return 2.0
    return 2.0
