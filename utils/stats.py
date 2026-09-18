import numpy as np

from scipy.special import loggamma as loggamma
from scipy.special import eval_legendre
from scipy.optimize import minimize, LinearConstraint, curve_fit, NonlinearConstraint, brentq


_max_inf_attempts = 100

def clip_weights(weights, gamma_ratio=1.1):

    w3 = np.mean(weights**3)
    w2 = np.mean(weights**2)
    w1 = np.mean(weights)

    print("unclipped ratio: ", w3 * w1 / w2**2)

    # get the ratios
    weights = np.asarray(weights, dtype=float)
    sorted_weights = np.sort(weights)
    n = len(sorted_weights)
    ranks = np.arange(1, n + 1)
    m1 = (np.cumsum(sorted_weights) + (n - ranks) * sorted_weights) / n
    m2 = (np.cumsum(sorted_weights**2) + (n - ranks) * sorted_weights**2) / n
    m3 = (np.cumsum(sorted_weights**3) + (n - ranks) * sorted_weights**3) / n
    ratios = m3 * m1 / m2**2


    # largest sorted weight whose cutoff still meets the target
    cutoff = sorted_weights[np.nonzero(ratios <= gamma_ratio)[0][-1]]
    print("cutoff: ", cutoff)

    # clip and restore the mean
    clipped = np.minimum(weights, cutoff)

    clipped = clipped * weights.mean() / clipped.mean()

    # print the skewness ratio again
    w3 = np.mean(clipped**3)
    w2 = np.mean(clipped**2)
    w1 = np.mean(clipped)

    print("clipped ratio: ", w3 * w1 / w2**2)

    return clipped

# #####################################
# ########## SPD LIKELIHOOD ###########
# #####################################

# SPD Likelihood for binned data, with optional kappa weights (for weighted data)
def binned_likelihood(data_counts, lambdas, kappa=None):

    if kappa is None:
        kappa = np.ones_like(lambdas)

    logL = - np.sum(lambdas / kappa) + np.sum(data_counts / kappa * np.nan_to_num(np.log(lambdas / kappa))) - np.sum(loggamma(data_counts / kappa + 1))
    logL = logL - np.sum(np.log(kappa))

    return logL

def estimate_kappa(weights):
    return np.mean(weights**2) / np.mean(weights)

def per_bin_kappa(data_col, weights, bins):
    kappas = np.full(len(bins) - 1, np.nan)
    for i in range(len(bins) - 1):
        mask = (data_col >= bins[i]) & (data_col < bins[i + 1])
        w = weights[mask]
        if len(w) > 0 and np.sum(w) > 0:
            kappas[i] = estimate_kappa(w)
    return kappas


# #################################
# ########## BACKGROUNDS ##########
# #################################

# Unnormalized Legendre basis (P_0=1, so c_0 = physical rate)
def legendre_basis(n, x):

    return np.column_stack([eval_legendre(j, x) for j in range(n)])

def poly_background(coeffs, x):

    return legendre_basis(len(coeffs), x) @ np.asarray(coeffs)


# SB_LOW = 2606.6666666666665
# SB_HIGH = 4393.333333333333
SB_LOW = 2900
SB_HIGH = 4300

def ATLAS_bkg(coeffs, x):
    p0, p1, p2 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000.
    return p0*(1.-xx)**(p1)*(xx)**(-p2)

def ATLAS_bkg_2(coeffs, x):
    p0, p1, p2 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000.
    return (p0 / xx**p1) * np.exp(-p2*xx)

def ATLAS_bkg_3(coeffs, x):
    p0, p1, p2, p3 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000.
    return (p0 / xx**p1) * np.exp(-p2*xx - p3*xx**2)

def ATLAS_bkg_4(coeffs, x):
    p0, p1, p2, p3, p4 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000.
    return (p0 / xx**p1) * np.exp(-p2*xx - p3*xx**2 - p4*xx**3)


def ATLAS_bkg_5(coeffs, x):
    p0, p1, p2, p3, p4 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000. 
    return p0 * (1 - xx)**p1 / (xx**(p2 + p3*np.log(xx) + p4*np.log(xx)**2))


def ATLAS_bkg_6(coeffs, x):
    p0, p1, p2, p3 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000.
    return p0 * (1 - xx)**p1 / (xx**(p2 + p3*np.log(xx)))

def atlas_loglinear_seed(lambda_fn, bin_centers, counts, middle_bin_indices):
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (bin_centers + 1) / 2) / 13000.

    sb_mask = np.ones(len(bin_centers), dtype=bool)
    sb_mask[middle_bin_indices] = False
    sb_mask &= counts > 0

    xx_m = xx[sb_mask]
    counts_m = counts[sb_mask]

    if lambda_fn == ATLAS_bkg:
        # shape_params = [2.40600099e+02, 3.46902043e-02]
        # p0_hardcoded = 5.27205448e+04
        # # refit only p0 by evaluating shape at sideband mean
        # shape_vals = (1 - xx_m)**shape_params[0] * xx_m**(-shape_params[1])
        # p0 = np.dot(counts_m, shape_vals) / np.dot(shape_vals, shape_vals)
        # x0 = [max(p0, 1.0)] + shape_params
        x0 = [1, 1, 1]
        bounds = [(0.0, None), (0.0, None), (0.0, None)]

    elif lambda_fn == ATLAS_bkg_2:
        # shape_params = [3.59779866e-02, 2.47014674e+02]
        # xx_mid = np.mean(xx_m)
        # shape_vals = xx_m**(-shape_params[0]) * np.exp(-shape_params[1] * xx_m)
        # p0 = np.dot(counts_m, shape_vals) / np.dot(shape_vals, shape_vals)
        # x0 = [max(p0, 1.0)] + shape_params
        x0 = [1, 1, 1]
        bounds = [(0.0, None), (0.0, None), (0.0, None)]

    elif lambda_fn == ATLAS_bkg_3:
        # shape_params = [0.0, 0.0, 4.74233423e+03]
        # shape_vals = xx_m**(-shape_params[0]) * np.exp(-shape_params[1]*xx_m - shape_params[2]*xx_m**2)
        # p0 = np.dot(counts_m, shape_vals) / np.dot(shape_vals, shape_vals)
        # x0 = [max(p0, 1.0)] + shape_params
        x0 = [1, 1, 1, 0]
        bounds = [(0.0, None), (0.0, None), (0.0, None), (0.0, None)]

    elif lambda_fn == ATLAS_bkg_4:
        # shape_params = [1.42412623e-02, 5.54974197e+00, 3.66871484e+03, 2.42432669e+04]
        # shape_vals = xx_m**(-shape_params[0]) * np.exp(-shape_params[1]*xx_m - shape_params[2]*xx_m**2 - shape_params[3]*xx_m**3)
        # p0 = np.dot(counts_m, shape_vals) / np.dot(shape_vals, shape_vals)
        # x0 = [max(p0, 1.0)] + shape_params
        x0 = [1, 1, 1, 0, 0]
        bounds = [(0.0, None), (0.0, None), (0.0, None), (0.0, None), (0.0, None)]

    elif lambda_fn == ATLAS_bkg_5:
        # shape_params = [1,]
        # lx = np.log(xx_m)
        # shape_vals = (1 - xx_m)**shape_params[0] / xx_m**(shape_params[1] + shape_params[2]*lx + shape_params[3]*lx**2)
        # p0 = np.dot(counts_m, shape_vals) / np.dot(shape_vals, shape_vals)
        # x0 = [max(p0, 1.0)] + shape_params
        x0 = [10, 1, 4, 0, 0]
        bounds = [(0.0, None), (0.0, None), (None, None), (None, None), (None, None)]

    elif lambda_fn == ATLAS_bkg_6:
        # Linear approximation of bkg_5's effective exponent over the sideband lx range,
        # keeping the exponent negative so shape_vals stay small and p0 is correctly scaled.
        #shape_params = [2.87693892e-19, -73.5, -11.0]
        #lx = np.log(xx_m)
        #shape_vals = (1 - xx_m)**shape_params[0] / xx_m**(shape_params[1] + shape_params[2]*lx)
        #p0 = np.dot(counts_m, shape_vals) / np.dot(shape_vals, shape_vals)
        #x0 = [max(p0, 1.0)] + shape_params
        x0 = [np.mean(counts), 100, 10, 1]
        bounds = [(0.0, None), (0.0, None), (None, None), (None, None)]

    else:
        raise ValueError(f"Unknown lambda_fn: {lambda_fn}")

    return x0, bounds



# #############################################
# ########## ALT AND NULL HYPOTHESES ##########
# #############################################


# Alternate hypothesis, lambda_fn(params, x) gives lambda_B at the bin centers
def alt_fit_likelihood(params, weighted_data_counts, weights=None, lambda_fn=poly_background, n_lam=1, N_kappa=0, bin_info=None):

 
    n_alp = N_kappa + 1

    bin_centers, middle_bin_indices = bin_info['bin_centers'], bin_info['middle_bin_indices']

    # unpack the parameter vector
    lambda_coeffs = params[:n_lam]
    kappa_coeffs = params[n_lam : n_lam + n_alp]
    lambdaS = params[n_lam + n_alp]
    k = params[n_lam + n_alp + 1]

    # background rate per bin
    lambdas = np.array(lambda_fn(lambda_coeffs, bin_centers), dtype=float)

    # Poisson case
    if weights is None:
        kappas = np.ones_like(lambdas)
        k = 0
    else:
        kappas = (legendre_basis(n_alp, bin_centers) @ kappa_coeffs).copy()

    lambdas[middle_bin_indices] += lambdaS
    kappas[middle_bin_indices] /= (1 + k)

    # collapse the SR into one bin, kappa is the rate-weighted mean
    if bin_info.get('one_sr_bin', False):
        sr_lambdas = lambdas[middle_bin_indices]
        sr_kappas = kappas[middle_bin_indices]
        sr_lambda = np.sum(sr_lambdas)
        sr_kappa = np.sum(sr_lambdas * sr_kappas) / sr_lambda if sr_lambda > 0 else np.mean(sr_kappas)
        sr_count = np.sum(weighted_data_counts[middle_bin_indices])
        sideband_mask = np.ones(len(lambdas), dtype=bool)
        sideband_mask[middle_bin_indices] = False
        lambdas = np.append(lambdas[sideband_mask], sr_lambda)
        kappas = np.append(kappas[sideband_mask], sr_kappa)
        weighted_data_counts = np.append(weighted_data_counts[sideband_mask], sr_count)

    L = binned_likelihood(weighted_data_counts, lambdas, kappas)
    return -2 * L


# Null hypothesis = alt with lambdaS = k = 0
def null_fit_likelihood(params, weighted_data_counts, weights=None, lambda_fn=poly_background, n_lam=1, N_kappa=0, bin_info=None):


    n_alp = N_kappa + 1

    padded_params = list(params[:n_lam + n_alp]) + [0, 0]
    return alt_fit_likelihood(padded_params, weighted_data_counts, weights, lambda_fn, n_lam, N_kappa, bin_info)


# Fixed-k alt: k pinned to 0 and dropped from the params, kappa_B still profiled
def alt_fit_likelihood_fixedk(params, weighted_data_counts, weights=None, lambda_fn=poly_background, n_lam=1, N_kappa=0, bin_info=None):

    padded_params = list(params) + [0]
    return alt_fit_likelihood(padded_params, weighted_data_counts, weights, lambda_fn, n_lam, N_kappa, bin_info)


# Null with k profiled: params are [lambda_coeffs, kappa_coeffs, k], lambdaS pinned to 0
def null_fit_likelihood_profilek(params, weighted_data_counts, weights=None, lambda_fn=poly_background, n_lam=1, N_kappa=0, bin_info=None):

    n_alp = N_kappa + 1

    padded_params = list(params[:n_lam + n_alp]) + [0, params[n_lam + n_alp]]
    return alt_fit_likelihood(padded_params, weighted_data_counts, weights, lambda_fn, n_lam, N_kappa, bin_info)


# ########## TEST STATISTICS ##########

REPEAT_FITS = True




# Perform the minimizations. 
def calc_test_statistic(
        data, 
        weights, 
        bin_info, 
        null_x0=None, 
        method="SLSQP", 
        N_lambda=0, 
        N_kappa=0, 
        kmode="fixed", 
        pin_kappa=False,
          lambda_fn=None, 
        lambda_x0=None, 
        lambda_bounds=None,
        debug=False,
        trial=0,
        name="",
        mu=None,
        one_sr_bin=True
        ):

    np.random.seed(trial + 1)

    n_alp = N_kappa + 1

    # merged-SR flag goes to the likelihoods through a copy of bin_info
    bin_info = dict(bin_info)
    bin_info['one_sr_bin'] = one_sr_bin

    bin_centers = bin_info["bin_centers"]
    bins = bin_info["bins"]
    middle_bin_indices = bin_info["middle_bin_indices"]
    middle_bin_edges = bin_info["middle_bin_edges"]


    if weights is not None:
        sb_mask = (data[:, 0] < middle_bin_edges[0]) | (data[:, 0] > middle_bin_edges[-1])
        sb_sum = np.sum(weights[sb_mask])
        kappa_pin = np.sum(weights[sb_mask]**2) / sb_sum if sb_sum > 0 else 1.0

    else:
        kappa_pin = 1.0



    counts = np.histogram(data[:, 0], bins=bins, weights=weights)[0]




    # k handling: fixed drops k, free profiles it in the alt only, profile in both
    alt_has_k = (kmode != "fixed")
    profile_null_k = (kmode == "profile")

    # null_x0 is (B, kappa), only B is used, as the seed for the Legendre constant term
    if null_x0 is None:
        null_x0 = (0, 1)

    # Legendre default, otherwise the lambda seed is a list or a function of null_x0
    legendre_lambda = lambda_fn is None or lambda_fn is poly_background
    if legendre_lambda:
        lambda_fn = poly_background
        lambda_x0 = [null_x0[0]] + [0.0] * N_lambda
        lambda_bounds = [(0.0, None)] + [(None, None)] * N_lambda
    elif callable(lambda_x0):
        lambda_x0 = list(lambda_x0(null_x0))
    else:
        lambda_x0, lambda_bounds = atlas_loglinear_seed(lambda_fn, bin_centers, counts, middle_bin_indices)
      

    # lambda parameter count comes from the seed, unbounded by default
    n_lam = len(lambda_x0)


    



    # scale from the sideband moment ratio, never fit inside the SPD

    pre_fit = True

    if pre_fit:

        sb_mask = np.ones(len(bin_centers), dtype=bool)
        sb_mask[middle_bin_indices] = False
    
        # Seed lambda_x0 via curve_fit on the sideband counts
        def pre_fit_func(x, *coeffs):
            return lambda_fn(list(coeffs), x)
    
       # p0 = [np.mean(counts)] + [0.0] * N_lambda
        p0 = lambda_x0

        cf_lower = [x[0] if x[0] is not None else -np.inf for x in lambda_bounds]
        cf_upper = [x[1] if x[1] is not None else  np.inf for x in lambda_bounds]


        if REPEAT_FITS:
            _pre_fit_success = False
            _n_pre_attempts = 0
            _max_pre_attempts = 10
            _p0 = list(p0)
            while not _pre_fit_success:
                try:
                    popt, _ = curve_fit(pre_fit_func, bin_centers[sb_mask], counts[sb_mask], p0=_p0, bounds=[cf_lower, cf_upper], method='trf', max_nfev=50000)
                    _pre_fit_success = True
                except RuntimeError:
                    _n_pre_attempts += 1
                    if _n_pre_attempts >= _max_pre_attempts:
                        print(f"[DEBUG] Pre-fit curve_fit failed after {_max_pre_attempts} attempts — using last p0 as seed.")
                        popt = _p0
                        break
                    _p0 = [v * (1 + 0.1 * np.random.randn()) for v in _p0]
        else:
            popt, _ = curve_fit(pre_fit_func, bin_centers[sb_mask], counts[sb_mask], p0=p0, bounds=[cf_lower, cf_upper],  method='trf', max_nfev=50000)
        lambda_x0 = list(popt)

    else:
        lambda_x0 = lambda_x0

    kappa_x0 = [kappa_pin] + [0.0] * N_kappa
    x0_null = lambda_x0 + kappa_x0

    # profiling the null adds a trailing k seed
    if profile_null_k:
        x0_null = x0_null + [-0.01]


    # Pin kappa to the sideband moment ratio, or allow it to be profiled
    if pin_kappa:
        kappa_bounds = [(kappa_pin, kappa_pin)] + [(0.0, 0.0)] * N_kappa
    else:
        kappa_bounds = [(0.0, None)] + [(None, None)] * N_kappa


    null_bounds = lambda_bounds + kappa_bounds
    if alt_has_k:
        alt_bounds = null_bounds + [(0, None), (None, 0)]
    else:
        alt_bounds = null_bounds + [(0, None)]

    # k <= 0 nuisance bound on the profiled null
    if profile_null_k:
        null_bounds = null_bounds + [(None, 0)]

    # Minimizer options
    if method == "SLSQP":
        opts = {"ftol": 1e-12, "maxiter": 20000}

        # Positivity constraint: kappa polynomial >= 0 at all bins, lambda too when Legendre
        A_kappa = legendre_basis(n_alp, bin_centers)
        A_lambda = legendre_basis(n_lam, bin_centers) if legendre_lambda else np.zeros((0, n_lam))

        # one trailing zero column for the profiled null k
        n_extra_null = 1 if profile_null_k else 0
        C_lambda_null = np.hstack([A_lambda, np.zeros((len(A_lambda), n_alp + n_extra_null))])
        C_kappa_null = np.hstack([np.zeros((len(bin_centers), n_lam)), A_kappa, np.zeros((len(bin_centers), n_extra_null))])
        C_null = np.vstack([C_lambda_null, C_kappa_null])

        # Number of trailing zero columns for the alt (lambdaS, and k unless fixed)
        n_extra = 2 if alt_has_k else 1
        C_lambda_alt = np.hstack([A_lambda, np.zeros((len(A_lambda), n_alp + n_extra))])
        C_kappa_alt = np.hstack([np.zeros((len(bin_centers), n_lam)), A_kappa, np.zeros((len(bin_centers), n_extra))])
        C_alt = np.vstack([C_lambda_alt, C_kappa_alt])

        null_constraints = [LinearConstraint(C_null, lb=0, ub=np.inf)]
        alt_constraints = [LinearConstraint(C_alt, lb=0, ub=np.inf)]

        # nonlinear lambda_fn gets its positivity constraint evaluated directly
        if not legendre_lambda:
            def lambda_positivity(params): return lambda_fn(params[:n_lam], bin_centers)
            null_constraints.append(NonlinearConstraint(lambda_positivity, lb=0, ub=np.inf))
            alt_constraints.append(NonlinearConstraint(lambda_positivity, lb=0, ub=np.inf))

        null_kw = dict(bounds=null_bounds, constraints=null_constraints)
        alt_kw = dict(bounds=alt_bounds, constraints=alt_constraints)

    elif method == "L-BFGS-B":
        opts = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200000, "maxcor": 100}
        null_kw = dict(bounds=null_bounds)
        alt_kw = dict(bounds=alt_bounds)

    else:
        opts = {"xatol": 1e-6, "fatol": 1e-3, "maxiter": 10000}
        null_kw = dict(bounds=null_bounds)
        alt_kw = dict(bounds=alt_bounds)

    # Null fit. Profile mode adds k as a trailing nuisance
    null_fun = null_fit_likelihood_profilek if profile_null_k else null_fit_likelihood


    if REPEAT_FITS:
        result_is_inf = True
        _n_inf_attempts = 0
        while result_is_inf:
            result_null_t = minimize(fun=null_fun, x0=x0_null, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **null_kw)
            result_is_inf = np.isinf(result_null_t.fun) or np.isnan(result_null_t.fun)
            if result_is_inf:
                _n_inf_attempts += 1
                # Diagnose why the seed produces inf: check for zero/negative lambda values
                _lambda_at_seed = lambda_fn(x0_null[:n_lam], bin_centers)
                _zero_bins = np.where(_lambda_at_seed <= 0)[0]
                _data_in_zero_bins = counts[_zero_bins] if len(_zero_bins) > 0 else []
                print(f"[DEBUG inf null] attempt {_n_inf_attempts}: fun={result_null_t.fun}, x={result_null_t.x}")
                print(f"  seed lambda zeros at bins: {_zero_bins}, data counts there: {_data_in_zero_bins}")
                print(f"  counts: {counts}")
                print(f"  x0_null: {x0_null}")
                if _n_inf_attempts >= _max_inf_attempts:
                    print(f"[DEBUG] Null fit stuck at inf after {_max_inf_attempts} attempts — keeping inf result and continuing.")
                    break
                # Perturb the seed slightly and retry
                x0_null = [v * (1 + 0.1 * np.random.randn()) for v in x0_null]
    
    else:  
        result_null_t = minimize(fun=null_fun, x0=x0_null, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **null_kw)




    # seed lambdaS at the SR excess over the sideband prefit
    sideband_sr_background = np.sum(lambda_fn(lambda_x0, bin_centers)[middle_bin_indices])
    observed_sr = np.sum(counts[middle_bin_indices])
    lambdaS_seed = max((observed_sr - sideband_sr_background) / len(middle_bin_indices), 0.0)


    # Alt fit seeds. Drop the k seed when k is fixed.
    if not alt_has_k:
        params0_alt = list(result_null_t.x) + [lambdaS_seed]
        params0_alt_prefit = list(lambda_x0) + list(kappa_x0) + [lambdaS_seed]
        alt_fun = alt_fit_likelihood_fixedk
    elif profile_null_k:
        # insert lambdaS before the null's profiled k
        params0_alt = list(result_null_t.x[:n_lam + n_alp]) + [lambdaS_seed, result_null_t.x[-1]]
        params0_alt_prefit = list(lambda_x0) + list(kappa_x0) + [lambdaS_seed, -.01]
        alt_fun = alt_fit_likelihood
    else:
        params0_alt = list(result_null_t.x) + [lambdaS_seed, -.01]
        params0_alt_prefit = list(lambda_x0) + list(kappa_x0) + [lambdaS_seed, -.01]
        alt_fun = alt_fit_likelihood


    if REPEAT_FITS:
        def _run_alt_with_retry(seed):
            _seed = list(seed)
            _n_attempts = 0
            while True:
                r = minimize(fun=alt_fun, x0=_seed, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **alt_kw)
                if not (np.isinf(r.fun) or np.isnan(r.fun)):
                    return r
                _n_attempts += 1
                if debug:
                    _lambda_at_seed = lambda_fn(_seed[:n_lam], bin_centers)
                    _zero_bins = np.where(_lambda_at_seed <= 0)[0]
                    _data_in_zero_bins = counts[_zero_bins] if len(_zero_bins) > 0 else []
                    print(f"[DEBUG inf alt] attempt {_n_attempts}: fun={r.fun}, x={r.x}")
                    print(f"  seed lambda zeros at bins: {_zero_bins}, data counts there: {_data_in_zero_bins}")
                    print(f"  counts: {counts}")
                    print(f"  seed: {_seed}")
                if _n_attempts >= _max_inf_attempts:
                    if debug:
                        print(f"[DEBUG] Alt fit stuck at inf after {_max_inf_attempts} attempts — keeping inf result and continuing.")
                    return r
                _seed = [v * (1 + 0.5 * np.random.randn()) for v in _seed]

        _rng_seeds = [
            [v * (1 + 0.5 * np.random.randn()) for v in params0_alt]
            for _ in range(5)
        ]
        _all_alt_seeds = [params0_alt, params0_alt_prefit] + _rng_seeds
        _all_alt_results = [_run_alt_with_retry(seed) for seed in _all_alt_seeds]
        _seed_labels = ["null", "prefit"] + [f"random {i}" for i in range(1, 6)]
        _valid_indices = [i for i, r in enumerate(_all_alt_results) if not (np.isinf(r.fun) or np.isnan(r.fun)) and r.fun > 0]
        _search = _valid_indices if _valid_indices else range(len(_all_alt_results))
        _best_idx = min(_search, key=lambda i: _all_alt_results[i].fun)
        result_alt_t = _all_alt_results[_best_idx]
        alt_seed_used = "null" if _best_idx == 0 else "prefit" if _best_idx == 1 else "random"
        if debug:
            for _i, (_r, _lbl) in enumerate(zip(_all_alt_results, _seed_labels)):
                print(f"[alt fit] seed {_i}: {_lbl}, -2L = {_r.fun:.4f}")
            print(f"[alt fit] best seed: {_seed_labels[_best_idx]} (idx {_best_idx}), -2L = {result_alt_t.fun:.4f}")

    else:
        result_alt_t = minimize(fun=alt_fun, x0=params0_alt, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **alt_kw)
        alt_seed_used = "null"




    
    

    # Format results
    null_m2L = result_null_t.fun
    alt_m2L = result_alt_t.fun
    null_lambda_coeffs = result_null_t.x[:n_lam]
    alt_lambda_coeffs = result_alt_t.x[:n_lam]

    # k is 0 when the alt drops it, otherwise read off the last alt parameter
    alt_k = result_alt_t.x[n_lam + n_alp + 1] if alt_has_k else 0.0

    # profiled null k, 0 when the null pins it
    null_k = result_null_t.x[-1] if profile_null_k else 0.0


    t = max(null_m2L - alt_m2L, 0.0)

    

    info_dict = {"null_lambdaB": np.sum(lambda_fn(null_lambda_coeffs, bin_centers)[middle_bin_indices]),
                 "null_lambda_coeffs": null_lambda_coeffs,
                 "null_kappaB": result_null_t.x[n_lam],
                 "null_kappa_coeffs": result_null_t.x[n_lam : n_lam + n_alp],
                 "null_k": null_k,
                 "null_m2L": result_null_t.fun,
                 "alt_lambdaB": np.sum(lambda_fn(alt_lambda_coeffs, bin_centers)[middle_bin_indices]),
                 "alt_lambda_coeffs": alt_lambda_coeffs,
                 "alt_kappaB": result_alt_t.x[n_lam],
                 "alt_kappa_coeffs": result_alt_t.x[n_lam : n_lam + n_alp],
                 "alt_lambdaS": result_alt_t.x[n_lam + n_alp] * len(middle_bin_indices),
                 "alt_k": alt_k,

                 "alt_m2L": result_alt_t.fun,
                 "alt_seed_used": alt_seed_used,
                 "t": t}

    if debug:
        from rikabplotlib.plot_utils import newplot
        import matplotlib.pyplot as plt
        fig, ax = newplot("full", use_tex=False)
        plt.hist(data[:,0], bins=bins, histtype='stepfilled', color='gray', label="data", alpha=0.5)
        if weights is not None:
            plt.hist(data[:,0], weights=weights, bins=bins, histtype='step', color='black', label="weighted data", alpha=0.5)
        plt.plot(bin_centers, lambda_fn(null_lambda_coeffs, bin_centers), color='blue', label="null")

        # add alt_lambda_S / num_SR_bins to the alt background in the SR bins
        alt_lambdaS_per_bin = (result_alt_t.x[n_lam + n_alp] )
        tmp = lambda_fn(alt_lambda_coeffs, bin_centers)
        tmp[middle_bin_indices] += alt_lambdaS_per_bin
        plt.title("alt_lambdaS = {:.2f}".format(result_alt_t.x[n_lam + n_alp] * len(middle_bin_indices)))
        plt.plot(bin_centers, tmp, color='red', label="alt")
        #plt.plot(bin_centers, lambda_fn(alt_lambda_coeffs, bin_centers), color='red', label="alt")
        plt.xlabel('Mass [GeV]')
        plt.ylabel('Events')
        plt.legend()
        mu_tag = f"_MU{mu}" if mu is not None else ""
        plt.savefig("bad_fit_debug_" + name + mu_tag + f"_trial{trial}.png")
        plt.close()

        print(f"Results for {name}, trial {trial}:")
        for key in info_dict:
            
            print(f"{key}: {info_dict[key]}")


    return t, info_dict


# KDE variant: background estimated by gaussian_kde on all data; no parametric fit.
def calc_test_statistic_kde(
        data,
        weights,
        bin_info,
        bw_method=None,
        N_kappa=0,
        kmode="fixed",
        pin_kappa=False,
        debug=False,
        trial=0,
        name="",
        mu=None,
        one_sr_bin=True
        ):

    from scipy.stats import gaussian_kde

    # Change 1: no np.random.seed — randomization/retry logic is gone entirely.

    n_alp = N_kappa + 1

    bin_info = dict(bin_info)
    bin_info['one_sr_bin'] = one_sr_bin

    bin_centers = bin_info["bin_centers"]
    bins = bin_info["bins"]
    middle_bin_indices = bin_info["middle_bin_indices"]
    middle_bin_edges = bin_info["middle_bin_edges"]

    if weights is not None:
        sb_mask = (data[:, 0] < middle_bin_edges[0]) | (data[:, 0] > middle_bin_edges[-1])
        sb_sum = np.sum(weights[sb_mask])
        kappa_pin = np.sum(weights[sb_mask]**2) / sb_sum if sb_sum > 0 else 1.0
    else:
        kappa_pin = 1.0

    counts = np.histogram(data[:, 0], bins=bins, weights=weights)[0]

    # Change 2: replace pre_fit + null minimize over lambda params with a single KDE fit.
    # KDE is fit to ALL data (not just SB) so it captures the full shape without extrapolation.
    # kde_lambdas[i] = expected event count in bin i under the background-only hypothesis.
    total_weight = np.sum(weights) if weights is not None else float(len(data))
    kde = gaussian_kde(data[:, 0], bw_method=bw_method, weights=weights)
    bin_widths = np.diff(bins)
    kde_lambdas = kde(bin_centers) * bin_widths * total_weight

    # plot the null fit
    plt.figure()
    plt.plot(bin_centers, kde_lambdas, color='blue', label='null')
    plt.hist(data[:, 0], bins=bins, weights=weights, histtype='stepfilled', color='gray', label='data', alpha=0.5)
    plt.xlabel('Mass')
    plt.legend()
    plt.savefig("kde_null_fit_" + name + f"_trial{trial}.png")
    plt.close()

    # k handling: identical to original
    alt_has_k = (kmode != "fixed")
    profile_null_k = (kmode == "profile")

  

    # Change 3: parameter vectors no longer include lambda coefficients.
    # Kappa params start at index 0 (was n_lam in the original).
    kappa_x0 = [kappa_pin] + [0.0] * N_kappa
    if pin_kappa:
        kappa_bounds = [(kappa_pin, kappa_pin)] + [(0.0, 0.0)] * N_kappa
    else:
        kappa_bounds = [(0.0, None)] + [(None, None)] * N_kappa

    x0_null = kappa_x0[:]
    null_bounds = kappa_bounds[:]
    if profile_null_k:
        x0_null = x0_null + [-0.01]
        null_bounds = null_bounds + [(None, 0)]

    opts = {"ftol": 1e-12, "maxiter": 20000}

    # Kappa positivity constraint (lambda positivity is guaranteed by KDE; no lambda constraint needed)
    if N_kappa > 0:
        A_kappa = legendre_basis(n_alp, bin_centers)
        n_extra_null = 1 if profile_null_k else 0
        C_null = np.hstack([A_kappa, np.zeros((len(bin_centers), n_extra_null))])
        n_extra_alt = 2 if alt_has_k else 1
        C_alt = np.hstack([A_kappa, np.zeros((len(bin_centers), n_extra_alt))])
        null_constraints = [LinearConstraint(C_null, lb=0, ub=np.inf)]
        alt_constraints = [LinearConstraint(C_alt, lb=0, ub=np.inf)]
    else:
        null_constraints = []
        alt_constraints = []

    # Change 4: likelihood closures capture kde_lambdas as fixed background.
    # A single helper evaluates the full binned likelihood given kappa_coeffs, lambdaS, k.
    def _eval_lik(kappa_coeffs, lambdaS, k):
        lambdas = kde_lambdas.copy()
        if weights is None:
            kappas = np.ones_like(lambdas)
        else:
            kappas = (legendre_basis(n_alp, bin_centers) @ kappa_coeffs).copy()
        lambdas[middle_bin_indices] -= lambdaS
        kappas[middle_bin_indices] /= (1 + k)
        if bin_info.get('one_sr_bin', False):
            sr_lams = lambdas[middle_bin_indices]
            sr_kaps = kappas[middle_bin_indices]
            sr_lam = np.sum(sr_lams)
            sr_kap = np.sum(sr_lams * sr_kaps) / sr_lam if sr_lam > 0 else np.mean(sr_kaps)
            sr_cnt = np.sum(counts[middle_bin_indices])
            sb_m = np.ones(len(lambdas), dtype=bool)
            sb_m[middle_bin_indices] = False
            lambdas = np.append(lambdas[sb_m], sr_lam)
            kappas = np.append(kappas[sb_m], sr_kap)
            eff_counts = np.append(counts[sb_m], sr_cnt)
        else:
            eff_counts = counts
        return -2 * binned_likelihood(eff_counts, lambdas, kappas)

    def _null_fn(params):
        k = params[n_alp] if profile_null_k else 0.0
        return _eval_lik(params[:n_alp], 0.0, k)

    def _alt_fixedk_fn(params):
        return _eval_lik(params[:n_alp], params[n_alp], 0.0)

    def _alt_fn(params):
        return _eval_lik(params[:n_alp], params[n_alp], params[n_alp + 1])

    # Change 5: null minimize is now low-dimensional (kappa only) — no REPEAT_FITS needed.
    result_null_t = minimize(fun=_null_fn, x0=x0_null, method="SLSQP", options=opts,
                             bounds=null_bounds, constraints=null_constraints)

    sr_kde_background = np.sum(kde_lambdas[middle_bin_indices])
    observed_sr = np.sum(counts[middle_bin_indices])
    # Mirrored from original: since we subtract lambdaS, optimal lambdaS = kde - observed
    lambdaS_seed = max((sr_kde_background - observed_sr) / len(middle_bin_indices), 0.0)

    # Change 6: alt seeds only need kappa + lambdaS + k; no lambda-seed or multi-seed retry.
    alt_bounds = kappa_bounds[:] + [(0, None)]
    if not alt_has_k:
        params0_alt = list(result_null_t.x[:n_alp]) + [lambdaS_seed]
        alt_fun = _alt_fixedk_fn
    elif profile_null_k:
        params0_alt = list(result_null_t.x[:n_alp]) + [lambdaS_seed, result_null_t.x[-1]]
        alt_fun = _alt_fn
        alt_bounds = alt_bounds + [(None, 0)]
    else:
        params0_alt = list(result_null_t.x[:n_alp]) + [lambdaS_seed, -0.01]
        alt_fun = _alt_fn
        alt_bounds = alt_bounds + [(None, 0)]

    result_alt_t = minimize(fun=alt_fun, x0=params0_alt, method="SLSQP", options=opts,
                            bounds=alt_bounds, constraints=alt_constraints)

    # Format results
    null_m2L = result_null_t.fun
    alt_m2L = result_alt_t.fun
    null_k = result_null_t.x[-1] if profile_null_k else 0.0
    alt_k = result_alt_t.x[n_alp + 1] if alt_has_k else 0.0

    t = max(null_m2L - alt_m2L, 0.0)

    # Change 7: info_dict replaces lambda_coeffs with kde_lambdas (same for null and alt).
    # alt_seed_used removed — there is no multi-seed retry.
    info_dict = {
        "null_lambdaB": sr_kde_background,
        "null_kde_lambdas": kde_lambdas,
        "null_kappaB": result_null_t.x[0],
        "null_kappa_coeffs": result_null_t.x[:n_alp],
        "null_k": null_k,
        "null_m2L": null_m2L,
        "alt_lambdaB": sr_kde_background,
        "alt_kde_lambdas": kde_lambdas,
        "alt_kappaB": result_alt_t.x[0],
        "alt_kappa_coeffs": result_alt_t.x[:n_alp],
        "alt_lambdaS": result_alt_t.x[n_alp] * len(middle_bin_indices),
        "alt_k": alt_k,
        "alt_m2L": alt_m2L,
        "t": t,
    }

    if debug:
        from rikabplotlib.plot_utils import newplot
        import matplotlib.pyplot as plt
        fig, ax = newplot("full", use_tex=False)
        plt.hist(data[:,0], bins=bins, histtype='stepfilled', color='gray', label="data", alpha=0.5)
        if weights is not None:
            plt.hist(data[:,0], weights=weights, bins=bins, histtype='step', color='black', label="weighted data", alpha=0.5)
        # Change 8: debug plot shows KDE background instead of lambda_fn curve
        plt.plot(bin_centers, kde_lambdas, color='blue', label="KDE background")
        plt.xlabel('Mass [GeV]')
        plt.ylabel('Events')
        plt.legend()
        mu_tag = f"_MU{mu}" if mu is not None else ""
        plt.savefig("bad_fit_debug_" + name + mu_tag + f"_trial{trial}.png")
        plt.close()

        print(f"Results for {name}, trial {trial}:")
        for key in info_dict:
            print(f"{key}: {info_dict[key]}")

    return t, info_dict


# Neyman-Pearson test
def calc_np_test_statistic(data, weights, bin_info, lambdaB):

    # SR events and their weights
    middle_bin_edges = bin_info["middle_bin_edges"]
    sr_mask = (data[:, 0] >= middle_bin_edges[0]) & (data[:, 0] < middle_bin_edges[-1])
    sr_weights = np.asarray(weights)[sr_mask]

    

    # score at S = 0
    score = np.sum(sr_weights) / lambdaB - 1
    if score <= 0 or not np.any(sr_weights > 0):
        return 0.0, {"t": 0.0, "np_lambdaS": 0.0, "np_score": score, "n_sr": int(sr_mask.sum())}

    # stationarity condition
    def np_profile_derivative(S): return np.sum(sr_weights / (lambdaB + S * sr_weights)) - 1

    # solve for S_hat >= 0
    n_sr = len(sr_weights)
    S_hat = brentq(np_profile_derivative, 0, n_sr)

    # q0 at the maximum
    t = 2 * (np.sum(np.log1p(S_hat * sr_weights / lambdaB)) - S_hat)
    return t, {"t": t, "np_lambdaS": S_hat, "np_score": score, "n_sr": n_sr}


# ######################################
# ########## HELPER FUNCTIONS ##########
# ######################################

# score threshold whose template efficiency is nearest the nominal FPR
def fpr_threshold(template_scores, fpr):

    values, counts = np.unique(template_scores, return_counts=True)

    # efficiency of a strict cut at each distinct value
    efficiencies = 1.0 - np.cumsum(counts) / len(template_scores)

    return values[np.argmin(np.abs(efficiencies - fpr))]


# Helper function to combine many independent dicts
def consolidate_dicts(dicts):

    if not isinstance(dicts[0], dict):
        return np.array(dicts)
    keys = dicts[0].keys()
    return {k: np.array([d[k] for d in dicts]) for k in keys}

# Helper Functions
def Theta(x):

    return (x > 0)

def ReLU(x):

    return x * Theta(x)



def curve_fit_m_inv(
    data, # in the pre-processed space
    weights, 
    SR_LEFT, # in the pre-processed space
    SR_RIGHT, # in the pre-processed space
    SB_LEFT, # in the pre-processed space
    SB_RIGHT, # in the pre-processed space
    bin_width,
    method="SLSQP", 
    N_lambda=0, 
    N_kappa=0
):

    # set up binning — use round so each SB's bins match bin_width as closely as possible
    N_SB_RIGHT_BINS = round((SB_RIGHT - SR_RIGHT) / bin_width)
    N_SB_LEFT_BINS = round((SR_LEFT - SB_LEFT) / bin_width)
    N_BINS_TOTAL = N_SB_LEFT_BINS + N_SB_RIGHT_BINS
    bins_SB_left = np.linspace(SB_LEFT, SR_LEFT, N_SB_LEFT_BINS+1)
    bins_SB_right = np.linspace(SR_RIGHT, SB_RIGHT, N_SB_RIGHT_BINS+1)
    bins = np.concatenate([bins_SB_left, bins_SB_right])
    bin_centers = 0.5*np.concatenate([bins_SB_left[1:] + bins_SB_left[:-1], bins_SB_right[1:] + bins_SB_right[:-1]])
    counts = np.concatenate([np.histogram(data, bins=bins_SB_left)[0],np.histogram(data, bins=bins_SB_right)[0]])
    
    middle_bin_indices = []
    middle_bin_centers = []
    middle_bin_edges = []

    bin_info = {'n_bins': N_BINS_TOTAL, 'n_sr_bins': 0, 'bins': bins, 'bin_centers': bin_centers, 'middle_bin_indices': middle_bin_indices, 'middle_bin_centers': middle_bin_centers, 'middle_bin_edges': middle_bin_edges}
        
    
    n_lam = N_lambda + 1
    n_alp = 1

    bin_centers = bin_info["bin_centers"]
    bins = bin_info["bins"]
    middle_bin_indices = bin_info["middle_bin_indices"]
    middle_bin_edges = bin_info["middle_bin_edges"]

    kappa_pin = 1.0

    lambda_x0 = [np.mean(counts)] + [0.0] * N_lambda
    lambda_bounds = [(0.0, None)] + [(None, None)] * N_lambda

    sb_mask = np.ones(len(bin_centers), dtype=bool)
    sb_mask[middle_bin_indices] = False

    def pre_fit_func(x, *coeffs):
        return poly_background(list(coeffs), x)

    p0 = lambda_x0
    cf_lower = [x[0] if x[0] is not None else -np.inf for x in lambda_bounds]
    cf_upper = [x[1] if x[1] is not None else  np.inf for x in lambda_bounds]

    popt, _ = curve_fit(pre_fit_func, bin_centers[sb_mask], counts[sb_mask], p0=p0, bounds=[cf_lower, cf_upper], method='trf', max_nfev=50000)
    lambda_x0 = list(popt)

    kappa_x0 = [kappa_pin] + [0.0] * N_kappa
    x0_null = lambda_x0 + kappa_x0

    # Bounds. kappa is pinned by equal bounds, fixed kmode drops the trailing k
    kappa_bounds = [(kappa_pin, kappa_pin)] + [(0.0, 0.0)] * N_kappa
    null_bounds = lambda_bounds + kappa_bounds

    # Minimizer options
    if method == "SLSQP":
        opts = {"ftol": 1e-12, "maxiter": 20000}

        # Positivity constraint: polynomial >= 0 at all bins
        A_lambda = legendre_basis(n_lam, bin_centers)
        A_kappa = legendre_basis(n_alp, bin_centers)

        # one trailing zero column for the profiled null k
        n_extra_null = 0
        C_lambda_null = np.hstack([A_lambda, np.zeros((len(bin_centers), n_alp))])
        C_kappa_null = np.hstack([np.zeros((len(bin_centers), n_lam)), A_kappa, np.zeros((len(bin_centers), n_extra_null))])
        C_null = np.vstack([C_lambda_null, C_kappa_null])


        null_kw = dict(bounds=null_bounds, constraints=LinearConstraint(C_null, lb=0, ub=np.inf))

    elif method == "L-BFGS-B":
        opts = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200000, "maxcor": 100}
        null_kw = dict(bounds=null_bounds)

    else:
        opts = {"xatol": 1e-6, "fatol": 1e-3, "maxiter": 10000}
        null_kw = dict(bounds=null_bounds)

    # Null fit. Profile mode adds k as a trailing nuisance
    results = minimize(fun=null_fit_likelihood, x0=x0_null, args=(counts, weights, poly_background, n_lam, N_kappa, bin_info), method=method, options=opts, **null_kw)
    return results.x[:n_lam]
