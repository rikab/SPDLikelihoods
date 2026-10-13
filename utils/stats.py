import numpy as np

from scipy.special import loggamma as loggamma
from scipy.special import eval_legendre
from scipy.optimize import minimize, LinearConstraint, curve_fit, NonlinearConstraint, brentq


_max_inf_attempts = 100

def clip_weights(weights, gamma_ratio=1.1, return_params=False):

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

    scale = weights.mean() / clipped.mean()
    clipped = clipped * scale

    # print the skewness ratio again
    w3 = np.mean(clipped**3)
    w2 = np.mean(clipped**2)
    w1 = np.mean(clipped)

    print("clipped ratio: ", w3 * w1 / w2**2)

    # the map min(w, cutoff) * scale, so other weights (the template) can be sent through it
    if return_params:
        return clipped, cutoff, scale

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

# Pearson chi2 per dof floored at 1
def gamma(data_counts, lambdas, kappa, n_params):

    pearson = np.sum((data_counts - lambdas)**2 / (kappa * lambdas))
    return max(1.0, pearson / (len(data_counts) - n_params))

def estimate_kappa(weights):
    return np.mean(weights**2) / np.mean(weights)


def gamma(data_counts, lambdas, kappa, n_params):

    pearson = np.sum((data_counts - lambdas)**2 / (kappa * lambdas))
    return max(1.0, pearson / (len(data_counts) - n_params))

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


def ATLAS_bkg_7(coeffs, x):
    p0, p1, p2, p3, p4, p5 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000. 
    return p0 * (1 - xx)**p1 / (xx**(p2 + p3*np.log(xx) + p4*np.log(xx)**2)) + p5

def ATLAS_bkg_8(coeffs, x):
    p0, p1, p2, p3, p4, p5, p6 = coeffs
    SB_WIDTH = SB_HIGH - SB_LOW
    xx = (SB_LOW + SB_WIDTH * (x + 1) / 2) / 13000. 
    return p0 * (1 - xx)**p1 / (xx**(p2 + p3*np.log(xx) + p4*np.log(xx)**2+ p6*np.log(xx)**3)) + p5

def exp_poly_background(coeffs, x):
    # last coefficient is an additive constant, the rest are Legendre coefficients in the exponent
    *poly_coeffs, c = coeffs
    return np.exp(legendre_basis(len(poly_coeffs), x) @ np.asarray(poly_coeffs)) + c





def atlas_loglinear_seed(lambda_fn, bin_centers, counts, middle_bin_indices, N_lambda=5):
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

    elif lambda_fn == ATLAS_bkg_7:
        x0 = [np.mean(counts), 100, 10, 1, 0, 0]
        # additive offset p5 >= 0, otherwise L-BFGS-B can drive lambda negative where the likelihood is unphysical
        bounds = [(0.0, None), (0.0, None), (None, None), (None, None), (None, None), (0.0, None)]

    elif lambda_fn == ATLAS_bkg_8:
        # param order: p0, p1, p2, p3, p4, p5 (offset), p6 (log^3 coefficient)
        x0 = [np.mean(counts), 100, 10, 1, 0, 0, 0]
        # additive offset p5 >= 0, otherwise L-BFGS-B can drive lambda negative where the likelihood is unphysical
        bounds = [(0.0, None), (0.0, None), (None, None), (None, None), (None, None), (0.0, None), (None, None)]

    elif lambda_fn == exp_poly_background:
        # log-linear least squares on the sideband, N_lambda + 1 Legendre coefficients, plus a trailing additive constant seeded at 0
        n_coeffs = N_lambda + 1
        A = legendre_basis(n_coeffs, bin_centers[sb_mask])
        x0 = list(np.linalg.lstsq(A, np.log(counts_m), rcond=None)[0]) + [0.0]
        # additive constant >= 0 so lambda stays positive
        bounds = [(None, None)] * n_coeffs + [(0.0, None)]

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
prefit_iter = 100000





# Perform the minimizations. 
def calc_test_statistic(
        data, 
        weights, 
        bin_info, 
        null_x0=None, 
        method="SLSQP", 
        #method="L-BFGS-B",
        N_lambda=0, 
        N_kappa=0, 
        kmode="fixed", 
        pin_kappa=True,
        lambda_fn=None, 
        lambda_x0=None, 
        lambda_bounds=None,
        debug=False,
        trial=0,
        name="",
        mu=None,
        one_sr_bin=True
        ):

    # fit-start perturbations draw from here, the global RNG belongs to the toy generation
    fit_rng = np.random.RandomState(trial + 1)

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
        lambda_x0, lambda_bounds = atlas_loglinear_seed(lambda_fn, bin_centers, counts, middle_bin_indices, N_lambda)
      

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
            _x = bin_centers[sb_mask]
            _y = counts[sb_mask]
            _finite_mask = np.isfinite(_x) & np.isfinite(_y)
            _x = _x[_finite_mask]
            _y = _y[_finite_mask]
            while not _pre_fit_success:
                try:
                    popt, _ = curve_fit(pre_fit_func, _x, _y, p0=_p0, bounds=[cf_lower, cf_upper], method='trf', max_nfev=prefit_iter)
                    _pre_fit_success = True
                except (RuntimeError, ValueError):
                    _n_pre_attempts += 1
                    if _n_pre_attempts >= _max_pre_attempts:
                        print(f"[DEBUG] Pre-fit curve_fit failed after {_max_pre_attempts} attempts — using last p0 as seed.")
                        popt = _p0
                        break
                    _p0 = [v * (1 + 0.1 * fit_rng.randn()) for v in _p0]
        else:
            popt, _ = curve_fit(pre_fit_func, bin_centers[sb_mask], counts[sb_mask], p0=p0, bounds=[cf_lower, cf_upper],  method='trf', max_nfev=prefit_iter)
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
        opts = {"ftol": 1e-12, "maxiter": 100000}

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
                x0_null = [v * (1 + 0.1 * fit_rng.randn()) for v in x0_null]
    
    else:  
        result_null_t = minimize(fun=null_fun, x0=x0_null, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **null_kw)

    def _null_ok(r):
        return not (np.isinf(r.fun) or np.isnan(r.fun))

    # Null multi-start (mirrors the alt): perturbed seeds around the prefit, keep the lowest -2L
    if REPEAT_FITS:
        if debug:
            print(f"[null fit] seed 0: prefit, success={result_null_t.success}, status={result_null_t.status}, -2L={result_null_t.fun:.4f}, msg={result_null_t.message}")
        _null_best_label = "prefit (idx 0)"
        for _i in range(5):
            _s = [v * (1 + 0.1 * np.random.randn()) for v in x0_null]
            _r = minimize(fun=null_fun, x0=_s, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **null_kw)
            if debug:
                print(f"[null fit] seed {_i + 1}: random {_i + 1}, success={_r.success}, status={_r.status}, -2L={_r.fun:.4f}, msg={_r.message}")
            if _null_ok(_r) and (not _null_ok(result_null_t) or _r.fun < result_null_t.fun):
                result_null_t = _r
                _null_best_label = f"random {_i + 1} (idx {_i + 1})"
        if debug:
            print(f"[null fit] best seed: {_null_best_label}, -2L = {result_null_t.fun:.4f}")

    if not result_null_t.success:
        print(f"[WARN null fit] {name} trial {trial}: status={result_null_t.status}, msg={result_null_t.message}, -2L={result_null_t.fun}")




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
                _seed = [v * (1 + 0.5 * fit_rng.randn()) for v in _seed]

        _rng_seeds = [
            [v * (1 + 0.5 * fit_rng.randn()) for v in params0_alt]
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

    # per bin rates and kappas at the alt fit
    alt_lambdas = np.array(lambda_fn(alt_lambda_coeffs, bin_centers), dtype=float)
    alt_lambdas[middle_bin_indices] += result_alt_t.x[n_lam + n_alp]
    alt_kappas = np.ones_like(alt_lambdas) if weights is None else legendre_basis(n_alp, bin_centers) @ result_alt_t.x[n_lam : n_lam + n_alp]
    alt_kappas[middle_bin_indices] /= (1 + alt_k)

    # SR collapsed into one bin as in the likelihood
    if one_sr_bin:
        sideband_bins = np.setdiff1d(np.arange(len(bin_centers)), middle_bin_indices)
        sr_lambdas = alt_lambdas[middle_bin_indices]
        sr_kappas = alt_kappas[middle_bin_indices]
        sr_lambda = np.sum(sr_lambdas)
        sr_kappa = np.sum(sr_lambdas * sr_kappas) / sr_lambda if sr_lambda > 0 else np.mean(sr_kappas)
        gamma_counts = np.append(counts[sideband_bins], np.sum(counts[middle_bin_indices]))
        gamma_lambdas = np.append(alt_lambdas[sideband_bins], sr_lambda)
        gamma_kappas = np.append(alt_kappas[sideband_bins], sr_kappa)
    else:
        gamma_counts = counts
        gamma_lambdas = alt_lambdas
        gamma_kappas = alt_kappas

    # Pearson chi2 per dof over the bins of the fit
    n_params =   n_lam + 1
    if (weights is not None):
        n_params += (n_alp + 1) 
    gamma_alt = gamma(gamma_counts, gamma_lambdas, gamma_kappas, n_params)

    

    # per bin rates and kappas at the alt fit
    alt_lambdas = np.array(lambda_fn(alt_lambda_coeffs, bin_centers), dtype=float)
    alt_lambdas[middle_bin_indices] += result_alt_t.x[n_lam + n_alp]
    alt_kappas = np.ones_like(alt_lambdas) if weights is None else legendre_basis(n_alp, bin_centers) @ result_alt_t.x[n_lam : n_lam + n_alp]
    alt_kappas[middle_bin_indices] /= (1 + alt_k)

    # SR collapsed into one bin as in the likelihood
    if one_sr_bin:
        sideband_bins = np.setdiff1d(np.arange(len(bin_centers)), middle_bin_indices)
        sr_lambdas = alt_lambdas[middle_bin_indices]
        sr_kappas = alt_kappas[middle_bin_indices]
        sr_lambda = np.sum(sr_lambdas)
        sr_kappa = np.sum(sr_lambdas * sr_kappas) / sr_lambda if sr_lambda > 0 else np.mean(sr_kappas)
        gamma_counts = np.append(counts[sideband_bins], np.sum(counts[middle_bin_indices]))
        gamma_lambdas = np.append(alt_lambdas[sideband_bins], sr_lambda)
        gamma_kappas = np.append(alt_kappas[sideband_bins], sr_kappa)
    else:
        gamma_counts = counts
        gamma_lambdas = alt_lambdas
        gamma_kappas = alt_kappas

    # Pearson chi2 per dof over the bins of the fit
    gamma_alt = gamma(gamma_counts, gamma_lambdas, gamma_kappas, n_lam + 1 + (n_alp if weights is not None else 0))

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
                 "t": t,
                 "gamma": gamma_alt,
                 "t_prime": t / gamma_alt}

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

    popt, _ = curve_fit(pre_fit_func, bin_centers[sb_mask], counts[sb_mask], p0=p0, bounds=[cf_lower, cf_upper], method='trf', max_nfev=prefit_iter)
    lambda_x0 = list(popt)

    kappa_x0 = [kappa_pin] + [0.0] * N_kappa
    x0_null = lambda_x0 + kappa_x0

    # Bounds. kappa is pinned by equal bounds, fixed kmode drops the trailing k
    kappa_bounds = [(kappa_pin, kappa_pin)] + [(0.0, 0.0)] * N_kappa
    null_bounds = lambda_bounds + kappa_bounds

    # Minimizer options
    if method == "SLSQP":
        opts = {"ftol": 1e-12, "maxiter": 100000}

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
