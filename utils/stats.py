import numpy as np

from scipy.special import loggamma as loggamma
from scipy.special import eval_legendre
from scipy.optimize import minimize
from scipy.optimize import LinearConstraint
from scipy.optimize import NonlinearConstraint
from scipy.optimize import brentq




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


# #################################
# ########## BACKGROUNDS ##########
# #################################

# Unnormalized Legendre basis (P_0=1, so c_0 = physical rate)
def legendre_basis(n, x):

    return np.column_stack([eval_legendre(j, x) for j in range(n)])

def poly_background(coeffs, x):

    return legendre_basis(len(coeffs), x) @ np.asarray(coeffs)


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


# Perform the minimizations. 
def calc_test_statistic(data, weights, bin_info, null_x0=None, method="SLSQP", N_lambda=0, N_kappa=0, kmode="fixed", pin_kappa=True, lambda_fn=None, lambda_x0=None, lambda_bounds=None):

    n_alp = N_kappa + 1

    bin_centers = bin_info["bin_centers"]
    bins = bin_info["bins"]
    middle_bin_indices = bin_info["middle_bin_indices"]
    middle_bin_edges = bin_info["middle_bin_edges"]

    # k handling: fixed drops k, free profiles it in the alt only, profile in both
    alt_has_k = (kmode != "fixed")
    profile_null_k = (kmode == "profile")

    # null_x0 is (B, kappa), only B is used, as the seed for the Legendre constant term
    if null_x0 is None:
        null_x0 = (0, 1)

    # Legendre default, otherwise the lambda seed is a list or a function of null_x0
    legendre_lambda = lambda_fn is None
    if legendre_lambda:
        lambda_fn = poly_background
        lambda_x0 = [null_x0[0]] + [0.0] * N_lambda
        lambda_bounds = [(0.0, None)] + [(None, None)] * N_lambda
    elif callable(lambda_x0):
        lambda_x0 = list(lambda_x0(null_x0))
    else:
        lambda_x0 = list(lambda_x0)

    # lambda parameter count comes from the seed, unbounded by default
    n_lam = len(lambda_x0)
    if lambda_bounds is None:
        lambda_bounds = [(None, None)] * n_lam

    # scale from the sideband moment ratio, never fit inside the SPD
    if weights is not None:
        sb_mask = (data[:, 0] < middle_bin_edges[0]) | (data[:, 0] > middle_bin_edges[-1])
        sb_sum = np.sum(weights[sb_mask])
        kappa_pin = np.sum(weights[sb_mask]**2) / sb_sum if sb_sum > 0 else 1.0
    else:
        kappa_pin = 1.0

    # Initial guess: lambda seed, kappa pinned
    kappa_x0 = [kappa_pin] + [0.0] * N_kappa
    x0_null = lambda_x0 + kappa_x0

    # profiling the null adds a trailing k seed
    if profile_null_k:
        x0_null = x0_null + [-0.01]

    counts = np.histogram(data[:, 0], bins=bins, weights=weights)[0]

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
    result_null_t = minimize(fun=null_fun, x0=x0_null, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **null_kw)

    # seed lambdaS at the observed SR excess
    null_sr_background = np.sum(lambda_fn(result_null_t.x[:n_lam], bin_centers)[middle_bin_indices])
    observed_sr = np.sum(counts[middle_bin_indices])
    lambdaS_seed = max((observed_sr - null_sr_background) / len(middle_bin_indices), 0.0)

    # Alt fit, seeded from null result. Drop the k seed when k is fixed
    if not alt_has_k:
        params0_alt = list(result_null_t.x) + [lambdaS_seed]
        alt_fun = alt_fit_likelihood_fixedk
    elif profile_null_k:
        # insert lambdaS before the null's profiled k
        params0_alt = list(result_null_t.x[:n_lam + n_alp]) + [lambdaS_seed, result_null_t.x[-1]]
        alt_fun = alt_fit_likelihood
    else:
        params0_alt = list(result_null_t.x) + [lambdaS_seed, -.01]
        alt_fun = alt_fit_likelihood
    result_alt_t = minimize(fun=alt_fun, x0=params0_alt, args=(counts, weights, lambda_fn, n_lam, N_kappa, bin_info), method=method, options=opts, **alt_kw)

    # Format results
    null_m2L = result_null_t.fun
    alt_m2L = result_alt_t.fun
    null_lambda_coeffs = result_null_t.x[:n_lam]
    alt_lambda_coeffs = result_alt_t.x[:n_lam]

    # k is 0 when the alt drops it, otherwise read off the last alt parameter
    alt_k = result_alt_t.x[n_lam + n_alp + 1] if alt_has_k else 0.0

    # profiled null k, 0 when the null pins it
    null_k = result_null_t.x[-1] if profile_null_k else 0.0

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
                 "t": null_m2L - alt_m2L}

    t = null_m2L - alt_m2L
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
    bin_SB_left = np.linspace(SB_LEFT, SR_LEFT, N_SB_LEFT_BINS+1)
    bins_SB_right = np.linspace(SR_RIGHT, SB_RIGHT, N_SB_RIGHT_BINS+1)
    bins = np.concatenate([bin_SB_left, bins_SB_right])
    bin_centers = 0.5*np.concatenate([bin_SB_left[1:] + bin_SB_left[:-1], bins_SB_right[1:] + bins_SB_right[:-1]])
    counts = np.concatenate([np.histogram(data, bins=bin_SB_left)[0],np.histogram(data, bins=bins_SB_right)[0]])
    null_x0 = (np.mean(counts),0,0,0,0,0,0,0,0,0,0) # todo don't hardcode this
    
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

    if null_x0 is None:
        null_x0 = (0, 1)
    kappa_pin = 1.0

    # Initial guess: constant polynomial, lambda seeded from null_x0, kappa pinned
    lambda_x0 = [null_x0[0]] + [0.0] * N_lambda
    kappa_x0 = [kappa_pin] + [0.0] * N_kappa
    x0_null = lambda_x0 + kappa_x0

    # Bounds. kappa is pinned by equal bounds, fixed kmode drops the trailing k
    lambda_bounds = [(0.0, None)] + [(None, None)] * N_lambda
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
