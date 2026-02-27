#!/usr/bin/env python
# coding: utf-8

# In[273]:


import numpy as np
import matplotlib.pyplot as plt

from scipy.special import loggamma as loggamma


# # The Two Gaussians Problem

# Our signal and background will both be Gaussian. I will choose the background to be centered at -0.5, and the signal to be centered at 0.5. Both will have a standard deviation of 1.
# 
# Making this choice gives a simple form for the likelihood ratio:
# 
# $$
# \frac{P(x | \text{signal})}{P(x | \text{background})} = e^x
# $$
# 
# 

# In[282]:


# Set up
mean = 0.5


def gaussian(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def weight_function(x):

    return np.exp( 0.5 * x)

    # Sigmoid
    return 1.0 / (1.0 + np.exp(-x))
    return  1.0 * np.clip(x, 0, None)


# Plot gaussians at -0.5 and 0.5 with sigma = 1

x = np.linspace(-3, 3, 1000)
gaussian1 = gaussian(x, -mean, 1)
gaussian2 = gaussian(x, mean, 1)

plt.plot(x, gaussian1, label='Background', color='blue')
plt.plot(x, gaussian2, label='Signal', color='red')    

plt.xlabel('Feature $x$')


# # Estimating Kappa
# 
# Because kappa is hard to calculate analyically, for the purpose of this toy we will estimate the "true" kappa with a huge number of samples, then freeze it.

# In[283]:


# generate 1M samples from the background distribution

N_samples = 1000000


samples_b = np.random.normal(-mean, 1, 1000000)
weights_bkg = weight_function(samples_b)

def estimate_kappa(weights):

    w2 = np.mean(weights ** 2)
    w1 = np.mean(weights)
    return w2 / w1

kappa_b = estimate_kappa(weights_bkg)
alpha = kappa_b / np.mean(weights_bkg)
print(np.mean(weights_bkg))

print(f'Estimated kappa for background: {kappa_b}')
print(f'Estimated alpha for background: {alpha}')


# # Test Statistic

# Derived from Eq C21 directly. 

# In[284]:


# Calculate the raw SPD likelihood.
def raw_likelihood(N, lambda_, alpha):

    # Args:
    #     N: The observed number of events
    #     lambda_ : The expected number of events
    #     alpha : The parameter for the background model, = kappa / (expected weight)

    return -(lambda_ / alpha + N / alpha * np.log(lambda_ / alpha)  - loggamma(N / alpha + 1) - np.log(alpha)) * alpha



def test_statistic(N, lambda_, alpha, alpha_alt = None):

    # Null hypothesis:
    null = raw_likelihood(N, lambda_, alpha)

    # Alternative hypothesis: lambda_ = S+B = N
    if alpha_alt is None:
        alpha_alt = alpha
    alternative = raw_likelihood(N, N, alpha_alt)

    return np.maximum(-2 * (null - alternative), 0)


# # Check that the likelihood is sensible

# In[ ]:


B = 100

num_trials = 1000
Nws = []
for i in range(num_trials):

    num_bkg = np.random.poisson(B)
    samples_bkg = np.random.normal(-mean, 1, num_bkg)
    weights_bkg = weight_function(samples_bkg)

    Nw = np.sum(weights_bkg)
    Nws.append(Nw)

# Calculate the likelihoods
likelihoods = []
for Nw in Nws:
    likelihood = np.exp(raw_likelihood(Nw, B, alpha))
    likelihoods.append(likelihood)

# bins = np.linspace(0, 100, 100)
plt.scatter(Nws, likelihoods, alpha=0.5, label='Likelihoods', color='red')
plt.hist(Nws, bins=50, density=True, alpha=0.95, label='Distribution of Nw', histtype="step")
plt.yscale('log')
plt.xlabel('Weighted Counts $N_w$')
plt.ylabel('Likelihood')
plt.legend()


# Print the moments of NW
print(f'Mean of Nw: {np.mean(Nws)}')
print(f'Var of Nw: {np.var(Nws)}')
print(f'3rd cumulant of Nw: {np.mean(Nws**3)}')

print(f'Mean of SPD: {kappa_b/alpha * B}' )
print(f'Var of SPD: {B * kappa_b**2 / alpha }' )
print(f'3rd cumulant of SPD: {B * kappa_b**3 / alpha }' )

# plt.xlim(0, 100)    


# # Run Pseudoexperiments.

# 3 Variants:
# 
# Unlabeled: The original calculation
# Radha: Radha's calculation from Aug 20
# Rikab: Using Eq C21 directly

# In[278]:


num_trials = 1000

# True number of background events
B = 10000

q0s = np.zeros(num_trials)
q0s_radha = np.zeros(num_trials)
q0s_rikab = np.zeros(num_trials)
q0s_rikab2 = np.zeros(num_trials)

for i in range(num_trials):

    num_bkg = np.random.poisson(B)
    samples_bkg = np.random.normal(-mean, 1, num_bkg)
    weights_bkg = weight_function(samples_bkg)

    Nw = np.sum(weights_bkg)
    Bw = B * np.mean(weights_bkg)

    # Use the known background-only kappa
    kappa_b = kappa_b 

    # Get the signal_plus_background kappa
    kappa_s = estimate_kappa(weights_bkg)

    N_eff = Nw / kappa_b
    B_eff = Bw / kappa_b

    q0 = 2 * (N_eff * np.log(N_eff / B_eff) + B_eff - N_eff)
    q0s[i] = np.maximum(q0, 0)

    # ##### Radha's test statistic #####

    mu_s_plus_b = Nw
    mu_b = Bw

    s_s_plus_b = kappa_s
    s_b = kappa_b

    lambda_s_plus_b = mu_s_plus_b / s_s_plus_b
    lambda_b = mu_b / s_b

    x_asimov = Nw

    L_term_1 = (-lambda_s_plus_b + lambda_b) 
    L_term_2 = (x_asimov / s_s_plus_b) * np.log(lambda_s_plus_b ) - (x_asimov / s_b) * np.log(lambda_b)
    L_term_3 = -loggamma(x_asimov / s_s_plus_b + 1) + loggamma(x_asimov / s_b + 1)
    L = 2 * (L_term_1 + L_term_2 + L_term_3)
    q0s_radha[i] = np.maximum(L, 0)

    # ##### Rikab's test statistic #####
    alpha_b = alpha_b
    alpha_sb = kappa_s / np.mean(weights_bkg)
    q0s_rikab[i] = test_statistic(num_bkg, B, alpha_b)
    q0s_rikab2[i] = test_statistic(num_bkg, B, alpha_b, alpha_alt=alpha_sb)
    print(alpha_b, alpha_sb)


# In[279]:


mult_factor = alpha_b
print(alpha_b)
plt.hist(q0s * mult_factor, bins=50, density=True, alpha=0.95, label='Distribution of q0', histtype="step")
plt.hist(q0s_radha * mult_factor, bins=50, density=True, alpha=0.95, label='Radha\'s q0', color='gold', histtype="step")
plt.hist(q0s_rikab * mult_factor, bins=50, density=True, alpha=0.95, label='Rikab\'s q0', color='red', histtype="step")
plt.hist(q0s_rikab2 * mult_factor, bins=50, density=True, alpha=0.95, label='Rikab\'s q0 (2alphas)', color='purple', histtype="step")




print(f'Mean of q0: {np.mean(q0s)}' )

def chi2_dist(x):
    return (1 / (2 * np.sqrt(x))) * np.exp(-x / 2)

x = np.linspace(0, 20, 1000)
plt.plot(x, chi2_dist(x)/2, label='Chi-squared distribution', color='black')
plt.xlabel('q0')
plt.ylabel('Density')
plt.xlim(0, 20)
plt.legend()
plt.yscale('log')


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




