# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 12:24:23 2025

@author: micro
"""

# Einasto-Fit-Hüllkurve basierend auf echten StarSampler-Daten

import numpy as np
import matplotlib.pyplot as plt
import sfw
import star_sampler

# ---------------------------
# Einasto-Profil
# ---------------------------
def einasto_density(r, rho_2, r_2, alpha):
    d_n = 3 / alpha
    exponent = -d_n * ((r / r_2)**alpha - 1)
    exponent = np.clip(exponent, -700, 700)
    return rho_2 * np.exp(exponent)

# ---------------------------
# StarSampler-Mockdaten generieren (mehrfach)
# ---------------------------
params = {
    "a": 5.3, "d": -3.74, "e": 0.948, "Ec": 0.268,
    "rlim": 3.0, "b0": 0, "b1": -14.0, "alp": 1,
    "q": 6.43, "Jb": 0.286,
    "rho": 6.4e7, "rs": 1.0,
    "alpha": 1.0, "beta": 3.0, "gamma": 1.0
}
model = sfw.SFW(**params)

n_samplesets = 10
samplesize = 100
param_sets = []

from scipy.optimize import minimize

# Plummer-Parameter (fest)
r_pl = 0.5

# Fit-Funktion

def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

def mass_enclosed_trapz(r, rho_2, r_2, alpha, npts=100):
    r_arr = np.linspace(1e-4, r, npts)
    rho = einasto_density(r_arr, rho_2, r_2, alpha)
    integrand = 4 * np.pi * r_arr**2 * rho
    G = 4.302e-6  # [kpc M_sun^-1 (km/s)^2]
    return G * np.trapezoid(integrand, r_arr)


def sigma_r_squared_trapz(r, rho_2, r_2, alpha, r_pl):
    nu_r = plummer_density(r, r_pl)
    result = []
    for ri, nu in zip(r, nu_r):
        if nu == 0:
            result.append(0.0)
            continue
        r_arr = np.linspace(ri + 1e-3, 10, 80)
        M_enc_arr = np.array([mass_enclosed_trapz(rj, rho_2, r_2, alpha) for rj in r_arr])
        integrand = plummer_density(r_arr, r_pl) * M_enc_arr / r_arr**2
        integral = np.trapezoid(integrand, r_arr)
        result.append(integral / nu)
    return np.array(result)


def sigma_los(r_proj, rho_2, r_2, alpha, r_pl):
    epsilon = 1e-3
    sigmas = []
    for R in r_proj:
        r3d = np.linspace(R + epsilon, 10, 80)
        delta = r3d**2 - R**2
        valid = delta > 0
        r3d = r3d[valid]
        sigma_r2 = sigma_r_squared_trapz(r3d, rho_2, r_2, alpha, r_pl)
        nu = plummer_density(r3d, r_pl)
        numerator = np.trapezoid(nu * sigma_r2 * r3d / np.sqrt(delta[valid]), r3d)
        denominator = np.trapezoid(nu * r3d / np.sqrt(delta[valid]), r3d)
        sigmas.append(np.sqrt(numerator / denominator))
    return np.array(sigmas)


# ---------------------------
# Binned-Likelihood
# ---------------------------
def log_likelihood_binned(params, r_proj, sigma_obs, sigma_err, r_pl):
    rho_2, r_2, alpha = params
    if rho_2 <= 0 or r_2 <= 0 or not (0.05 <= alpha <= 1.0):
        return -np.inf
    sigma_model = sigma_los(r_proj, rho_2, r_2, alpha, r_pl)
    chi2 = np.sum((sigma_obs - sigma_model)**2 / sigma_err**2)
    return -0.5 * chi2





def fit_sample_set():
    samples = star_sampler.rejection_sample(model, samplesize=samplesize, r_vr_vt=True)
    samples = np.array(samples).T.tolist()
    positions = np.array([s[:3] for s in samples])
    velocities = np.array([s[3:] for s in samples])
    r_proj = np.linalg.norm(positions[:, :2], axis=1)
    v_los = velocities[:, 2]

    bins = np.linspace(0, 2, 10)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    from scipy.stats import binned_statistic
    sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
    n_per_bin, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
    sigma_err = sigma_obs / np.sqrt(n_per_bin)
    valid = (n_per_bin >= 3) & (~np.isnan(sigma_obs))
    r_valid = bin_centers[valid]
    sigma_valid = sigma_obs[valid]
    err_valid = sigma_err[valid]

    if len(r_valid) < 3:
        return None

    neg_logL = lambda p: -log_likelihood_binned(p, r_valid, sigma_valid, err_valid, r_pl)
    result = minimize(neg_logL, [1e7, 0.5, 0.3], bounds=[(1e6, 1e9), (0.05, 5), (0.05, 1)])
    if result.success:
        return result.x
    else:
        return None

# Viele Fits sammeln
for _ in range(n_samplesets):
    p = fit_sample_set()
    if p is not None:
        param_sets.append(p)

param_sets = np.array(param_sets)

# ---------------------------
# Plot Hüllkurve wie Figure 1
# ---------------------------
r_vals = np.logspace(-2, 1, 200)
rho_models = np.array([einasto_density(r_vals, *p) for p in param_sets])

rho_median = np.median(rho_models, axis=0)
rho_lower = np.percentile(rho_models, 16, axis=0)
rho_upper = np.percentile(rho_models, 84, axis=0)

plt.figure(figsize=(6, 5))
plt.fill_between(r_vals, rho_lower, rho_upper, color="C0", alpha=0.3, label="68% Intervall")
plt.plot(r_vals, rho_median, color="C0", label="Median Fit")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("r [kpc]")
plt.ylabel(r"$\rho_{\mathrm{DM}}(r)$ [M$_\odot$/kpc$^3$]")
plt.title("Figure 1: Einasto-Fits aus StarSampler-Mockdaten")
plt.legend()
plt.tight_layout()
plt.show()
