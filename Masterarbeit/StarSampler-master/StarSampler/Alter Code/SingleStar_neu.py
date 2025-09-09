# -*- coding: utf-8 -*-
"""
Created on Fri May 30 11:54:00 2025

@author: micro
"""

# Optimierter StarSampler-Fit mit trapz + Memoization

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize

# ---------------------------
# Einasto- & Plummer-Profile
# ---------------------------
def einasto_density(r, rho_2, r_2, alpha):
    d_n = 3 / alpha
    exponent = -d_n * ((r / r_2)**alpha - 1)
    exponent = np.clip(exponent, -700, 700)  # Vermeidet underflow
    return rho_2 * np.exp(exponent)

def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

# ---------------------------
# Mass enclosed via trapz
# ---------------------------
def mass_enclosed_trapz(r, rho_2, r_2, alpha, npts=100):
    r_arr = np.linspace(1e-4, r, npts)
    rho = einasto_density(r_arr, rho_2, r_2, alpha)
    integrand = 4 * np.pi * r_arr**2 * rho
    return np.trapz(integrand, r_arr)

# ---------------------------
# sigma_r^2 via trapz
# ---------------------------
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
        integral = np.trapz(integrand, r_arr)
        result.append(integral / nu)
    return np.array(result)

# ---------------------------
# sigma_los mit trapz
# ---------------------------
def sigma_los_model(r_proj, dm_params, tracer_params, anisotropy_params):
    rho_2, r_2, alpha = dm_params
    r_pl = tracer_params['r_plummer']
    epsilon = 1e-3
    sigmas = []
    for R in r_proj:
        r3d = np.linspace(R + epsilon, 10, 80)
        delta = r3d**2 - R**2
        valid = delta > 0
        r3d = r3d[valid]
        sigma_r2 = sigma_r_squared_trapz(r3d, rho_2, r_2, alpha, r_pl)
        nu = plummer_density(r3d, r_pl)
        numerator = np.trapz(nu * sigma_r2 * r3d / np.sqrt(delta[valid]), r3d)
        denominator = np.trapz(nu * r3d / np.sqrt(delta[valid]), r3d)
        sigmas.append(np.sqrt(numerator / denominator))
    return np.array(sigmas)

# ---------------------------
# Memoisierte sigma_los-Funktion
# ---------------------------
def memoized_sigma_los(r_vals, dm_params, tracer_params, anisotropy_params, cache):
    sigma_vals = []
    for r in r_vals:
        key = (round(float(r), 4), *dm_params)
        if key in cache:
            sigma = cache[key]
        else:
            sigma = sigma_los_model([r], dm_params, tracer_params, anisotropy_params)[0]
            cache[key] = sigma
        sigma_vals.append(sigma)
    return np.array(sigma_vals)

# ---------------------------
# Einzelstern-Likelihood mit Cache
# ---------------------------
def log_likelihood(dm_params, r, v_los, dv, tracer_params, anisotropy_params, cache):
    sigma_model = memoized_sigma_los(r, dm_params, tracer_params, anisotropy_params, cache)
    var_tot = sigma_model**2 + np.array(dv)**2
    return np.sum(norm.logpdf(v_los, loc=0.0, scale=np.sqrt(var_tot)))

# ---------------------------
# Beispiel mit StarSampler-Mockdaten
# ---------------------------
import sfw
import star_sampler

params = {
    "a": 5.3, "d": -3.74, "e": 0.948, "Ec": 0.268,
    "rlim": 3.0, "b0": 0, "b1": -14.0, "alp": 1,
    "q": 6.43, "Jb": 0.286,
    "rho": 6.4e7, "rs": 1.0,
    "alpha": 1.0, "beta": 3.0, "gamma": 1.0
}
model = sfw.SFW(**params)
samples = star_sampler.rejection_sample(model, samplesize=20, r_vr_vt=True)

plt.scatter(samples[0], samples[1], s=1, alpha=0.5)
plt.xlabel("x (kpc)")
plt.ylabel("y (kpc)")
plt.title("Mock-Sternverteilung – Cusp I Modell")
plt.axis('equal')
plt.show()

samples = np.array(samples).T.tolist()
r_samples = np.array([np.linalg.norm(s[:3]) for s in samples])
v_los_samples = np.array([s[5] for s in samples])
dv_samples = np.full_like(v_los_samples, 1.0)

# ---------------------------
# Parameter-Fit mit Cache
# ---------------------------
r_pl = 0.5
start_params = [1e7, 0.5, 0.3]
tracer_params = {"r_plummer": r_pl}
anisotropy_params = {"beta": 0.0}
cache = {}
neg_logL = lambda p: -log_likelihood(p, r_samples, v_los_samples, dv_samples, tracer_params, anisotropy_params, cache)

fit_result = minimize(neg_logL, start_params, method="Powell", bounds=[(1e6, 1e9), (0.3, 5), (0.15, 0.5)])
if not fit_result.success:
    print("⚠️ Fit fehlgeschlagen:", fit_result.message)
    exit()
else:
    best_fit_params = fit_result.x
    print("✅ Gefittete Parameter (rho_2, r_2, alpha):", best_fit_params)
