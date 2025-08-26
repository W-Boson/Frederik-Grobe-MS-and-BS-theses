# -*- coding: utf-8 -*-
"""
Created on Mon May 26 16:33:04 2025

@author: micro
"""

# StarSampler-Analyse: Figure-1 & Figure-2-artige Plots

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.stats import norm
from scipy.optimize import minimize

# ---------------------------
# Einasto- & Plummer-Profile
# ---------------------------
def einasto_density(r, rho_2, r_2, alpha):
    d_n = 3 / alpha #3 oder 2??
    exponent = -d_n * ((r / r_2)**alpha - 1)
    exponent = np.clip(exponent, -700, 700)  # vermeidet underflow
    return rho_2 * np.exp(exponent)

def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

def mass_enclosed(r, rho_2, r_2, alpha):
    integrand = lambda x: 4 * np.pi * x**2 * einasto_density(x, rho_2, r_2, alpha)
    return np.array([quad(integrand, 0, ri, epsabs=1e-4)[0] for ri in r])

# ---------------------------
# Jeans-Gleichung (isotrop)
# ---------------------------
def sigma_r_squared(r, rho_2, r_2, alpha, r_pl):
    def integrand(rp, r_val):
        nu = plummer_density(rp, r_pl)
        M_enc = quad(lambda x: 4 * np.pi * x**2 * einasto_density(x, rho_2, r_2, alpha), 0, rp, epsabs=1e-4)[0]
        return nu * M_enc / rp**2

    nu_r = plummer_density(r, r_pl)
    result = np.array([quad(integrand, ri, np.inf, args=(ri,), epsabs=1e-4)[0] / nu_r[i] for i, ri in enumerate(r)])
    return result

# Projektierte Dispersion
def sigma_los(r_proj, rho_2, r_2, alpha, r_pl):
    def integrand(R):
        epsilon = 1e-3
        r3d = np.linspace(R + epsilon, 10, 100)
        sigma_r2 = sigma_r_squared(r3d, rho_2, r_2, alpha, r_pl)
        nu = plummer_density(r3d, r_pl)
        integrand_vals = nu * sigma_r2 * r3d / np.sqrt(r3d**2 - R**2)
        numerator = np.trapezoid(integrand_vals, r3d)
        denom_vals = nu * r3d / np.sqrt(r3d**2 - R**2)
        denominator = np.trapezoid(denom_vals, r3d)
        return numerator / denominator

    return np.array([integrand(R) for R in r_proj])

# ---------------------------
# Einzelstern-Likelihood
# ---------------------------
def log_likelihood(params, r, v_los, dv, r_pl):
    rho_2, r_2, alpha = params
    if rho_2 <= 0 or r_2 <= 0 or not (0.05 <= alpha <= 1.0):
        return -np.inf  # unphysikalische Parameter ausschließen
    sigma_model = sigma_los(r, rho_2, r_2, alpha, r_pl)
    var_tot = sigma_model**2 + dv**2
    return np.sum(norm.logpdf(v_los, loc=0.0, scale=np.sqrt(var_tot)))

# ---------------------------
# Beispiel mit StarSampler-Mockdaten
# ---------------------------
import sfw
import star_sampler

# 1. Parameter definieren (aus "Cusp I")
params = {
    "a": 5.3, "d": -3.74, "e": 0.948, "Ec": 0.268,
    "rlim": 3.0, "b0": 0, "b1": -14.0, "alp": 1,
    "q": 6.43, "Jb": 0.286,
    "rho": 6.4e7, "rs": 1.0,
    "alpha": 1.0, "beta": 3.0, "gamma": 1.0
}

# 2. Modell erstellen
model = sfw.SFW(**params)

# 3. Sterne samplen (z. B. 1000)
samples = star_sampler.rejection_sample(model, samplesize=20, r_vr_vt=True)

# 4. Visualisierung (Positionen)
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
# Parameter-Fit
# ---------------------------

r_pl = 0.5  # Fixiertes Plummer-Profil (könnte auch gefittet werden)
start_params = [1e7, 0.5, 0.3]  # Startwerte: rho_2, r_2, alpha
neg_logL = lambda p: -log_likelihood(p, r_samples, v_los_samples, dv_samples, r_pl)
fit_result = minimize(neg_logL, start_params, bounds=[(1e6, 1e9), (0.05, 5), (0.05, 1)])
if not fit_result.success:
    print("⚠️ Fit fehlgeschlagen:", fit_result.message)
    exit()  # oder return, je nach Kontext
else:
    best_fit_params = fit_result.x
    print("✅ Gefittete Parameter (rho_2, r_2, alpha):", best_fit_params)

# ---------------------------
# Figure 1: DM-Dichteprofil
# ---------------------------
r_vals = np.logspace(-2, 1, 100)
rho_vals = einasto_density(r_vals, *best_fit_params)

plt.figure(figsize=(6, 5))
plt.plot(r_vals, rho_vals, label="rekonstruiert")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("r [kpc]")
plt.ylabel("r $\\rho_{DM}(r)$ [M$_\\odot$/kpc$^3$]")
plt.title("Figure 1: Dunkle-Materie-Dichteprofil")
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------
# Figure 2: sigma_los(r) Profil
# ---------------------------
r_proj_vals = np.linspace(0.05, 2, 20)
sigma_vals = sigma_los(r_proj_vals, *best_fit_params, r_pl)

plt.figure(figsize=(6, 5))
plt.plot(r_proj_vals, sigma_vals, label="r$\\sigma_{los}(r)$ (Modell)")
plt.scatter(r_samples, v_los_samples, s=10, alpha=0.3, label="Mock-Daten")
plt.xlabel("r [kpc]")
plt.ylabel("r$\\sigma_{los}(r)$ [km/s]")
plt.title("Figure 2: Linien-of-Sight-Geschwindigkeit")
plt.legend()
plt.tight_layout()
plt.show()
