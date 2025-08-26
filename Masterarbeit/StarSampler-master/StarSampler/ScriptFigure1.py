# -*- coding: utf-8 -*-
"""
Created on Mon May 26 11:50:59 2025

@author: micro
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic

# Beispiel: StarSampler-Samples [x, y, z, vx, vy, vz]
# Positionsradius (kpc) und line-of-sight Geschwindigkeit (z-Komponente)
r = np.sqrt(samples[0]**2 + samples[1]**2 + samples[2]**2)
v_los = samples[5]  # vz als LoS-Geschwindigkeit

# Radiale Bins
bins = np.logspace(-1, 0.6, 10)  # 0.1 bis ~4 kpc
bin_centers = 0.5 * (bins[1:] + bins[:-1])

# Mittlere σ_los(r) in Bins berechnen
σ_los, _, _ = binned_statistic(r, v_los, statistic='std', bins=bins)
counts, _, _ = binned_statistic(r, v_los, statistic='count', bins=bins)

# Fehler abschätzen
σ_los_err = σ_los / np.sqrt(2 * (counts - 1))  # Standardfehler

plt.errorbar(bin_centers, σ_los, yerr=σ_los_err, fmt='o')
plt.xlabel("r [kpc]")
plt.ylabel("σ_los(r) [km/s]")
plt.xscale('log')
plt.title("Line-of-sight velocity dispersion")
plt.show()



def sigma_los_model(r_proj, rho_dm_params, tracer_params, anisotropy_params):
    # → Numerische Integration der Jeans-Gleichung über 3D
    # → Rückprojektion auf die Sichtlinie
    # → z. B. via Cappellari 2008, Mamon & Łokas 2005, Walker+09
    return σ_los_model

def rho_einasto(r, rho_2, r_2, alpha):
    """
    Einasto-Profil: Rückgabe der DM-Dichte ρ(r) bei Radius r.
    
    Parameter:
        r      : Radius [kpc]
        rho_2  : Dichte bei r_2 [M_sun/kpc^3]
        r_2    : Skalenradius r_-2 [kpc]
        alpha  : Einasto-Formparameter (z.B. 0.2–0.5 üblich)
    """
    x = r / r_2
    exponent = -(2 / alpha) * (x**alpha - 1)
    return rho_2 * np.exp(exponent)

rho_2_guess = 1e7     # M☉ / kpc³
r_2_guess   = 0.5     # kpc
alpha_guess = 0.3     # typischer Wert für Zwerggalaxien

# Radius-Array definieren: 0.01 bis 10 kpc (logarithmisch verteilt)
r_array = np.logspace(-2, 1, 100)  # 0.01–10 kpc

from scipy.optimize import minimize
r_plot = np.logspace(-2, 1, 100)
rho_plot = rho_einasto(r_array, rho_2_guess, r_2_guess, alpha_guess)
plt.plot(r_plot, rho_plot)
plt.xscale('log')
plt.yscale('log')
plt.xlabel("r [kpc]")
plt.ylabel("ρ_DM(r) [M☉ / kpc³]")












