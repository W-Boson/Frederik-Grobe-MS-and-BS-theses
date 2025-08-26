# -*- coding: utf-8 -*-
"""
Created on Sat May 31 14:03:12 2025

@author: micro
"""

# Binned sigma_los-Likelihood zur Jeans-Analyse aus Mock-Daten

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic
from scipy.optimize import minimize

# ---------------------------
# Einasto- & Plummer-Profile
# ---------------------------
def einasto_density(r, rho_2, r_2, alpha):
    d_n = 3 / alpha
    exponent = -d_n * ((r / r_2)**alpha - 1)
    exponent = np.clip(exponent, -700, 700)
    return rho_2 * np.exp(exponent)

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

# ---------------------------
# Beispiel-Daten (Mock-Sample)
# ---------------------------

import pandas as pd

# Datei einlesen
df = pd.read_csv("table_keck_v2.csv")

# Koordinaten des Zentrums von Ursa Minor in Grad
ra0_deg = (15 + 9/60 + 7.7/3600) * 15          # 15h09m07.7s → Grad
dec0_deg = 67 + 13/60 + 4/3600                 # 67°13′04″

# RA/Dec-Spalten extrahieren und bereinigen
ra = df[' ra'].astype(float).to_numpy()
dec = df[' dec'].astype(float).to_numpy()

# Kleine-Winkel-Approximation zur Winkelabstandsberechnung
delta_ra = (ra - ra0_deg) * np.cos(np.radians(dec0_deg))  # in Grad
delta_dec = dec - dec0_deg
delta_deg = np.sqrt(delta_ra**2 + delta_dec**2)           # Abstand in Grad
delta_arcmin = delta_deg * 60                             # in Bogenminuten

# Umrechnung in projizierte kpc (angenommen: 1 arcmin ≈ 0.03 kpc)
r_proj = delta_arcmin * 0.03  # [kpc]

# Mitgliedschaftsmaske
members = df[' mem_dsph'].astype(str).str.strip() == "1.00"

# Relevante Arrays extrahieren
r_proj = r_proj[members]
v_los = df.loc[members, ' vlos'].astype(float).to_numpy()
dv_los = df.loc[members, ' vlos_error'].astype(float).to_numpy()

# Ergebnis prüfen (Beispielausgabe)
print("Anzahl Mitglieder:", len(r_proj))
print("Beispielwerte r_proj:", r_proj[:5])
print("Beispielwerte v_los:", v_los[:5])
print("Beispielwerte dv_los:", dv_los[:5])


# Nur Mitglieder
members = df[' mem_dsph'].astype(str).str.strip() == "1.00"

# RA/Dec der Mitglieder (um den Plot zu zentrieren)
ra_members = df.loc[members, ' ra'].astype(float)
dec_members = df.loc[members, ' dec'].astype(float)

# Mittelpunkt (Zentrum)
ra0 = ra0_deg
dec0 = dec0_deg

# Plot in relativen Koordinaten (zentrisch auf Ursa Minor)
delta_ra_plot = (ra_members - ra0) * np.cos(np.radians(dec0)) * 60  # in arcmin
delta_dec_plot = (dec_members - dec0) * 60                          # in arcmin

# Plot erstellen
plt.figure(figsize=(6, 6))
plt.scatter(delta_ra_plot, delta_dec_plot, s=5, alpha=0.5, color='purple')
plt.axhline(0, color='gray', lw=0.5, ls='--')
plt.axvline(0, color='gray', lw=0.5, ls='--')
plt.gca().invert_xaxis()  # RA-Achse invertieren wie üblich in Astronomie

plt.xlabel("ΔRA [arcmin]")
plt.ylabel("ΔDec [arcmin]")
plt.title("Ursa Minor: Sternpositionen relativ zum Zentrum")
plt.axis("equal")
plt.tight_layout()
plt.show()



# ---------------------------
# Binning der Daten
# ---------------------------
bins = np.linspace(0, 1.25, 15)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
n_per_bin, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
sigma_err = sigma_obs / np.sqrt(n_per_bin)

valid = (n_per_bin >= 3) & (~np.isnan(sigma_obs))

r_proj_valid = bin_centers[valid]
sigma_obs_valid = sigma_obs[valid]
sigma_err_valid = sigma_err[valid]

# ---------------------------
# Fit durchführen
# ---------------------------
r_pl = 0.5
start_params = [1e7, 0.5, 0.3]
neg_logL = lambda p: -log_likelihood_binned(p, r_proj_valid, sigma_obs_valid, sigma_err_valid, r_pl)
result = minimize(neg_logL, start_params, bounds=[(1e6, 1e9), (0.01, 5), (0.05, 3)])
print("Gefittete Parameter:", result.x)

# ---------------------------
# Plotten
# ---------------------------

# ---------------------------
# Figure 1: Dichteprofil aus Fit
# ---------------------------
r_vals = np.logspace(-2, 1, 100)
rho_vals = einasto_density(r_vals, *result.x)

plt.figure(figsize=(6, 5))
plt.plot(r_vals, rho_vals, label="rekonstruiert")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("r [kpc]")
plt.ylabel(r"$\rho_{\mathrm{DM}}(r)$ [M$_\odot$/kpc$^3$]")
plt.title("Figure 1: DM-Dichteprofil aus Binned-Likelihood")
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------
# Figure 2: sigma_los(r) Profil
# ---------------------------

r_fine = np.linspace(0.05, 1.25, 100)
plt.errorbar(r_proj_valid, sigma_obs_valid, yerr=sigma_err_valid, fmt='o', label="Bins")
plt.plot(r_fine, sigma_los(r_fine, *result.x, r_pl), label="Modell-Fit")
plt.xlabel("r [kpc]")
plt.ylabel(r"$\sigma_{los}(r)$ [km/s]")
plt.title("LoS-Geschwindigkeit: Binned Likelihood")
plt.legend()
plt.tight_layout()
plt.show()

