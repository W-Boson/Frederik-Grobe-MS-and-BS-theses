# -*- coding: utf-8 -*-
"""
Created on Tue Jun 24 11:01:58 2025

@author: micro
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import binned_statistic
import sfw
import star_sampler

# =====================
# Einasto- & Plummer-Profil
# =====================

def einasto_density(r, rho_2, r_2, alpha):
    d_n = 3 / alpha
    exponent = -d_n * ((r / r_2)**alpha - 1)
    exponent = np.clip(exponent, -700, 700)
    rho = rho_2 * np.exp(exponent)
    return np.where(np.isfinite(rho), rho, 0.0)

def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

def mass_enclosed_trapz(r, rho_2, r_2, alpha):
    G = 4.302e-6
    r_arr = np.linspace(1e-4, r, 100)
    integrand = 4 * np.pi * r_arr**2 * einasto_density(r_arr, rho_2, r_2, alpha)
    return G * np.trapezoid(integrand, r_arr)

def sigma_r_squared_trapz(r, rho_2, r_2, alpha, r_pl):
    result = []
    for ri in r:
        r_arr = np.linspace(ri + 1e-3, 10, 80)
        nu = plummer_density(ri, r_pl)
        M_enc_arr = np.array([mass_enclosed_trapz(rj, rho_2, r_2, alpha) for rj in r_arr])
        integrand = plummer_density(r_arr, r_pl) * M_enc_arr / r_arr**2
        integral = np.trapezoid(integrand, r_arr)
        result.append(integral / nu)
    return np.array(result)

def sigma_los_model(r_proj, rho_2, r_2, alpha, r_pl):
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



# =====================
# Robuste Likelihood
# =====================
def log_likelihood_binned(params, r_bin, sigma_obs, sigma_err, r_pl):
    rho_2, r_2, alpha = params
    
    # Unphysikalische Parameterbereiche ausschließen
    if rho_2 <= 0 or r_2 <= 0 or not (0.05 <= alpha <= 1.0):
        print(f"⚠️ Unphysikalische Parameter: rho_2={rho_2}, r_2={r_2}, alpha={alpha}")
        return -np.inf

    sigma_model = sigma_los_model(r_bin, rho_2, r_2, alpha, r_pl)

    if np.any(np.isnan(sigma_model)) or np.any(~np.isfinite(sigma_model)):
        print("⚠️ Ungültige Werte in sigma_model")
        print("   sigma_model =", sigma_model)
        return -np.inf

    chi2 = np.sum(((sigma_obs - sigma_model) / sigma_err)**2)
    return -0.5 * chi2


# =====================
# Mock-Erzeugung & Fit
# =====================

def fit_mock_sample(sample_size, num_samples=10, r_pl=0.5):
    params = {
        "a": 5.3, "d": -3.74, "e": 0.948, "Ec": 0.268,
        "rlim": 3.0, "b0": 0, "b1": -14.0, "alp": 1,
        "q": 6.43, "Jb": 0.286,
        "rho": 6.4e7, "rs": 1.0,
        "alpha": 1.0, "beta": 3.0, "gamma": 0.0
    } #Cusp/Core gamma=1/0 ; I/II r_s=1/0.2
    model = sfw.SFW(**params)

    profiles = []
    r_vals = np.logspace(-2, 1, 100)
    
    for i in range(num_samples):
        print(f"→ Sample {i+1}/{num_samples} für N={sample_size}")

        try:
            samples = star_sampler.rejection_sample(model, samplesize=sample_size, r_vr_vt=True)
        except Exception as e:
            print(f"⚠️ Sampling-Fehler bei Sample {i+1}: {e}")
            continue

        samples = np.array(samples)
        if samples.shape != (6, sample_size):
            print(f"⚠️ Ungültige Sample-Form bei Sample {i+1}, shape={samples.shape}")
            continue

        positions = samples[:3]
        velocities = samples[3:]
        r_proj = np.linalg.norm(positions[:2], axis=0)
        v_los = velocities[2]

        # ✅ Dynamische Bin-Anzahl:
        n_stars = len(r_proj)
        n_bins = min(15, max(5, int(n_stars / 50)))  # 1 Bin pro 50 Sterne, begrenzt auf 5–15

        # ✅ Bin-Grenzen
        bins = np.logspace(np.log10(0.05), np.log10(2.0), n_bins + 1)


        # Binning vorher
        sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
        n_per_bin, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
        sigma_err = np.where(n_per_bin > 1, sigma_obs / np.sqrt(n_per_bin), np.inf)
        r_bin_centers = 0.5 * (bins[1:] + bins[:-1])

        valid = (n_per_bin > 1) & np.isfinite(sigma_obs) & np.isfinite(sigma_err)
        if np.sum(valid) < 3:
            print(f"⚠️ Zu wenige valide Bins bei Sample {i+1}")
            continue
        print(f"{n_stars=} {n_bins=}")
        r_valid = r_bin_centers[valid]
        sigma_valid = sigma_obs[valid]
        err_valid = sigma_err[valid]

        neg_logL = lambda p: -log_likelihood_binned(p, r_valid, sigma_valid, err_valid, r_pl)
        result = minimize(neg_logL, [1e7, 0.5, 0.3], bounds=[(1e6, 1e9), (0.01, 5), (0.05, 1)])

        if result.success and np.all(np.isfinite(result.x)):
            rho_fit = einasto_density(r_vals, *result.x)
            
            print(f"Fit-Ergebnis {i+1}/{num_samples}: "f"rho_2={result.x[0]:.2e}, r_2={result.x[1]:.2f}, alpha={result.x[2]:.2f}")
            print(f"     ρ(r=0.1) = {einasto_density(0.1, *result.x):.3e}")
            print(f"     ρ(r=1.0) = {einasto_density(1.0, *result.x):.3e}")
            
            if np.all(np.isfinite(rho_fit)) and np.all(rho_fit > 0):
                profiles.append(rho_fit)
            else:
                print(f"⚠️ Ungültiges Profil bei Sample {i+1}")
        else:
            print(f"⚠️ Fit fehlgeschlagen bei Sample {i+1}")

    if len(profiles) == 0:
        print(f"❌ Keine gültigen Profile bei N={sample_size}")
        return r_vals, np.full((1, len(r_vals)), np.nan)

    print(f"  ↳ Fit-Ergebnis: rho_2={result.x[0]:.2e}, r_2={result.x[1]:.2f}, alpha={result.x[2]:.2f}")
    return r_vals, np.array(profiles)

def sigma_los_model_debug(r_proj, rho_2, r_2, alpha, r_pl):
    result = []
    for R in r_proj:
        epsilon = 1e-3
        r3d = np.linspace(R + epsilon, 10, 80)
        delta = r3d**2 - R**2
        delta[delta <= 0] = 1e-6
        sqrt_term = np.sqrt(delta)
        if np.any(delta <= 0):
            print(f"⚠️ sqrt-Problem bei R={R:.3f} → delta≤0")
        sigma_r2 = sigma_r_squared_trapz(r3d, rho_2, r_2, alpha, r_pl)
        nu = plummer_density(r3d, r_pl)
        integrand = nu * sigma_r2 * r3d / sqrt_term
        numerator = np.trapezoid(integrand, r3d)
        denom = np.trapezoid(nu * r3d / sqrt_term, r3d)
        if denom <= 0 or not np.isfinite(denom):
            print(f"⚠️ Division durch Null oder undefiniert bei R={R:.3f}")
        result.append(numerator / denom if denom > 0 else np.nan)
    return np.array(result)



# sigma_model = sigma_los_model_debug(r_proj, *start_params, r_pl)



# =====================
# Plot-Erstellung
# =====================

def plot_profiles_all_sizes():
    sample_sizes = [20, 100, 1000, 10000]
    colors = ['tab:red', 'tab:orange', 'tab:blue', 'tab:green']
    labels = ['20 Sterne', '100 Sterne', '1000 Sterne', '10.000 Sterne']

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    r_vals_plot = np.logspace(-2, 1, 100)
 #   rho_true = einasto_density(r_vals_plot, 1e7, 0.75, 0.15)   #Cusp I
    rho_true = einasto_density(r_vals_plot, 1e7, 0.79, 0.5)   #Core III

    for ax, sample_size, color, label in zip(axes, sample_sizes, colors, labels):
        r_vals, profiles = fit_mock_sample(sample_size)
        if np.all(np.isnan(profiles)):
            ax.set_title(f"{label}\n(kein gültiges Profil)")
            continue
        p16 = np.percentile(profiles, 16, axis=0)
        p50 = np.percentile(profiles, 50, axis=0)
        p84 = np.percentile(profiles, 84, axis=0)

        ax.fill_between(r_vals, p16, p84, color=color, alpha=0.3)
        ax.plot(r_vals, p50, color=color, label=label)
        ax.plot(r_vals_plot, rho_true, '--', color='black', lw=1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-2, 10)
        ax.set_ylim(1e2, 2e11)
        ax.set_title(label)

    fig.suptitle("Figure 1: DM-Dichteprofil-Rekonstruktion je Samplegröße", fontsize=14)
    fig.supxlabel(r"$r$ [kpc]")
    fig.supylabel(r"$\rho_{\mathrm{DM}}(r)$ [M$_\odot$/kpc$^3$]")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# =====================
# Ausführen
# =====================

plot_profiles_all_sizes()


# rho_2=1.00e+07, r_2=0.79, alpha=0.19
# rho_2=1.00e+07, r_2=0.90, alpha=0.89 → Sample 1/10 für N=1000
# rho_2=1.00e+07, r_2=0.50, alpha=0.30 → Sample 1/10 für N=100



#def log_likelihood_binned(params, r_proj, v_los, r_pl):
#    rho_2, r_2, alpha = params
#    
#    # Unphysikalische Parameterbereiche ausschließen
#    if rho_2 <= 0 or r_2 <= 0 or not (0.05 <= alpha <= 3.0):
#        return 1e10

    # Bin-Auswahl (z. B. 10 logarithmische Bins)
#    bins = np.logspace(np.log10(0.05), np.log10(2.0), 10)
    
    # Beobachtete σ_los pro Bin
#    sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
#    n_per_bin, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
#    min_err = 1e-2  # km/s
#    sigma_err = np.maximum(min_err, sigma_obs / np.sqrt(n_per_bin))
#    r_bin_centers = 0.5 * (bins[1:] + bins[:-1])

    # Modell σ_los berechnen, mehr Kommmentare im alten Code
#    try:
#        sigma_model = sigma_los_model(r_bin_centers, rho_2, r_2, alpha, r_pl)
#    except:
#        return 1e10

#    if (
#        np.any(~np.isfinite(sigma_model)) or
#        np.any(sigma_model <= 0) or
#        np.any(~np.isfinite(sigma_err))
#    ):
#        return 1e10

#    valid = (n_per_bin > 1) & np.isfinite(sigma_model) & np.isfinite(sigma_err)
#    if np.sum(valid) < 2:
    # Versuche mit groberen Bins
#        bins = np.linspace(0.05, 2.0, 5)
    # ... (alles nochmal mit neuen bins)

    # Chi²-Likelihood
#    chi2 = np.sum(((sigma_obs[valid] - sigma_model[valid]) / sigma_err[valid])**2)
#    return 0.5 * chi2