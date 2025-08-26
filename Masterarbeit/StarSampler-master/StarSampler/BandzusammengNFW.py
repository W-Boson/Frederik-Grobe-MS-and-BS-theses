# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 14:38:07 2025

@author: micro
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.optimize import basinhopping
from scipy.stats import binned_statistic
import sfw
import star_sampler
from scipy.special import hyp2f1
from scipy.stats import chi2
import os
from functools import lru_cache



# =====================
# gNFW & Plummer-Profil
# =====================



def gnfw_density(r, rho_0, r_s, gamma):
    return rho_0 * (r / r_s)**(-gamma) * (1 + r / r_s)**(gamma - 3)


def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)


def mass_enclosed_trapz(r, rho_0, r_s, gamma):
    G = 4.302e-6
    r_arr = np.linspace(1e-4, r, 100)
    integrand = 4 * np.pi * r_arr**2 * gnfw_density(r_arr, rho_0, r_s, gamma)
    return G * np.trapezoid(integrand, r_arr)

@lru_cache(maxsize=None)
def _mass_gnfw_analytic_scalar(r, rho_0, r_s, gamma):
    G = 4.302e-6
    x = r / r_s

    if np.isclose(gamma, 0):
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - x / (1 + x))
    elif np.isclose(gamma, 1):
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - x / (1 + x))
    else:
        prefactor = 4 * G * np.pi * rho_0 * r_s**3 / (3 - gamma)
        return prefactor * x**(3 - gamma) * hyp2f1(3 - gamma, 3 - gamma, 4 - gamma, -x)

def mass_gnfw_analytic(r, rho_0, r_s, gamma):
    # Wrapper: akzeptiert Array oder Skalar
    r = np.atleast_1d(r)
    return np.array([_mass_gnfw_analytic_scalar(float(ri), rho_0, r_s, gamma) for ri in r])

def sigma_r_squared_trapz(r, rho_0, r_s, gamma, r_pl):
    result = []
    for ri in r:
        r_arr = np.linspace(ri + 1e-3, 15, 150)
        nu = plummer_density(ri, r_pl)
        M_enc_arr = mass_gnfw_analytic(r_arr, rho_0, r_s, gamma)
        integrand = plummer_density(r_arr, r_pl) * M_enc_arr / r_arr**2
        integral = np.trapezoid(integrand, r_arr)
        result.append(integral / nu)
    return np.array(result)

def sigma_los_model(r_proj, rho_0, r_s, gamma, r_pl):
    epsilon = 1e-3
    sigmas = []
    for R in r_proj:
        r3d = np.linspace(R + epsilon, 10, 80)
        delta = r3d**2 - R**2
        valid = delta > 0
        r3d = r3d[valid]
        sigma_r2 = sigma_r_squared_trapz(r3d, rho_0, r_s, gamma, r_pl)
        nu = plummer_density(r3d, r_pl)
        numerator = np.trapezoid(nu * sigma_r2 * r3d / np.sqrt(delta[valid]), r3d)
        denominator = np.trapezoid(nu * r3d / np.sqrt(delta[valid]), r3d)
        sigmas.append(np.sqrt(numerator / denominator))
    return np.array(sigmas)

_sigma_los_cache = {}

def sigma_los_model_cached(r_proj, rho_0, r_s, gamma, r_pl):
    key = (tuple(np.round(r_proj, 4)), rho_0, r_s, gamma, r_pl)
    if key in _sigma_los_cache:
        return _sigma_los_cache[key]

    result = sigma_los_model(r_proj, rho_0, r_s, gamma, r_pl)
    _sigma_los_cache[key] = result
    return result

# =====================
# Robuste Likelihood
# =====================


def logL_single_star(params, r_proj, v_los, r_pl, gamma_fixed):
    rho_0, r_s = params
    sigma_model = sigma_los_model(r_proj, rho_0, r_s, gamma_fixed, r_pl)

    if np.any(sigma_model <= 0) or np.any(~np.isfinite(sigma_model)):
        return -np.inf

    logL = -0.5 * np.sum(np.log(2 * np.pi * sigma_model**2) + v_los**2 / sigma_model**2)
    return logL


def log_likelihood_binned(params, r_bin, sigma_obs, sigma_err, r_pl):
    rho_0, r_s, gamma = params
    
    # Unphysikalische Parameterbereiche ausschließen
    if rho_0 <= 0 or r_s <= 0 or not (0.05 <= gamma <= 2.0):
        print(f"⚠️ Unphysikalische Parameter: rho_0={rho_0}, r_s={r_s}, gamma={gamma}")
        return -np.inf

    sigma_model = sigma_los_model_cached(r_bin, rho_0, r_s, gamma, r_pl)

    if np.any(np.isnan(sigma_model)) or np.any(~np.isfinite(sigma_model)):
       print("⚠️ Ungültige Werte in sigma_model")
       print("   sigma_model =", sigma_model)
       return -np.inf
   
    sigma_err_frac = sigma_err / sigma_obs
    chi2 = np.sum((np.log10(sigma_obs) - np.log10(sigma_model))**2 / sigma_err_frac**2)

    #chi2 = np.sum(((sigma_obs - sigma_model) / sigma_err)**2)
    return -0.5 * chi2


def log_likelihood_binned_fixed_gamma(params, r_bin, sigma_obs, sigma_err, r_pl, gamma_fixed):
    rho_0, r_s = params
    sigma_model = sigma_los_model_cached(r_bin, rho_0, r_s, gamma_fixed, r_pl)
    chi2 = np.sum(((sigma_obs - sigma_model) / sigma_err)**2)
    return -0.5 * chi2

# Asymmetrische Poisson-Fehler nach Tanabashi et al. (2018)
def poisson_confidence_limits(counts, alpha=0.32):
    counts = np.asarray(counts)
    mu_lo = 0.5 * chi2.ppf(alpha / 2, 2 * counts)
    mu_up = 0.5 * chi2.ppf(1 - alpha / 2, 2 * (counts + 1))
    sigma_lo = counts - mu_lo
    sigma_up = mu_up - counts
    return sigma_lo, sigma_up



# Poisson-basierte Log-Likelihood für Sternanzahl

def logL_star_counts(params, r_proj, observed_counts, sigma_lo, sigma_up, r_pl, gamma_fixed):
    rho_0, r_s = params
    # Vorhersage: Anzahl Sterne ~ Fläche × Plummer-Dichte
    area = 2 * np.pi * r_proj * np.gradient(r_proj)
    nu = plummer_density(r_proj, r_pl)
    predicted = area * nu
    V = sigma_lo * sigma_up
    V_prime = sigma_up - sigma_lo
    diff = observed_counts - predicted
    return -0.5 * np.sum(diff**2 / V - V_prime * diff / V)


def logL_total(params, r_bin, sigma_obs, sigma_err, counts, sigma_lo, sigma_up, r_pl, gamma_fixed):
    ll_sigma = log_likelihood_binned_fixed_gamma(params, r_bin, sigma_obs, sigma_err, r_pl, gamma_fixed)
    ll_counts = logL_star_counts(params, r_bin, counts, sigma_lo, sigma_up, r_pl, gamma_fixed)
    return ll_sigma + ll_counts




def plot_likelihood_heatmap(
    r_valid, sigma_valid, err_valid, counts_valid, sigma_lo_valid, sigma_up_valid,
    r_pl, gamma_fixed, rho_range, rs_range,
    rho_steps, rs_steps, filename=None):
    print("🔁 Starte Heatmap-Berechnung...")

    rho_vals = np.logspace(rho_range[0], rho_range[1], rho_steps)
    rs_vals = np.linspace(rs_range[0], rs_range[1], rs_steps)
    RHO, RS = np.meshgrid(rho_vals, rs_vals)

    grid_shape = RHO.shape
    rho_flat = RHO.ravel()
    rs_flat = RS.ravel()

    logL_flat = []
    for rho, rs in zip(rho_flat, rs_flat):
        logL = log_likelihood_binned_fixed_gamma(
            (rho, rs),
            r_valid, sigma_valid, err_valid,
            counts_valid, sigma_lo_valid, sigma_up_valid,
            r_pl, gamma_fixed
        )
        logL_flat.append(logL if np.isfinite(logL) else np.nan)

    logL_vals = np.array(logL_flat).reshape(grid_shape)

    if np.all(np.isnan(logL_vals)):
        print("⚠️ Alle Heatmap-Werte sind NaN – Abbruch.")
        return
    
    logL_vals_clean = -logL_vals[np.isfinite(logL_vals)]
    logL_min = np.nanmin(logL_vals_clean)
    print("Likelihood Minimum:", logL_min)

    # Enger visueller Bereich:
    vmin = logL_min
    vmax = logL_min + 7.0

    # Fein um das Minimum, grob weiter außen
    fine_levels = np.linspace(vmin, vmin + 1, 100)     # sehr feine Staffelung um Minimum
    mid_levels  = np.linspace(vmin + 1, vmin + 5, 50)  # gemäßigt
    coarse_levels = np.linspace(vmin + 5, vmax, 20)    # grob außen
    levels = np.unique(np.concatenate([fine_levels, mid_levels, coarse_levels]))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    cs = ax.contourf(RHO, RS, -logL_vals, levels=levels, cmap="viridis", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_label(r"$-\log \mathcal{L}$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\rho_0$ [M$_\odot$/kpc$^3$]")
    ax.set_ylabel(r"$r_s$ [kpc]")
    ax.set_title("Heatmap der negativen Log-Likelihood")
    fig.tight_layout()

    # Speichern, wenn gewünscht
    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=150)
        print(f"💾 Heatmap gespeichert als: {filename}")
    plt.close()



# =====================
# Mock-Erzeugung & Fit
# =====================



def fit_mock_sample2(sample_size, num_samples=10, r_pl=1.0):
    _sigma_los_cache.clear()
    gamma_fixed = 1.0  # oder 0.0 für Core-Profile
    
    params = {
        "a": 5.3, "d": -3.74, "e": 0.948, "Ec": 0.268,
        "rlim": 3.0, "b0": 0, "b1": -14.0, "alp": 1,
        "q": 6.43, "Jb": 0.286,
        "rho": 6.4e7, "rs": 1.0,
        "alpha": 1.0, "beta": 3.0, "gamma": 1.0
    } #Cusp/Core gamma=1/0 ; I/II r_s=1/0.2
    model = sfw.SFW(**params)

    profiles = []
    r_vals = np.logspace(-2, 1, 100)

    for i in range(num_samples):
        print(f"→ Sample {i+1}/{num_samples} für N={sample_size}")
        try:
            samples = star_sampler.rejection_sample(model, samplesize=sample_size, r_vr_vt=True)
        except Exception as e:
            print(f"⚠️ Fehler beim Sampling: {e}")
            continue

        samples = np.array(samples)
        positions = samples[:3]
        velocities = samples[3:]
        r_proj = np.linalg.norm(positions[:2], axis=0)
        v_los = velocities[2]

        use_single_star = (sample_size <= 50)
        if use_single_star:
            print("🔬 Verwende Single-Star-Likelihood")
            neg_logL = lambda p: -logL_single_star(p, r_proj, v_los, r_pl, gamma_fixed)
        else:
            print("📊 Verwende binned Likelihood")
            
            # √N-Binning
            n_stars = len(r_proj)
            n_bins = int(np.sqrt(sample_size))
            bins = np.logspace(np.log10(r_proj.min()), np.log10(r_proj.max()), n_bins + 1)
            counts, _ = np.histogram(r_proj, bins=bins)
            r_bin_centers = 0.5 * (bins[1:] + bins[:-1])
    
            # Poisson-Unsicherheiten nach Tanabashi et al. (2018)
            alpha = 0.32
            mu_lo = 0.5 * chi2.ppf(alpha / 2, 2 * counts)
            mu_up = 0.5 * chi2.ppf(1 - alpha / 2, 2 * (counts + 1))
            sigma_lo = counts - mu_lo
            sigma_up = mu_up - counts
    
            # sigma_los pro Bin
            sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
            n_per_bin, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
            sigma_err = np.where(n_per_bin > 1, sigma_obs / np.sqrt(n_per_bin), np.inf)
    
            valid = (n_per_bin > 1) & np.isfinite(sigma_obs) & np.isfinite(sigma_err)
            if np.sum(valid) < 3:
                print(f"⚠️ Zu wenige valide Bins bei Sample {i+1}")
                continue
            print(f"{n_stars=} Valide Bins: {np.sum(valid)} von {len(valid)}")
            print("Sterne pro validem Bin:", n_per_bin[valid])
            # Fit
            r_valid = r_bin_centers[valid]
            sigma_valid = sigma_obs[valid]
            err_valid = sigma_err[valid]
            counts_valid = counts[valid]
            sigma_lo_valid = sigma_lo[valid]
            sigma_up_valid = sigma_up[valid]
    
            neg_logL = lambda p: -log_likelihood_binned_fixed_gamma(p, r_valid, sigma_valid, err_valid, counts_valid, sigma_lo_valid, sigma_up_valid, r_pl, gamma_fixed)
            
        init = np.array([np.random.uniform(10**6.5, 1e8), np.random.uniform(0.6, 1.4)]) #, np.random.uniform(0.5, 1.5)])
        result = minimize(neg_logL, init, bounds=[(10**6.5, 1e8), (0.6, 1.4)])
        if i==0:
            heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
            plot_likelihood_heatmap(r_valid, sigma_valid, err_valid, counts_valid, sigma_lo_valid, sigma_up_valid,
                r_pl, gamma_fixed, rho_range=(6.5, 8.0), rs_range=(0.6, 1.4), rho_steps=30, rs_steps=30,filename=heatmap_file)
        
        
#--------------- Basinhopping

        # --- Parametergrenzen
#        bounds = [(10**6.5, 1e8), (0.6, 1.4)]
        
        # --- Schrittbegrenzung: bleibt im Parameterraum
#        class StepBounds:
#            def __init__(self, xmin, xmax):
#                self.xmin = np.array(xmin)
#                self.xmax = np.array(xmax)
#            def __call__(self, **kwargs):
#                x = kwargs["x_new"]
#                return np.all(x >= self.xmin) and np.all(x <= self.xmax)
 #       
#        minimizer_kwargs = {"method": "Powell", "bounds": bounds}
        
        # --- Initialwerte
#        init = np.array([
#            np.random.uniform(bounds[0][0], bounds[0][1]),
#            np.random.uniform(bounds[1][0], bounds[1][1])
#        ])
        
        # --- Fit ausführen
#        result = basinhopping(neg_logL, init, minimizer_kwargs=minimizer_kwargs, niter=2, T=10.0, stepsize=0.3,                 # Anzahl der Random Starts
#                              accept_test=StepBounds([b[0] for b in bounds], [b[1] for b in bounds]),seed=42,    # Reproduzierbarkeit
#                              disp=True)
#------------------

        if result.success and np.all(np.isfinite(result.x)):
            rho_fit = gnfw_density(r_vals, result.x[0], result.x[1], gamma_fixed)
            profiles.append(rho_fit)
            print(f"✅ Fit {i+1}: rho_0={result.x[0]:.2e}, r_s={result.x[1]:.2f}")
        else:
            print(f"❌ Fit {i+1} fehlgeschlagen")

    if not profiles:
        return r_vals, np.full((1, len(r_vals)), np.nan)
    return r_vals, np.array(profiles)




# =====================
# Plot-Erstellung
# =====================

def plot_profiles_all_sizes():
    sample_sizes = [20,100,1000]
    colors = ['tab:red', 'tab:orange', 'tab:blue', 'tab:green']
    labels = ['20 Sterne', '100 Sterne', '1000 Sterne', '10.000 Sterne']

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    r_vals_plot = np.logspace(-2, 1, 100)
 #   rho_true = einasto_density(r_vals_plot, 1e7, 0.75, 0.15)   #Cusp I
    rho_true = gnfw_density(r_vals_plot, rho_0=6.4e7, r_s=1.0, gamma=1.0)

    for ax, sample_size, color, label in zip(axes, sample_sizes, colors, labels):
        r_vals, profiles = fit_mock_sample2(sample_size)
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














#def fit_mock_sample(sample_size, num_samples=10, r_pl=1):
#    params = {
#        "a": 5.3, "d": -3.74, "e": 0.948, "Ec": 0.268,
#        "rlim": 3.0, "b0": 0, "b1": -14.0, "alp": 1,
#        "q": 6.43, "Jb": 0.286,
#        "rho": 6.4e7, "rs": 1.0,
#        "alpha": 1.0, "beta": 3.0, "gamma": 1.0
#    } #Cusp/Core gamma=1/0 ; I/II r_s=1/0.2
#    model = sfw.SFW(**params)
#
#    profiles = []
#    r_vals = np.logspace(-2, 1, 100)
#    
#    for i in range(num_samples):
#        print(f"→ Sample {i+1}/{num_samples} für N={sample_size}")
#
#        try:
#            samples = star_sampler.rejection_sample(model, samplesize=sample_size, r_vr_vt=True)
#        except Exception as e:
#            print(f"⚠️ Sampling-Fehler bei Sample {i+1}: {e}")
#            continue
#
#        samples = np.array(samples)
#        if samples.shape != (6, sample_size):
#            print(f"⚠️ Ungültige Sample-Form bei Sample {i+1}, shape={samples.shape}")
#            continue
#
#        positions = samples[:3]
#        velocities = samples[3:]
#        r_proj = np.linalg.norm(positions[:2], axis=0)
#        v_los = velocities[2]
#
#        # ✅ Dynamische Bin-Anzahl:
#        n_stars = len(r_proj)
#        n_bins = int(np.sqrt(n_stars))
#        #n_bins = min(15, max(5, int(n_stars / 50)))  # 1 Bin pro 50 Sterne, begrenzt auf 5–15
#
#        # ✅ Bin-Grenzen
#        bins = np.logspace(np.log10(r_proj.min()), np.log10(r_proj.max()), n_bins + 1)
#        counts, bin_edges = np.histogram(r_proj, bins=bins)
#        r_bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

        #bins = np.logspace(np.log10(0.05), np.log10(2.0), n_bins + 1)


        # Binning vorher
#        sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
#        n_per_bin, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
#        sigma_err = np.where(n_per_bin > 1, sigma_obs / np.sqrt(n_per_bin), np.inf)
#        r_bin_centers = 0.5 * (bins[1:] + bins[:-1])
#
#        valid = (n_per_bin > 1) & np.isfinite(sigma_obs) & np.isfinite(sigma_err)
#        if np.sum(valid) < 3:
#            print(f"⚠️ Zu wenige valide Bins bei Sample {i+1}")
#            continue
#        print(f"{n_stars=} {n_bins=}")
#        r_valid = r_bin_centers[valid]
#        sigma_valid = sigma_obs[valid]
#        err_valid = sigma_err[valid]
#
#        #neg_logL = lambda p: -log_likelihood_binned(p, r_valid, sigma_valid, err_valid, r_pl)
#        #result = minimize(neg_logL, init , bounds=[(1e6, 1e9), (0.5, 2.0), (0.1, 2.5)])
       
#        gamma_fixed = 1.0  # oder 0.0, für Core
        
#        init = np.array([np.random.uniform(1e7, 1e8), np.random.uniform(0.5, 2.0)]) #, np.random.uniform(0.5, 1.5)])
#        neg_logL = lambda p: -log_likelihood_binned_fixed_gamma(p, r_valid, sigma_valid, err_valid, r_pl, gamma_fixed)
        
#        result = minimize(neg_logL, init, bounds=[(1e6, 1e9), (0.2, 3)])

#        if result.success and np.all(np.isfinite(result.x)):
#            rho_fit = gnfw_density(r_vals, result.x[0], result.x[1], gamma_fixed) #gnfw_density(r_vals, *result.x) #einasto_density(r_vals, *result.x)
            
#            print(f"Fit-Ergebnis {i+1}/{num_samples}: "f"rho_0={result.x[0]:.2e}, r_s={result.x[1]:.2f}") #gamma={result.x[2]:.2f}")
            
            #print(f"     ρ(r=0.1) = {einasto_density(0.1, *result.x):.3e}")
            #print(f"     ρ(r=1.0) = {einasto_density(1.0, *result.x):.3e}")
            
#            if np.all(np.isfinite(rho_fit)) and np.all(rho_fit > 0):
 #               profiles.append(rho_fit)
#            else:
#                print(f"⚠️ Ungültiges Profil bei Sample {i+1}")
#        else:
#            print(f"⚠️ Fit fehlgeschlagen bei Sample {i+1}")
#
#    if len(profiles) == 0:
#        print(f"❌ Keine gültigen Profile bei N={sample_size}")
#        return r_vals, np.full((1, len(r_vals)), np.nan)
#
#    print(f"  ↳ Fit-Ergebnis: rho_0={result.x[0]:.2e}, r_s={result.x[1]:.2f}")#, gamma={result.x[2]:.2f}")
#    return r_vals, np.array(profiles)

