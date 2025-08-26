# -*- coding: utf-8 -*-
"""
Created on Wed Jul 16 14:41:16 2025

@author: micro
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic
import sfw
import star_sampler
from scipy.special import hyp2f1
from functools import lru_cache
from multiprocessing import Pool
import os
from scipy.special import gammaln
from numba import njit, prange
from scipy.optimize import differential_evolution, minimize
import time


##########################
# Hilfsfunktionen für Log-Raum
##########################

def to_physical_space(p_log):
    """Transformiert (log10(rho_0), log10(r_s)) nach (rho_0, r_s)"""
    log_rho_0, log_r_s = p_log
    return 10**log_rho_0, 10**log_r_s

def get_log_bounds(bounds):
    """Rechnet lineare bounds nach log10-Space um"""
    (rho0_min, rho0_max), (rs_min, rs_max) = bounds
    return [(np.log10(rho0_min), np.log10(rho0_max)),
            (np.log10(rs_min),   np.log10(rs_max))]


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

@njit
def sigma_los_scalar(r, rho_0, r_s, gamma, r_pl):
    epsilon = 1e-3
    r3d = np.linspace(r + epsilon, 10, 80)
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d = r3d[valid]

    result = []
    for r_i in r3d:
        r_arr = np.linspace(r_i + 1e-3, 15, 150)
        nu = 3. / (4 * np.pi * r_pl**3) * (1 + (r_i / r_pl)**2)**(-2.5)
        M_arr = np.array([
            4.302e-6 * 4 * np.pi * rho_0 * r_s**3 * (rj / r_s)**(3 - gamma) /(3 - gamma) for rj in r_arr
        ])
        integrand = (3. / (4 * np.pi * r_pl**3) *
                     (1 + (r_arr / r_pl)**2)**(-2.5) * M_arr / r_arr**2)
        integral = np.trapz(integrand, r_arr)
        result.append(integral / nu)

    sigma_r2 = np.array(result)
    nu = 3. / (4 * np.pi * r_pl**3) * (1 + (r3d / r_pl)**2)**(-2.5)
    num = np.trapz(nu * sigma_r2 * r3d / np.sqrt(delta[valid]), r3d)
    denom = np.trapz(nu * r3d / np.sqrt(delta[valid]), r3d)

    return np.sqrt(num / denom)

# =====================
# Single Likelihood
# =====================

@njit(parallel=True)
def sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl):
    sigmas = np.empty(r_proj.shape)
    for i in prange(r_proj.size):
        sigmas[i] = sigma_los_scalar(r_proj[i], rho_0, r_s, gamma, r_pl)
    return sigmas

@njit
def logL_single_star_numba(r_proj, v_los, sigmas):
    ll = 0.0
    for i in range(r_proj.size):
        s2 = sigmas[i]**2
        ll += -0.5 * (np.log(2 * np.pi * s2) + (v_los[i]**2) / s2)
    return ll

def fit_dark_matter(r_proj, v_los, r_pl, gamma_fixed, bounds, r_min, r_max, n_grid=200):
    # Transformiere bounds in log10-space
    log_bounds = get_log_bounds(bounds)    
    start_time = time.time()

    def negL_log(pars_log):
        rho_0, r_s = to_physical_space(pars_log)
        sigmas = sigma_los_vectorized(r_proj, rho_0, r_s, gamma_fixed, r_pl)
        return -logL_single_star_numba(r_proj, v_los, sigmas)

    def callback(xk, convergence):
        elapsed = time.time() - start_time
        if elapsed > 300:
            # Rückgabe True bricht die Optimierung ab
            print(f"⚠️ Abbruch nach {elapsed:.1f}s (max_runtime={300}s)")
            return True

    res = differential_evolution(negL_log, log_bounds, maxiter=50, popsize=5, seed=42, callback=callback, tol=0.01)
    # Feintuning mit minimize
    res_local = minimize(negL_log, res.x, bounds=log_bounds, method="L-BFGS-B")
    return res_local


# =====================
# Binned Likelihood
# =====================

@njit
def gaussian_logL_numba(sigma_o, sigma_m, err_o):
    s = 0.0
    for i in range(len(sigma_o)):
        diff = sigma_o[i] - sigma_m[i]
        var = err_o[i] * err_o[i]
        s += (diff * diff) / var + np.log(2.0 * np.pi * var)
    return -0.5 * s

def logL_binned(params, r_proj, v_los, r_pl, gamma_fixed, bins, r_centers, dr, area_cache, nu_cache, valid, r_valid, sigma_o, err_o, counts_valid):
    
    
    # 6. Erwartete Modellwerte pro validem Bin
    rho0, rs = params

    # Cache Fläche & Plummer-Dichte vorab, falls nicht übergeben
    if area_cache is None or nu_cache is None or len(area_cache) != len(r_centers):
        dr = np.gradient(r_centers)
        area_cache = 2.0 * np.pi * r_centers * dr
        nu_cache = plummer_density(r_centers, r_pl)

    # Nutze gefilterte Bins aus Cache
    area = area_cache[valid]
    nu = nu_cache[valid]

    # Erwartete Counts (strikt abgesichert gegen 0)
    lam = np.clip(area * nu * len(r_proj) / np.sum(nu * area), 1e-10, None)

    # σ_los Modell
    sigma_m = sigma_los_model_cached(r_valid, rho0, rs, gamma_fixed, r_pl)

    # 7. Gaussian-LogLikelihood (robust via Numba)
    # Bei sehr kleinen Fehlern numerisch stabilisieren
    err_o_stable = np.maximum(err_o, 1e-3)
    gauss = gaussian_logL_numba(sigma_o, sigma_m, err_o_stable)

    # 8. Poisson-LogLikelihood
    poisson = np.sum(counts_valid * np.log(lam) - lam - gammaln(counts_valid + 1))

    return gauss + poisson



def fit_dark_matter_binned(neg_logL, bounds, max_runtime=300, maxiter=50, popsize=5, seed=42):
    log_bounds = get_log_bounds(bounds)
    start_time = time.time()

    def callback(xk, convergence):
        if time.time() - start_time > max_runtime:
            print(f"⚠️ Binned-Fit abgebrochen nach {max_runtime}s")
            return True

    res = differential_evolution(neg_logL, log_bounds, maxiter=maxiter, popsize=popsize, seed=seed, callback=callback, tol=0.01)
    res_local = minimize(neg_logL, res.x, bounds=log_bounds, method="L-BFGS-B")
    return res_local


# =====================
# Heatmap
# =====================

def combined_logL(params_log, r_proj, v_los, r_pl, gamma_fixed, r_min, r_max, n_grid=200):
    """
    Kombinierte Log-Likelihood für Heatmap-Berechnung.
    Nutzt die JIT-beschleunigten Funktionen.
    """
    rho_0, r_s = to_physical_space(params_log)
    sigmas = sigma_los_vectorized(r_proj, rho_0, r_s, gamma_fixed, r_pl)
    return logL_single_star_numba(r_proj, v_los, sigmas)

def compute_likelihood_point(args):
    """
   Berechnet die kombinierte Log-Likelihood für ein Parameter-Paar (rho_0, r_s).
    args = (rho_0, r_s, r_proj, v_los, r_pl, gamma_fixed, r_min, r_max, n_grid)
    """
    rho_0, r_s, r_proj, v_los, r_pl, gamma_fixed, r_min, r_max, n_grid = args
    return combined_logL((rho_0, r_s), r_proj, v_los, r_pl, gamma_fixed,
                         r_min, r_max, n_grid)

def compute_heatmap(rho0_vals, rs_vals,
                r_proj, v_los, r_pl, gamma_fixed,
                r_min, r_max, filename, n_grid=200, n_processes=4):
    """
    Erstellt eine Heatmap-Matrix der (negierten) Log-Likelihoods
    über Gitter (rho0_vals x rs_vals) parallelisiert.
    """
    print("🔁 Starte Heatmap-Berechnung...")
    # Vorbereitung der Argumentliste
    grid_args = []
    for rho0 in rho0_vals:
        for rs in rs_vals:
            grid_args.append((rho0, rs, r_proj, v_los,
                              r_pl, gamma_fixed,
                              r_min, r_max, n_grid))

    # Parallel ausgeführte Likelihood-Berechnung
    with Pool(processes=n_processes) as pool:
        ll_vals = pool.map(compute_likelihood_point, grid_args)

    # Umformen in 2D-Array und negieren für Heatmap
    heatmap = -np.array(ll_vals).reshape(len(rho0_vals), len(rs_vals))
    heatmap -= heatmap.min() # Für Darstellung als deltaLL
    # Plot
    plt.figure()
    im = plt.imshow(heatmap, origin='lower',extent=[rs_vals[0], rs_vals[-1],rho0_vals[0], rho0_vals[-1]],aspect='auto', cmap='viridis')
    plt.xscale('linear')
    plt.yscale('linear')
    plt.xlabel(r'$\log_{10}(r_s)$')
    plt.ylabel(r'$\log_{10}(\rho_0)$')
    plt.title('Likelihood-Heatmap (log-space)')
    plt.colorbar(im, label='-ΔLog-Likelihood')
    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=150)
        print(f"💾 Heatmap gespeichert als: {filename}")
    plt.close()


# =====================
# Mock-Erzeugung & Fit
# =====================


def fit_mock_sample(sample_size, num_samples=10, r_pl=1.0):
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
            _sigma_los_cache.clear()
            _mass_gnfw_analytic_scalar.cache_clear()
            samples = star_sampler.rejection_sample(model, samplesize=sample_size, r_vr_vt=True)
        except Exception as e:
            print(f"⚠️ Fehler beim Sampling: {e}")
            continue

        samples = np.array(samples)
        positions = samples[:3]
        velocities = samples[3:]
        r_proj = np.linalg.norm(positions[:2], axis=0)
        v_los = velocities[2]
        
 #----------------------------       
        # True-Werte setzen
        rho0_true, rs_true, gamma_true, r_pl_true = 6.4e7, 1.0, 1.0, r_pl

        # Modell-Dispersion mit True-Parametern berechnen
        sigma_model_true = sigma_los_model(r_proj, rho0_true, rs_true, gamma_true, r_pl_true)
        
        # Binned Dispersionsmittelwerte & Fehler berechnen (wie im Code)
        n_bins = min(int(np.sqrt(sample_size)),15)
        bins = np.logspace(np.log10(r_proj.min()*0.9), np.log10(r_proj.max()*1.1), n_bins+1)
        r_centers = 0.5 * (bins[:-1] + bins[1:])
        sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
        counts, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
        sigma_err = np.where(counts > 1, sigma_obs / np.sqrt(counts), np.inf)
        
        # Plot zum Vergleich
        plt.figure()
        plt.errorbar(r_centers, sigma_obs, yerr=sigma_err, fmt='o', label='Observed')
        plt.plot(r_proj, sigma_model_true, '.', label='True model (sigma_los)')
        plt.xlabel('r [kpc]')
        plt.ylabel(r'$\sigma_\mathrm{los}$ [km/s]')
        plt.legend()
        plt.title('Vergleich: Observed vs. Model (True)')
        filename = f'diagnostic_plots/sigma_los_true{sample_size}_i{i}.png'
        plt.savefig(filename)
        plt.close()
        
        sigmas_true = sigma_los_vectorized(r_proj, rho0_true, rs_true, gamma_true, r_pl_true)
        ll_true = logL_single_star_numba(r_proj, v_los, sigmas_true)
#--------------------------        

        use_single_star = (sample_size <= 50)
        bounds = [(1e7, 1e8), (0.5, 1.5)]

        if use_single_star:
            print("🔬 Verwende beschleunigten Single-Star-Fit")
            res = fit_dark_matter(r_proj, v_los, r_pl, gamma_fixed, bounds, r_proj.min(), r_proj.max(), n_grid=200)
        else:
            print("📊 Verwende binned Likelihood")
            # √N-Binning
            n_bins = min(int(np.sqrt(sample_size)),15)
            # 1. Bin-Grenzen und Zentren
            bins = np.logspace(np.log10(r_proj.min()*0.9), np.log10(r_proj.max()*1.1), n_bins+1)
            r_centers = 0.5 * (bins[:-1] + bins[1:])
            dr = np.gradient(r_centers)
            area_cache = 2 * np.pi * r_centers * dr
            nu_cache = plummer_density(r_centers, r_pl)
            # 2. Beobachtete σ_los und Counts pro Bin
            sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
            counts, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
            # 3. Fehlerabschätzung nur für Bins mit ≥2 Sternen
            sigma_err = np.where(counts > 1,sigma_obs / np.sqrt(counts), np.inf)
            # 4. Valid-Prüfung (z.B. mind. 5 valide Bins)
            valid = (counts > 1) & np.isfinite(sigma_obs) & np.isfinite(sigma_err)
            if np.sum(valid) < 5:
                return -np.inf  # zu wenige valide Bins
            # 5. Filter valide Bins
            r_valid = r_centers[valid]
            sigma_o = sigma_obs[valid]
            err_o = sigma_err[valid]
            counts_valid = counts[valid].astype(np.int64)
            print("Anzahl valider Bins:", np.sum(valid), "von", len(r_centers))
            print("Gesamtzahl Sterne in validen Bins:", np.sum(counts_valid))
            def neg_logL(p_log):
                rho0, rs = to_physical_space(p_log)
                return -logL_binned((rho0, rs), r_proj, v_los, r_pl, gamma_fixed, bins, r_centers, dr, area_cache, nu_cache, valid, r_valid, sigma_o, err_o, counts_valid)
            
            start = time.perf_counter()
            res = fit_dark_matter_binned(neg_logL, bounds, max_runtime=300, maxiter=50, popsize=5, seed=42)
            end = time.perf_counter()
            print(f"Optimierung dauerte {end - start:.4f} Sekunden")
        
#-------------------- Heatmap
        rho0_vals = np.linspace(np.log10(1e7), np.log10(1e8), 45)
        rs_vals = np.linspace(np.log10(0.5), np.log10(1.5), 45)
        if i==0:
            heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
            compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, n_grid=200, n_processes=4)
        

        if res.success and np.all(np.isfinite(res.x)):
            rho_fit = gnfw_density(r_vals, *to_physical_space(res.x), gamma_fixed)
            profiles.append(rho_fit)
            
            # Fit-Werte
            rho0_fit = to_physical_space(res.x)[0]
            rs_fit = to_physical_space(res.x)[1]
            
            # Modell-Dispersion mit Fit-Parametern
            sigmas_fit_vec = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fixed, r_pl)
            ll_fit = logL_single_star_numba(r_proj, v_los, sigmas_fit_vec)
            
            # Plot zum Vergleich
            plt.figure()
            plt.errorbar(r_centers, sigma_obs, yerr=sigma_err, fmt='o', label='Observed')
            plt.plot(r_proj, sigma_model_true, '.', label='True model')
            plt.plot(r_proj, sigmas_fit_vec, '*', label='Fit model')
            plt.xlabel('r [kpc]')
            plt.ylabel(r'$\sigma_\mathrm{los}$ [km/s]')
            plt.legend()
            plt.title('sigma_los: True vs. Fit vs. Observed')
            filename = f'diagnostic_plots/sigma_los_comparison_sample{sample_size}_i{i+1}.png'
            plt.savefig(filename)
            plt.close()
            # Log-Likelihood für Fit-Parameter
            

            print(f"Likelihood True Params: {ll_true:.2f}")
            print(f"Likelihood Fit Params: {ll_fit:.2f}")
        
            print(f"✅ Fit {i+1}: rho_0={rho0_fit:.2e}, r_s={rs_fit:.2f}")
        else:
            print(f"❌ Fit {i+1} fehlgeschlagen")

    if not profiles:
        return r_vals, np.full((1, len(r_vals)), np.nan)
    return r_vals, np.array(profiles)




# =====================
# Plot-Erstellung
# =====================

def plot_profiles_all_sizes():
    sample_sizes = [20,100]
    colors = ['tab:red', 'tab:orange', 'tab:blue', 'tab:green']
    labels = ['20 Sterne', '100 Sterne', '1000 Sterne', '10.000 Sterne']

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    r_vals_plot = np.logspace(-2, 1, 100)
 #   rho_true = einasto_density(r_vals_plot, 1e7, 0.75, 0.15)   #Cusp I
    rho_true = gnfw_density(r_vals_plot, rho_0=6.4e7, r_s=1.0, gamma=1.0)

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
def main():
    # alles, was bislang am Modulende stand:
    plot_profiles_all_sizes()          # oder dein Hauptworkflow
    _sigma_los_cache.clear()
    _mass_gnfw_analytic_scalar.cache_clear()

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()                   # nötig, falls EXE gebaut wird
    main()