# -*- coding: utf--*-
"""
Created on Wed Jul 16 14:41:16 2025

@author: micro
"""
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from scipy.stats import binned_statistic
import Plummer
from simple_stellar_plot import plot_stellar_positions_2d
from star_sampler import rejection_sample
from scipy.special import hyp2f1
from scipy.interpolate import RegularGridInterpolator
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from scipy.special import gammaln
from numba import njit, prange
from scipy.optimize import differential_evolution, minimize
#from chang_necib_analysis import (fit_chang_necib_analysis,   ChangNecibModel,    compare_with_numerical)
import time

CSV_FILE = 'diagnostic_statistics.csv'
CSV_FIELDS = [
'sample_size', 'realization',
'mean_factor', 'std_factor', 'min_factor', 'max_factor',
'mean_diff', 'std_diff',
'll_true', 'll_fit', 'rho0_fit', 'rs_fit'
]
# Falls Datei noch nicht existiert, erstelle sie mit Header
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()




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
@njit
def gnfw_density(r, rho_0, r_s, gamma):
    return rho_0 * (r / r_s)**(-gamma) * (1 + r / r_s)**(gamma - 3)

@njit
def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

@njit
def plummer_surface_density(r, r_pl):
    """
    Equation 22
    """
    return 1 / (np.pi * r_pl**2) * (1 + (r / r_pl)**2)**(-2)


@njit
def mass_enclosed_trapz(r, rho_0, r_s, gamma):
    G = 4.302e-6
    r_arr = np.linspace(1e-4, r, 100)
    integrand = 4 * np.pi * r_arr**2 * gnfw_density(r_arr, rho_0, r_s, gamma)
    return G * np.trapezoid(integrand, r_arr)

# Numba-Version für die meisten Fälle
@njit
def _mass_gnfw_analytic_scalar_numba(r, rho_0, r_s, gamma):
    G = 4.302e-6
    x = r / r_s
    
    if abs(gamma - 0.0) < 1e-9:
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - r * (3 * r + r_s) / (2 * (r + r_s)**2))
    elif abs(gamma - 1.0) < 1e-9:
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - r / (r + r_s))
    else:
        # Numerische Integration für andere gamma
        return mass_enclosed_trapz(r, rho_0, r_s, gamma)


#------- Cache-Version
@lru_cache(maxsize=None)
def _mass_gnfw_analytic_scalar_cached(r, rho_0, r_s, gamma):
    
    if r == 0:
        return 0
    G = 4.302e-6
    x = r / r_s

    if np.isclose(gamma, 0):
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - r * (3 * r + r_s) / (2 * (r + r_s)**2))
    elif np.isclose(gamma, 1):
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - r / (r + r_s))
    else:
        prefactor = 4 * G * np.pi * rho_0 * r_s**3 / (3 - gamma)
        return prefactor * x**(3 - gamma) * hyp2f1(3 - gamma, 3 - gamma, 4 - gamma, -x)

def mass_gnfw_analytic(r, rho_0, r_s, gamma):
    # Wrapper: akzeptiert Array oder Skalar
    r = np.atleast_1d(r)
    return np.array([_mass_gnfw_analytic_scalar_cached(float(ri), rho_0, r_s, gamma) for ri in r])

# Wrapper der automatisch die beste Methode wählt
def mass_gnfw_best(r, rho_0, r_s, gamma):
    if abs(gamma - 0.0) < 1e-10 or abs(gamma - 1.0) < 1e-10:
        return _mass_gnfw_analytic_scalar_numba(r, rho_0, r_s, gamma)
    else:
        # Für komplexe gamma: nutze Cache-Version mit hyp2f1
        return _mass_gnfw_analytic_scalar_cached(r, rho_0, r_s, gamma)


@njit
def sigma_los_scalar(r, rho_0, r_s, gamma, r_pl):
    epsilon = 1e-3
    R_max=10*r_pl
    r3d = np.linspace(r + epsilon, R_max, 150)
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d_valid = r3d[valid]

    result = []

    for r_i in r3d_valid:
        r_arr = np.linspace(r_i + 1e-5, R_max, 150)
        # enclosed mass mit _mass_gnfw_analytic_scalar je r
        M_arr = np.array([_mass_gnfw_analytic_scalar_numba(ri, rho_0, r_s, gamma) for ri in r_arr])
        integrand = plummer_density(r_arr, r_pl) * M_arr / r_arr**2
        integral = np.trapezoid(integrand, r_arr)
        result.append(integral)

    nusigma_r2 = np.array(result)
    #nu_arr = plummer_density(r3d_valid, r_pl)
    num = np.trapezoid(nusigma_r2 * r3d_valid / np.sqrt(delta[valid]), r3d_valid)
    #denom = np.trapezoid(nu_arr * r3d_valid / np.sqrt(delta[valid]), r3d_valid)
    denom = plummer_surface_density(r, r_pl)

    return np.sqrt(num / denom)

@njit(parallel=True)
def sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl):
    sigmas = np.empty(r_proj.shape)
    for i in prange(r_proj.size):
        sigmas[i] = sigma_los_scalar(r_proj[i], rho_0, r_s, gamma, r_pl)
    return sigmas


_sigma_los_cache = {}

def sigma_los_model_cached(r_proj, rho_0, r_s, gamma, r_pl):
    key = (tuple(r_proj), rho_0, r_s, gamma, r_pl)
    if key in _sigma_los_cache:
        return _sigma_los_cache[key]

    result = sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl)
    _sigma_los_cache[key] = result
    return result




# =====================
# Single Likelihood
# =====================

@njit
def logL_single_star_numba(r_proj, v_los, sigmas):
    ll = 0.0
    delta_v=2 # km/s velocity measurement-error
    for i in range(r_proj.size):
        s2 = sigmas[i]**2
        ll += -0.5 * (np.log(2 * np.pi * (s2+delta_v**2)) + (v_los[i]**2) / (s2+delta_v**2))
    return ll




def fit_dark_matter(r_proj, v_los, r_pl, gamma_fixed, bounds, r_min, r_max, n_grid=200):
    # Transformiere bounds in log10-space
    log_bounds = get_log_bounds(bounds)    
    start_time = time.time()

    def negL_log(pars_log):
        rho_0, r_s = to_physical_space(pars_log)
        sigmas = sigma_los_model_cached(r_proj, rho_0, r_s, gamma_fixed, r_pl)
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
def build_sigma_interpolator(r_proj, r_pl, gamma_fixed, bounds, grid_resolution=15):
    """Erzeugt und gibt einen RegularGridInterpolator zurück."""
    rho0_min, rho0_max = bounds[0]
    rs_min,   rs_max   = bounds[1]
    rho0_grid = np.logspace(np.log10(rho0_min), np.log10(rho0_max), grid_resolution)
    rs_grid   = np.logspace(np.log10(rs_min),   np.log10(rs_max),   grid_resolution)
    sigma_grid = np.empty((len(rho0_grid), len(rs_grid), len(r_proj)))
    for i, rho0 in enumerate(rho0_grid):
        for j, rs in enumerate(rs_grid):
            sigma_grid[i, j] = sigma_los_model_cached(r_proj, rho0, rs, gamma_fixed, r_pl)
    return RegularGridInterpolator(
        (np.log10(rho0_grid), np.log10(rs_grid)),
        sigma_grid, method='linear', bounds_error=False, fill_value=None
    )



def fast_likelihood_point(args):
    log_rho0, log_rs, r_proj, v_los, r_pl, gamma_fixed, interpolator = args

    sigmas = interpolator((log_rho0, log_rs))
    
    
    # Likelihood berechnen (ohne Numba für Robustheit)
    ll = 0.0
    delta_v = 2.0  # km/s velocity measurement-error
    
    for i in range(len(r_proj)):
        s2 = sigmas[i]**2
        ll += -0.5 * (np.log(2 * np.pi * (s2 + delta_v**2)) + (v_los[i]**2) / (s2 + delta_v**2))
    
    return ll

def compute_heatmap(rho0_vals, rs_vals, r_proj, v_los, r_pl, gamma_fixed,
                    filename, n_processes, grid_resolution):
    
    start = time.perf_counter()
    bounds = [(10**rho0_vals[0], 10**rho0_vals[-1]),
              (10**rs_vals[0], 10**rs_vals[-1])]

    interpolator = build_sigma_interpolator(
        r_proj, r_pl, gamma_fixed, bounds, grid_resolution
    )
    

    grid_points = [
        (rho0, rs, r_proj, v_los, r_pl, gamma_fixed, interpolator)
        for rho0 in rho0_vals for rs in rs_vals
    ]
    

    # Benutze ThreadPoolExecutor statt Pool
    with ThreadPoolExecutor(max_workers=n_processes) as executor:
        ll_vals = list(executor.map(fast_likelihood_point, grid_points))

    # 4) Heatmap schrittweise füllen
    n_rho = len(rho0_vals)
    n_rs  = len(rs_vals)
    heatmap = np.empty((n_rho, n_rs))
    idx = 0
    for i in range(n_rho):
        for j in range(n_rs):
            heatmap[i, j] = -ll_vals[idx]
            idx += 1
    
    heatmap -= heatmap.min()
    
    # Dynamischer Cutoff bei 5/6 des Maximalwerts
    vmin = 0
    vmax = heatmap.max()
    cutoff_value = vmin + 5/6 * (vmax - vmin)

    class CutoffNormalize(colors.Normalize):
        def __init__(self, vmin, vmax, cutoff, clip=False):
            super().__init__(vmin, vmax, clip)
            self.cutoff = cutoff

        def __call__(self, value, clip=None):
            normalized = super().__call__(value, clip)
            normalized = np.where(normalized >= self.cutoff, 1.0, normalized)
            return normalized

    norm = CutoffNormalize(vmin=vmin, vmax=vmax, cutoff=cutoff_value)

    plt.figure()
    plt.imshow(heatmap, origin='lower',
               extent=[rs_vals[0], rs_vals[-1], rho0_vals[0], rho0_vals[-1]],
               aspect='auto', cmap='viridis', norm=norm)
    plt.xlabel(r'$\log_{10}(r_s)$')
    plt.ylabel(r'$\log_{10}(\rho_0)$')
    plt.colorbar(label='-ΔLog-Likelihood')

    if filename:
        import os
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

    end = time.perf_counter()
    print(f"Heatmap dauerte {end - start:.4f} Sekunden")


    return heatmap




def compute_heatmap_adaptive(rho0_vals, rs_vals, r_proj, v_los, r_pl, gamma_fixed,
                            r_min, r_max, filename, coarse_resolution=10, fine_resolution=20, n_processes=4):
    
    """
    Adaptive Heatmap: Erst grob, dann fein um das Minimum.
    """
    print("🎯 Starte adaptive Heatmap-Berechnung...")
    
    # 0) Datenmaskierung: nur Sterne mit r_min <= r_proj <= r_max verwenden
    mask = (r_proj >= r_min) & (r_proj <= r_max)
    r_proj_cut = r_proj[mask]
    v_los_cut  = v_los[mask]
    
    # Phase 1: Grobes Grid
    print("   Phase 1: Grobes Grid...")
    coarse_rho0 = np.linspace(rho0_vals[0], rho0_vals[-1], coarse_resolution)
    coarse_rs = np.linspace(rs_vals[0], rs_vals[-1], coarse_resolution)
    
    coarse_heatmap = compute_heatmap(
        coarse_rho0, coarse_rs, r_proj_cut, v_los_cut, r_pl, gamma_fixed, None, n_processes=2, grid_resolution=coarse_resolution)
    
    # Minimum finden
    min_idx = np.unravel_index(np.argmin(coarse_heatmap), coarse_heatmap.shape)
    best_rho0 = coarse_rho0[min_idx[0]]
    best_rs = coarse_rs[min_idx[1]]
    
    print(f"   Grobes Minimum bei: log₁₀(ρ₀)={best_rho0:.2f}, log₁₀(rs)={best_rs:.2f}")
    
    # Phase 2: Feines Grid um das Minimum
    print("   Phase 2: Feines Grid um Minimum...")
    rho0_range = (rho0_vals[-1] - rho0_vals[0]) / fine_resolution
    rs_range = (rs_vals[-1] - rs_vals[0]) / fine_resolution
    
    fine_rho0 = np.linspace(max(best_rho0 - rho0_range, rho0_vals[0]),
                            min(best_rho0 + rho0_range, rho0_vals[-1]), fine_resolution)
    fine_rs = np.linspace(max(best_rs - rs_range, rs_vals[0]),
                          min(best_rs + rs_range, rs_vals[-1]), fine_resolution)
    
    fine_heatmap = compute_heatmap(fine_rho0, fine_rs, r_proj_cut, v_los_cut, r_pl, gamma_fixed, filename, n_processes=4, grid_resolution=fine_resolution) 
    return fine_heatmap


# =====================
# Mock-Erzeugung & Fit
# =====================


def fit_mock_sample(sample_size, num_samples=10, r_pl=1.0):
    
    gamma_fixed = 1.0  # oder 0.0 für Core-Profile
    
    parameter = dict(
        rho0=6.4e7,   # [M⊙/kpc^3]
        rs=r_pl,       # [kpc]
        gamma=1.0,    # inner slope
        rstar=r_pl,    # [kpc]
        rlim=4*r_pl,     # [kpc]
        vlim=30.0,   # [km/s]
        beta=0        # anisotropy
    ) #Cusp/Core gamma=1/0 ; I/II r_s=1/0.2
    model = Plummer.Model(**parameter)

    profiles = []
    r_vals = np.logspace(-2, 1, 150)

    for i in range(num_samples):
        print(f"→ Sample {i+1}/{num_samples} für N={sample_size}")
        try:
            _sigma_los_cache.clear()
            _mass_gnfw_analytic_scalar_cached.cache_clear()
            samples = rejection_sample(model_class=model,samplesize=sample_size,r_vr_vt=True)
        except Exception as e:
            print(f"⚠️ Fehler beim Sampling: {e}")
            continue

        samples = np.array(samples)
        positions = samples[:3]
        velocities = samples[3:]
        r_proj = np.linalg.norm(positions[:2], axis=0)
        v_los = velocities[2]
        if i == 0:  # nur für erste Realisierung plotten
            plot_stellar_positions_2d(positions, sample_size, r_pl = r_pl,
                                     save_path=f'heatmaps/stellar_positions_N{sample_size}.png')
        
        
 #----------------------------       
        # True-Werte setzen
        rho0_true, rs_true, gamma_true, r_pl_true = 6.4e7, r_pl, 1.0, r_pl

        # Binned Dispersionsmittelwerte & Fehler berechnen (wie im Code)
        n_bins_t = min(int(np.sqrt(sample_size)),15)
        bins_t = np.logspace(np.log10(r_proj.min()*0.9), np.log10(r_proj.max()*1.1), n_bins_t+1)
        r_centers = 0.5 * (bins_t[:-1] + bins_t[1:])
        sigmas_true = sigma_los_vectorized(r_proj, rho0_true, rs_true, gamma_true, r_pl_true)
        ll_true = logL_single_star_numba(r_proj, v_los, sigmas_true)
#------------------------   

        use_single_star = (sample_size <= 100000)
        #bounds = [(1e7, 5e8), (0.05, 0.8)]
        bounds = [(4e6, 1e9), (0.3, 3)]

        if use_single_star:
            print("🔬 Verwende beschleunigten Single-Star-Fit")
            res = fit_dark_matter(r_proj, v_los, r_pl, gamma_fixed, bounds, r_proj.min(), r_proj.max(), n_grid=300)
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
        rho0_vals = np.linspace(np.log10(bounds[0][0]), np.log10(bounds[0][1]), 50)
        rs_vals = np.linspace(np.log10(bounds[1][0]), np.log10(bounds[1][1]), 50)
        if i==0 and sample_size <= 5000:
            heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
            compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed, heatmap_file, n_processes=4, grid_resolution=35)
            #compute_heatmap_adaptive(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, coarse_resolution=10, fine_resolution=20, n_processes=4)

        if i==0 and sample_size > 5000:
            heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
            compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed, heatmap_file, n_processes=2, grid_resolution=20)
            #compute_heatmap_adaptive(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, coarse_resolution=10, fine_resolution=20, n_processes=4)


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
            # Erweiterte Plot-Erstellung mit Faktor-Analyse
            plt.figure(figsize=(14, 6))
            
            # Subplot 1: Original-Vergleich mit Korrektur-Faktor
            plt.subplot(1, 3, 1)
            plt.plot(r_proj, sigmas_true, '.', label='True model', markersize=8, alpha=0.7)
            plt.plot(r_proj, sigmas_fit_vec, '*', label='Fit model', markersize=8, alpha=0.7)
            
            
            # Berechne mittleren Korrektur-Faktor
            factor = np.mean(sigmas_fit_vec / sigmas_true)
            diff_sigma = sigmas_fit_vec - sigmas_true
            mean_diff = np.mean(diff_sigma)
            std_diff = np.std(diff_sigma)
            plt.plot(r_proj, factor * sigmas_true, '.', label=f'True × {factor:.3f}',  markersize=8, alpha=0.7)
            plt.plot(r_proj, sigmas_true + mean_diff, '.', label=f'True + {mean_diff:.3f} km/s', markersize=8, alpha=0.7)
        
            plt.xlabel('r [kpc]')
            plt.ylabel(r'$\sigma_\mathrm{los}$ [km/s]')
            plt.legend()
            plt.title('sigma_los: True vs. Fit mit Korrektur-Faktor')
            plt.grid(True, alpha=0.3)
            
            
            # Plot 2: Differenz vs. Radius
            plt.subplot(1,3,2)
            plt.plot(r_proj, diff_sigma, 'o', label='Fit - True')
            plt.axhline(mean_diff, color='red', linestyle='--', label='Mittlere Differenz')
            plt.xlabel('Radius r [kpc]')
            plt.ylabel(r'$\sigma_\mathrm{fit} - \sigma_\mathrm{true}$ [km/s]')
            plt.title('Differenz der Dispersionen vs. Radius')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            
            
            # Subplot 2: Faktor-Analyse
            plt.subplot(1, 3, 3)
            factor_ratio = sigmas_fit_vec / sigmas_true
            plt.plot(r_proj, factor_ratio, 'o', label='Fit/True ratio', markersize=6, alpha=0.7)
            plt.axhline(y=np.mean(factor_ratio), color='red', linestyle='--',
                        label=f'Mittlerer Faktor: {np.mean(factor_ratio):.3f}')
            plt.xlabel('r [kpc]')
            plt.ylabel(r'$\sigma_\mathrm{fit} / \sigma_\mathrm{true}$')
            plt.legend()
            plt.title('Verhältnis Fit/True vs. Radius')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            filename_enhanced = f'diagnostic_plots/sigma_los_enhanced_sample{sample_size}_i{i+1}.png'
            plt.savefig(filename_enhanced, dpi=150, bbox_inches='tight')
            plt.close()

            # Zusätzliche Ausgabe der Faktor-Statistik
            print(f"   Mittlerer Faktor: {np.mean(factor_ratio):.3f}")
            print(f"   Standardabweichung: {np.std(factor_ratio):.3f}")
            print(f"   Min/Max Faktor: {np.min(factor_ratio):.3f}/{np.max(factor_ratio):.3f}")
            print(f"Mittlere konstante Verschiebung (Differenz): {mean_diff:.4f} km/s")
            print(f"Standardabweichung der Differenz: {std_diff:.4f} km/s")

            # Log-Likelihood für Fit-Parameter
            
            print(f"Likelihood True Params: {ll_true:.2f}")
            print(f"Likelihood Fit Params: {ll_fit:.2f}")
        
            print(f"✅ Fit {i+1}: rho_0={rho0_fit:.2e}, r_s={rs_fit:.2f}")
        else:
            print(f"❌ Fit {i+1} fehlgeschlagen")
            
        with open(CSV_FILE, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow({
                'sample_size': sample_size,
                'realization': i+1,
                'mean_factor': np.mean(factor_ratio),
                'std_factor': np.std(factor_ratio),
                'min_factor': np.min(factor_ratio),
                'max_factor': np.max(factor_ratio),
                'mean_diff': mean_diff,
                'std_diff': std_diff,
                'll_true': ll_true,
                'll_fit': ll_fit,
                'rho0_fit': rho0_fit,
                'rs_fit': rs_fit
                })

    if not profiles:
        return r_vals, np.full((1, len(r_vals)), np.nan)
    return r_vals, np.array(profiles)  
        


# =====================
# Plot-Erstellung
# =====================

def plot_profiles_all_sizes():
    sample_sizes = [20,100,1000,10000]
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
    plot_profiles_all_sizes()
    _sigma_los_cache.clear()
    _mass_gnfw_analytic_scalar_cached.cache_clear()

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()                   # nötig, falls EXE gebaut wird
    main()