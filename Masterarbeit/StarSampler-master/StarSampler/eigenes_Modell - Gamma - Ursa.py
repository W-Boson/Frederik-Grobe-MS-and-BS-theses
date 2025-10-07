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
from j_factor_implementation import (
    compute_j_factor_angular,
    j_factor_uncertainty_propagation, 
    analyze_dwarf_with_j_factor
)
import time

CSV_FILE = 'diagnostic_statistics.csv'
CSV_FIELDS = [
'sample_size', 'realization',
'mean_factor', 'std_factor', 'min_factor', 'max_factor',
'mean_diff', 'std_diff',
'll_true', 'll_fit', 'rho0_fit', 'rs_fit', 'gamma_fit'
]
# Falls Datei noch nicht existiert, erstelle sie mit Header
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()


R_GRID = np.logspace(-2, 2, 200)       
GAMMA_GRID = np.linspace(0, 1.2, 200)  
HYP = np.zeros((len(R_GRID), len(GAMMA_GRID)))

for i, r_norm in enumerate(R_GRID):
    for j, gamma_val in enumerate(GAMMA_GRID):
        HYP[i, j] = hyp2f1(3 - gamma_val, 3 - gamma_val, 4 - gamma_val, -r_norm)
print("✅ Hypergeometrie-Lookup-Tabelle fertig gebaut!")



@njit(fastmath=True, inline='always')
def hyp2f1_lookup(r, r_s, gamma):
    # Normierung
    r_norm = r / r_s
    # Suche Indizes i,j
    i = np.searchsorted(R_GRID, r_norm) - 1
    j = np.searchsorted(GAMMA_GRID, gamma) - 1
    # Clamp auf Gitter
    if i < 0: i = 0
    elif i >= len(R_GRID)-1: i = len(R_GRID)-2
    if j < 0: j = 0
    elif j >= len(GAMMA_GRID)-1: j = len(GAMMA_GRID)-2

    # Binäre Interpolationsgewichte
    r1, r2 = R_GRID[i], R_GRID[i+1]
    g1, g2 = GAMMA_GRID[j], GAMMA_GRID[j+1]
    wr = (r_norm - r1)/(r2 - r1)
    wg = (gamma - g1)/(g2 - g1)

    # Eckwerte aus Tabelle
    m11 = HYP[i, j]
    m12 = HYP[i, j+1]
    m21 = HYP[i+1, j]
    m22 = HYP[i+1, j+1]

    # Bilineare Interpolation
    return ( (1-wr)*(1-wg)*m11 + (1-wr)*wg*m12 + wr*(1-wg)*m21 + wr*wg*m22)



##########################
# Hilfsfunktionen für Log-Raum
##########################

def to_physical_space(p_log):
    """Transformiert (log10(rho_0), log10(r_s)) nach (rho_0, r_s)"""
    log_rho_0, log_r_s, gamma = p_log
    return 10**log_rho_0, 10**log_r_s, gamma

def get_log_bounds(bounds):
    """Rechnet lineare bounds nach log10-Space um"""
    (rho0_min, rho0_max), (rs_min, rs_max), (gamma_min, gamma_max) = bounds
    return [(np.log10(rho0_min), np.log10(rho0_max)),
            (np.log10(rs_min),   np.log10(rs_max)),
            (gamma_min, gamma_max)]

# =====================
# gNFW & Plummer-Profil
# =====================
@njit(fastmath=True, inline='always')
def gnfw_density(r, rho_0, r_s, gamma):
    return rho_0 * (r / r_s)**(-gamma) * (1 + r / r_s)**(gamma - 3)

@njit(fastmath=True, inline='always')
def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

@njit(fastmath=True, inline='always')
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

# Numba-Version
@njit(fastmath=True, inline='always')
def mass_gnfw_analytic_scalar(r, rho_0, r_s, gamma):
    G = 4.302e-6
    x = r / r_s
    
    if abs(gamma - 0.0) < 1e-5:
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - r * (3 * r + r_s) / (2 * (r + r_s)**2))
    elif abs(gamma - 1.0) < 1e-5:
        return 4 * G * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - r / (r + r_s))
    else:
        #return mass_enclosed_trapz(r, rho_0, r_s, gamma)
        prefactor = 4 * G * np.pi * rho_0 * r_s**3 / (3 - gamma)
        return prefactor * x**(3 - gamma) * hyp2f1_lookup(r, r_s, gamma)
    
@njit(fastmath=True)
def mass_gnfw_vectorized(r_array, rho_0, r_s, gamma):
    """Vektorisierte Version von mass_gnfw_analytic_scalar"""
    result = np.empty(len(r_array))
    for i in range(len(r_array)):
        result[i] = mass_gnfw_analytic_scalar(r_array[i], rho_0, r_s, gamma)
    return result

#------- Cache-Version
@lru_cache(maxsize=None)
def mass_gnfw_analytic_scalar_cached(r, rho_0, r_s, gamma):
    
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
        return prefactor * x**(3 - gamma) * hyp2f1_lookup(r, r_s, gamma)

def mass_gnfw_cached(r, rho_0, r_s, gamma):
    # Wrapper: akzeptiert Array oder Skalar
    r = np.atleast_1d(r)
    return np.array([mass_gnfw_analytic_scalar_cached(float(ri), rho_0, r_s, gamma) for ri in r])
#------------------

def sigma_los_scalar(r, rho_0, r_s, gamma, r_pl):
    if abs(gamma - 0.0) < 1e-5 or abs(gamma - 1.0) < 1e-5:
        return sigma_los_scalar_fast(r, rho_0, r_s, gamma, r_pl)
    else:
        return sigma_los_scalar_general(r, rho_0, r_s, gamma, r_pl)

@njit(fastmath=True, parallel=True)
def sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl):
    """Adaptive vectorized Version"""
    sigmas = np.empty(r_proj.shape)
    for i in prange(r_proj.size):
        sigmas[i] = sigma_los_scalar_fast(r_proj[i], rho_0, r_s, gamma, r_pl)
    return sigmas

@njit(fastmath=True)
def sigma_los_scalar_fast_2(r, rho_0, r_s, gamma, r_pl):
    epsilon = 1e-3
    R_max=10*r_pl
    r3d = np.linspace(r + epsilon, R_max, 100)
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d_valid = r3d[valid]

    result = []

    for r_i in r3d_valid:
        r_arr = np.linspace(r_i + 1e-5, R_max, 100)
        M_arr = np.array([mass_gnfw_analytic_scalar(ri, rho_0, r_s, gamma) for ri in r_arr])
        integrand = plummer_density(r_arr, r_pl) * M_arr / r_arr**2
        integral = np.trapezoid(integrand, r_arr)
        result.append(integral)

    nusigma_r2 = np.array(result)
    num = np.trapezoid(nusigma_r2 * r3d_valid / np.sqrt(delta[valid]), r3d_valid)
    #nu_arr = plummer_density(r3d_valid, r_pl)
    #denom = np.trapezoid(nu_arr * r3d_valid / np.sqrt(delta[valid]), r3d_valid)
    denom = plummer_surface_density(r, r_pl)

    return np.sqrt(num / denom)

@njit(fastmath=True)
def sigma_los_scalar_fast(r, rho_0, r_s, gamma, r_pl):
    epsilon = 1e-3
    R_max = 10 * r_pl
    r3d = np.linspace(r + epsilon, R_max, 64)
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d_valid = r3d[valid]
    integrals = np.empty(len(r3d_valid)) 
    
    for i in range(len(r3d_valid)):
        r_i = r3d_valid[i]
        if r_i < 2 * r_s:
            N_points = 64
        elif r_i < 5 * r_s:
            N_points = 32
        else:
            N_points = 16
        
        r_arr = np.linspace(r_i + 1e-5, R_max, N_points)
        M_arr = mass_gnfw_vectorized(r_arr, rho_0, r_s, gamma)
        integrand = plummer_density(r_arr, r_pl) * M_arr / (r_arr * r_arr)
        try:
            integrals[i] = np.trapz(integrand, r_arr)
        except:
            # Fallback auf feste 100-Punkte-Integration
            r_arr = np.linspace(r_i+1e-5, R_max, 100)
            M_arr = mass_gnfw_vectorized(r_arr, rho_0, r_s, gamma)
            integrand = plummer_density(r_arr, r_pl) * M_arr / (r_arr * r_arr)
            integrals[i] = np.trapz(integrand, r_arr)
    
    nusigma_r2 = integrals
    delta_valid = delta[valid]
    num = np.trapz(nusigma_r2 * r3d_valid / np.sqrt(delta_valid), r3d_valid)
    denom = plummer_surface_density(r, r_pl)
    
    return np.sqrt(num / denom)

def sigma_los_scalar_general(r, rho_0, r_s, gamma, r_pl):
    epsilon = 1e-3
    R_max=10*r_pl
    r3d = np.linspace(r + epsilon, R_max, 100)
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d_valid = r3d[valid]

    result = []

    for r_i in r3d_valid:
        r_arr = np.linspace(r_i + 1e-5, R_max, 100)
        M_arr = np.array([mass_gnfw_analytic_scalar_cached(ri, rho_0, r_s, gamma) for ri in r_arr])
        integrand = plummer_density(r_arr, r_pl) * M_arr / r_arr**2
        integral = np.trapezoid(integrand, r_arr)
        result.append(integral)

    nusigma_r2 = np.array(result)
    num = np.trapezoid(nusigma_r2 * r3d_valid / np.sqrt(delta[valid]), r3d_valid)
    #nu_arr = plummer_density(r3d_valid, r_pl)
    #denom = np.trapezoid(nu_arr * r3d_valid / np.sqrt(delta[valid]), r3d_valid)
    denom = plummer_surface_density(r, r_pl)

    return np.sqrt(num / denom)
    return result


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

@njit(fastmath=True, parallel=True)
def logL_single_star_numba(r_proj, v_los, sigmas):
    ll = 0.0
    delta_v=2 # km/s velocity measurement-error
    for i in prange(r_proj.size):
        s2 = sigmas[i]**2
        ll += -0.5 * (np.log(2 * np.pi * (s2+delta_v**2)) + (v_los[i]**2) / (s2+delta_v**2))
    return ll




def fit_dark_matter(r_proj, v_los, r_pl, bounds, r_min, r_max, max_runtime=300, maxiter=50, popsize=5, seed=42):
    # Transformiere bounds in log10-space
    log_bounds = get_log_bounds(bounds)    
    start_time = time.time()

    def negL_log(pars_log):
        rho_0, r_s, gamma = to_physical_space(pars_log)
        sigmas = sigma_los_model_cached(r_proj, rho_0, r_s, gamma, r_pl)
        return -logL_single_star_numba(r_proj, v_los, sigmas)

    def callback(xk, convergence):
        elapsed = time.time() - start_time
        if elapsed > max_runtime:
            # Rückgabe True bricht die Optimierung ab
            print(f"Abbruch nach {elapsed:.1f}s (max_runtime={300}s)")
            return True

    res = differential_evolution(negL_log, log_bounds, maxiter=maxiter, popsize=popsize, seed=seed, callback=callback, tol=0.01)
    # Feintuning mit minimize
    res_local = minimize(negL_log, res.x, bounds=log_bounds, method="L-BFGS-B")
    return res_local


# =====================
# Binned Likelihood
# =====================

@njit(fastmath=True, parallel=True)
def gaussian_logL_numba(sigma_o, sigma_m, err_o):
    s = 0.0
    for i in prange(len(sigma_o)):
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
                    filename, n_processes, grid_resolution, chunk_size=256):
    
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
    chunks = [grid_points[i:i+chunk_size] 
              for i in range(0, len(grid_points), chunk_size)]
    
    def process_likelihood_chunk(chunk):
        return [fast_likelihood_point(point) for point in chunk]

    # Benutze ThreadPoolExecutor statt Pool
    with ThreadPoolExecutor(max_workers=n_processes) as executor:
        chunk_results = list(executor.map(process_likelihood_chunk, chunks))
    
    ll_vals = []
    for chunk_result in chunk_results:
        ll_vals.extend(chunk_result)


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


# ---------------------------
# Beispiel-Daten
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
# Fit durchführen
# ---------------------------
bounds = [(4e6, 1e9), (0.3, 3), (0, 1.2)]
r_pl=0.5

print("🔬 Verwende beschleunigten Single-Star-Fit")
start = time.perf_counter()
res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=30, popsize=5, seed=42)
end = time.perf_counter()
print(f"Optimierung dauerte {end - start:.4f} Sekunden")



# ---------------------------
# Plotten
# ---------------------------

# ---------------------------
# Figure 1: Dichteprofil aus Fit
# ---------------------------
r_vals = np.logspace(-2, 1, 100)
rho_vals = gnfw_density(r_vals, *res.x)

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

rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)

r_smooth = np.logspace(np.log10(0.01), np.log10(2.0), 100)  # 0.01 bis 2 kpc

sigma_fit_smooth = sigma_los_vectorized(r_smooth, rho0_fit, rs_fit, gamma_fit, r_pl)
sigma_fit_data = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl)

# Plot erstellen
plt.figure(figsize=(8, 6))
#plt.scatter(r_proj, np.abs(v_los), alpha=0.6, s=30, c='lightblue', label=f'Data points (N={len(r_proj)})', edgecolors='blue', linewidth=0.5)
plt.plot(r_smooth, sigma_fit_smooth, 'r-', linewidth=2.5, 
         label=f'Fit: ρ₀={rho0_fit:.1e} M☉/kpc³, rs={rs_fit:.2f} kpc, γ={gamma_fit:.2f}')
plt.plot(r_proj, sigma_fit_data, 'ro', markersize=5, alpha=0.8,
         label='Model at data points')
plt.show()
# Binned data
r_bins = np.logspace(np.log10(r_proj.min()), np.log10(r_proj.max()), 8)
digitized = np.digitize(r_proj, r_bins)
r_bin_centers = []
sigma_bin_means = []
sigma_bin_stds = []

for i in range(1, len(r_bins)):
    mask = digitized == i
    if np.sum(mask) > 2:  # Mindestens 3 Sterne pro Bin
        r_bin_centers.append(np.mean(r_proj[mask]))
        velocities = np.abs(v_los[mask])
        sigma_bin_means.append(np.mean(velocities))
        sigma_bin_stds.append(np.std(velocities) / np.sqrt(len(velocities)))  # SEM

if r_bin_centers:  # Falls Bins existieren
    plt.errorbar(r_bin_centers, sigma_bin_means, yerr=sigma_bin_stds, 
                 fmt='ks', markersize=6, capsize=3, capthick=1.5,
                 label='Binned data (±SEM)', alpha=0.8)

# Formatierung
plt.xlabel('Projected Radius r [kpc]', fontsize=12)
plt.ylabel('σ_los [km/s]', fontsize=12)
plt.xscale('log')
plt.yscale('log')
plt.grid(True, alpha=0.3, which='both')
plt.legend(fontsize=10)
plt.title(f'Figure 3: σ_los Profile - Ursa Minor\n'
          f'r_pl = {r_pl} kpc, Fit Success: {res.success}', fontsize=11)

plt.xlim(0.008, 2.5)
plt.ylim(1, 50)

plt.tight_layout()
plt.show()

# Zusätzlich: Fit-Statistiken ausgeben
ll_fit = logL_single_star_numba(r_proj, v_los, sigma_fit_data)
print(f" \n📊 Fit-Statistiken:")
print(f"   Log-Likelihood: {ll_fit:.2f}")
print(f"   ρ₀ = {rho0_fit:.2e} M☉/kpc³")  
print(f"   rs = {rs_fit:.3f} kpc")
print(f"   γ  = {gamma_fit:.3f}")
print(f"   r_pl = {r_pl} kpc")

# Residuen-Analyse (optional)
residuals = np.abs(v_los) - sigma_fit_data
mean_residual = np.mean(residuals)
std_residual = np.std(residuals)
print(f"   Residuen: μ = {mean_residual:.2f} ± {std_residual:.2f} km/s")