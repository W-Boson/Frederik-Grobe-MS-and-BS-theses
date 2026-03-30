# -*- coding: utf--*-
"""
Created on Wed Jul 16 14:41:16 2025

@author: micro
"""
import csv
import logging
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from scipy.stats import binned_statistic
import Plummer
import Eddington
from simple_stellar_plot import plot_stellar_positions_2d
from star_sampler import rejection_sample
from scipy.special import hyp2f1
from scipy import stats
from scipy.interpolate import RegularGridInterpolator
from concurrent.futures import ThreadPoolExecutor
from scipy.special import gammaln
from numba import njit, prange
from scipy.optimize import differential_evolution, minimize
import time
import pandas as pd

#True-Werte
gamma_glob=0.0
r_s_glob=0.2
r_p_glob=r_s_glob
rho_0_glob=6.4e7
glob_bounds=[(1e5, 1e10), (0.1, 10.0), (-1, 2.9)]
#glob_bounds=[(1e5, 1e10), (0.1, 10.0), (-1, 2.9)]


# Logger Konfiguration
logger = logging.getLogger()
if not logger.hasHandlers():  # Verhindert doppelte Handler
    logger.setLevel(logging.DEBUG)
    
    # Konsole (für normale Ausgaben)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    
    # Datei (für vollständige Logs mit Timestamps)
    fh = logging.FileHandler('analysis_log.txt', mode='w')
    fh.setLevel(logging.DEBUG) 
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    logger.addHandler(ch)
    logger.addHandler(fh)

CSV_FILE = 'diagnostic_statistics.csv'
CSV_FIELDS = [
'sample_size', 'realization',
'mean_factor', 'std_factor', 'min_factor', 'max_factor',
'mean_diff', 'std_diff',
'll_true', 'll_fit', 'rho0_fit', 'rs_fit', 'gamma_fit','log10_J_point'
]
# Falls Datei noch nicht existiert, erstelle sie mit Header
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()


r_fine = np.logspace(-4, 0, 2048)    
r_coarse = np.logspace(0, 2, 2048)   
R_GRID = np.concatenate([r_fine, r_coarse[1:]])   
GAMMA_GRID = np.linspace(-1, 3, 2000)
HYP = np.zeros((len(R_GRID), len(GAMMA_GRID)))

for i, r_norm in enumerate(R_GRID):
    for j, gamma_val in enumerate(GAMMA_GRID):
        HYP[i, j] = hyp2f1(3 - gamma_val, 3 - gamma_val, 4 - gamma_val, -r_norm)
logger.info("Hypergeometrie-Lookup-Tabelle fertig gebaut")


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
# Hilfsfunktionen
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


def Phi(r, rho_0, r_s, gamma):
    """Gravitationspotential für gNFW"""
    
    G = 4.302e-6  # kpc (km/s)^2 / M_sun
    if r < 1e-6:
        r = 1e-6
    x = r / r_s
    prefactor = -4*np.pi*G*rho_0*r_s**3 / r
    
    if np.isclose(gamma, 0.0):
        term = (np.log(1 + x) - x/(2*(1 + x)) - x**2/(2*(1 + x)**2))
    elif np.isclose(gamma, 1.0):
        term = np.log(1 + x)
    elif np.isclose(gamma, 2.0):
        term = (x - np.log(1 + x))
    else:
        a = 2 - gamma
        b = 2 - gamma
        c = 3 - gamma
        term = hyp2f1(a, b, c, -x)
    return prefactor * term


def v_esc(r, rho_0, r_s, gamma):
    phi_r = Phi(r, rho_0, r_s, gamma)
    # phi_r < 0, so the sqrt is well-defined
    return np.sqrt(-2 * phi_r)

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
        return 4 * np.pi * G * rho_0 * r_s**3 * (np.log(1 + x) - r * (3 * r + r_s) / (2 * (r + r_s)**2))
    elif abs(gamma - 1.0) < 1e-5:
        return 4 * np.pi * G * rho_0 * r_s**3 * (np.log(1 + x) - r / (r + r_s))
    else:
        #return mass_enclosed_trapz(r, rho_0, r_s, gamma)
        prefactor = 4 * np.pi * G * rho_0 * r_s**3 / (3 - gamma)
        return prefactor * x**(3 - gamma) * hyp2f1_lookup(r, r_s, gamma)
    
@njit(fastmath=True)
def mass_gnfw_vectorized(r_array, rho_0, r_s, gamma):
    """Vektorisierte Version von mass_gnfw_analytic_scalar"""
    result = np.empty(len(r_array))
    for i in range(len(r_array)):
        result[i] = mass_gnfw_analytic_scalar(r_array[i], rho_0, r_s, gamma)
    return result
#------------------

@njit(fastmath=True, parallel=True)
def sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl, a = 32):
    """Adaptive vectorized Version"""
    sigmas = np.empty(r_proj.shape)
    for i in prange(r_proj.size):
        sigmas[i] = sigma_los_scalar_fast(r_proj[i], rho_0, r_s, gamma, r_pl, a)
    return sigmas

@njit(fastmath=True)
def sigma_los_scalar_fast(r, rho_0, r_s, gamma, r_pl, a = 32):
    epsilon = 1e-3
    R_max = 16 * r_pl
    #r3d = np.linspace(r + epsilon, R_max, 4*a)
    r3d = np.logspace(np.log10(r + epsilon), np.log10(R_max), 4*a)
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d_valid = r3d[valid]
    integrals = np.empty(len(r3d_valid)) 
    
    for i in range(len(r3d_valid)):
        r_i = r3d_valid[i]
        if r_i < 1 * r_s:
            N_points = 4*a
        elif r_i < 5 * r_s:
            N_points = 2*a
        else:
            N_points = 1*a
        
        #r_arr = np.linspace(r_i + 1e-5, R_max, N_points)
        r_arr = np.logspace(np.log10(r_i + 1e-5), np.log10(R_max),N_points)
        M_arr = mass_gnfw_vectorized(r_arr, rho_0, r_s, gamma)
        integrand = plummer_density(r_arr, r_pl) * M_arr / (r_arr * r_arr)
        try:
            integrals[i] = np.trapezoid(integrand, r_arr)
        except:
            # Fallback auf feste 100-Punkte-Integration
            r_arr = np.linspace(r_i+1e-5, R_max, 64)
            M_arr = mass_gnfw_vectorized(r_arr, rho_0, r_s, gamma)
            integrand = plummer_density(r_arr, r_pl) * M_arr / (r_arr * r_arr)
            integrals[i] = np.trapezoid(integrand, r_arr)
    
    nusigma_r2 = integrals
    delta_valid = delta[valid]
    num = np.trapezoid(nusigma_r2 * r3d_valid / np.sqrt(delta_valid), r3d_valid)
    #nu_arr = plummer_density(r3d_valid, r_pl)
    #denom = np.trapezoid(nu_arr * r3d_valid / np.sqrt(delta[valid]), r3d_valid)
    denom = plummer_surface_density(r, r_pl)
    
    return np.sqrt(num / denom)


_sigma_los_cache = {}

def sigma_los_model_cached(r_proj, rho_0, r_s, gamma, r_pl, a = 32):
    key = (tuple(r_proj), rho_0, r_s, gamma, r_pl)
    if key in _sigma_los_cache:
        return _sigma_los_cache[key]

    result = sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl, a)
    _sigma_los_cache[key] = result
    return result

# =====================
# Single Likelihood
# =====================

@njit(fastmath=True, parallel=True)
def logL_single_star_numba(r_proj, v_los, r_pl, sigmas, use_weight=True, weight_scale=0.8):
    ll = 0.0
    delta_v = 2.0 # km/s velocity measurement-error
    for i in prange(r_proj.size):
        s2 = sigmas[i]**2
        ll_star = -0.5 * (np.log(2 * np.pi * (s2+delta_v**2)) + (v_los[i]**2) / (s2+delta_v**2))
        if use_weight:
            weight = np.exp(-0.5 * (r_proj[i] / r_pl*weight_scale)**2)
        else:
            weight = 1.0
        ll += weight * ll_star
    return ll


def fit_dark_matter(r_proj, v_los, r_pl, bounds, r_min, r_max, max_runtime=300, maxiter=50, popsize=15, seed=35, a=32):
    # Transformiere bounds in log10-space
    log_bounds = get_log_bounds(bounds)    
    start_time = time.time()

    def negL_log(pars_log):
        try:
            rho_0, r_s, gamma = to_physical_space(pars_log)
            
            if not (np.isfinite(rho_0) and np.isfinite(r_s) and np.isfinite(gamma)):
                return 1e10
            if rho_0 <= 0 or r_s <= 0:
                return 1e10
                
            sigmas = sigma_los_model_cached(r_proj, rho_0, r_s, gamma, r_pl, a)
            
            if not np.all(np.isfinite(sigmas)):
                return 1e10
                
            ll = logL_single_star_numba(r_proj, v_los, r_pl, sigmas)
            if not np.isfinite(ll):
                return 1e10
            
            log_prior_rho0 = -0.5 * ((np.log10(rho_0) - np.log10(rho_0_glob)) / 0.5)**2
            log_prior_rs = -0.5 * ((np.log10(r_s) - np.log10(r_s_glob)) / 0.3)**2  
            log_prior_gamma = -0.5 * ((gamma - gamma_glob) / 0.2)**2
            return -logL_single_star_numba(r_proj, v_los, r_pl, sigmas) #- log_prior_rho0 - log_prior_rs - log_prior_gamma
        except Exception:
            return 1e10

    def callback(xk, convergence):
        elapsed = time.time() - start_time
        if elapsed > max_runtime:
            # Rückgabe True bricht die Optimierung ab
            logger.info(f"Abbruch nach {elapsed:.1f}s (max_runtime={300}s)")
            return True

    res = differential_evolution(negL_log, log_bounds, maxiter=maxiter, popsize=popsize, seed=seed, callback=callback, tol=0.1)
    return res
    

# Feintuning mit minimize
    res_local = minimize(negL_log,res.x, bounds=log_bounds,method='L-BFGS-B',
        options={
            'maxiter': 20000,    # statt default 15000
            'ftol': 1e-4,        # statt 2.22e-09
            'gtol': 1e-4,        # statt 1e-05
            'maxfun': 100000     # Max. Funktionsaufrufe
        })
    if not res_local.success:
        logger.info(f"L-BFGS-B nicht konvergiert: {res_local.message}")
    if res_local.fun < res.fun:
        logger.info(f"Polishing verbesserte um {(res.fun - res_local.fun)/res.fun*100:.2f}%")
        return res_local
    else:
        logger.info("DE-Lösung war besser als Polishing")
        return res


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



def fit_dark_matter_binned(neg_logL, bounds, max_runtime=300, maxiter=50, popsize=5, seed=35):
    log_bounds = get_log_bounds(bounds)
    start_time = time.time()

    def callback(xk, convergence):
        if time.time() - start_time > max_runtime:
            logger.info(f"⚠️ Binned-Fit abgebrochen nach {max_runtime}s")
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
        sigma_grid, method='linear', bounds_error=False, fill_value=None)

def fast_likelihood_point(args):
    log_rho0, log_rs, r_proj, v_los, r_pl, gamma_fixed, interpolator = args
    sigmas = interpolator((log_rho0, log_rs))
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

    heatmap = heatmap - heatmap.min()  # Normalisierung auf 0
    vmin = 0
    vmax = heatmap.max() * 0.05    # Bis 5% des Max-Werts
            
    plt.figure()
    plt.imshow(heatmap, 
               origin='lower',
               extent=[rs_vals[0], rs_vals[-1], rho0_vals[0], rho0_vals[-1]],
               aspect='auto',
               cmap='viridis',
               vmin=vmin,
               vmax=vmax)  # Kein custom normalizer!
    plt.colorbar(label='-Log-Likelihood (normalized)')

    if filename:
        import os
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

    end = time.perf_counter()
    logger.info(f"Heatmap dauerte {end - start:.4f} Sekunden")


    return heatmap




def compute_heatmap_adaptive(rho0_vals, rs_vals, r_proj, v_los, r_pl, gamma_fixed,
                            r_min, r_max, filename, coarse_resolution=10, fine_resolution=20, n_processes=4):
    """
    Adaptive Heatmap; Nicht in Benutzung
    """
    logger.info(" Starte adaptive Heatmap-Berechnung...")
    
    # 0) Datenmaskierung: nur Sterne mit r_min <= r_proj <= r_max verwenden
    mask = (r_proj >= r_min) & (r_proj <= r_max)
    r_proj_cut = r_proj[mask]
    v_los_cut  = v_los[mask]
    
    # Phase 1: Grobes Grid
    logger.info("   Phase 1: Grobes Grid...")
    coarse_rho0 = np.linspace(rho0_vals[0], rho0_vals[-1], coarse_resolution)
    coarse_rs = np.linspace(rs_vals[0], rs_vals[-1], coarse_resolution)
    
    coarse_heatmap = compute_heatmap(
        coarse_rho0, coarse_rs, r_proj_cut, v_los_cut, r_pl, gamma_fixed, None, n_processes=2, grid_resolution=coarse_resolution)
    
    # Minimum finden
    min_idx = np.unravel_index(np.argmin(coarse_heatmap), coarse_heatmap.shape)
    best_rho0 = coarse_rho0[min_idx[0]]
    best_rs = coarse_rs[min_idx[1]]
    
    logger.info(f"   Grobes Minimum bei: log₁₀(ρ₀)={best_rho0:.2f}, log₁₀(rs)={best_rs:.2f}")
    
    # Phase 2: Feines Grid um das Minimum
    logger.info("   Phase 2: Feines Grid um Minimum...")
    rho0_range = (rho0_vals[-1] - rho0_vals[0]) / fine_resolution
    rs_range = (rs_vals[-1] - rs_vals[0]) / fine_resolution
    
    fine_rho0 = np.linspace(max(best_rho0 - rho0_range, rho0_vals[0]),
                            min(best_rho0 + rho0_range, rho0_vals[-1]), fine_resolution)
    fine_rs = np.linspace(max(best_rs - rs_range, rs_vals[0]),
                          min(best_rs + rs_range, rs_vals[-1]), fine_resolution)
    
    fine_heatmap = compute_heatmap(fine_rho0, fine_rs, r_proj_cut, v_los_cut, r_pl, gamma_fixed, filename, n_processes=4, grid_resolution=fine_resolution) 
    return fine_heatmap



# =============================================================================
# J-FAKTOR BERECHNUNG FÜR DARK MATTER ANNIHILATION
# =============================================================================

@njit(fastmath=True, cache=True)
def j_factor_los_integrand(s, R, rho_0, r_s, gamma):
    """
    Line-of-sight Integrand für J-Faktor: ρ²(√(s² + R²))
    s : Line-of-sight distance [kpc]
    R : Projected radius [kpc]  
    Returns:
    float : ρ²(r) in [M☉²/kpc⁶]
    """
    r_3d = np.sqrt(s*s + R*R)
    rho = gnfw_density(r_3d, rho_0, r_s, gamma)
    return rho * rho

@njit(fastmath=True, cache=True, parallel=True)
def compute_j_factor_profile(R_array, rho_0, r_s, gamma, r_3d_max, N_s=200):
    J_profile = np.empty(len(R_array))
    
    for i in prange(len(R_array)):
        R = R_array[i]
        # Adaptive s_max basierend auf R
        if R < r_3d_max:
            s_max = np.sqrt(r_3d_max**2 - R**2)
        else:
            s_max = 0.1 * r_s
            
        if s_max > 0.01:
            s_points = np.linspace(-s_max, s_max, N_s)
            integrand = np.empty(N_s)
            for j in range(N_s):
                integrand[j] = j_factor_los_integrand(s_points[j], R, rho_0, r_s, gamma)
            J_profile[i] = np.trapezoid(integrand, s_points)
        else:
            J_profile[i] = 0.0
    
    return J_profile

def compute_j_factor_angular(R_max, rho_0, r_s, gamma, alpha_max, distance_kpc, 
                           N_R=100, N_s=500, integration_method='adaptive'):

    # Konvertiere Winkel zu projiziertem Radius
    alpha_rad = np.radians(alpha_max)
    R_max_angle = distance_kpc * np.tan(alpha_rad)
    R_effective = min(R_max, R_max_angle)

    if integration_method == 'adaptive':
        # Adaptive Integration mit scipy
        def integrand_1d(R):
            J_R = compute_j_factor_profile(np.array([R]), rho_0, r_s, gamma, r_3d_max=5*r_s, N_s=N_s)[0]
            return R * J_R

    # Integration nur über R, phi analytisch als 2π
        R_pts = np.linspace(0.001, R_effective, N_R)
        y_pts = np.array([integrand_1d(R) for R in R_pts])
        J_integrated_R = np.trapezoid(y_pts, R_pts)
        J_integrated = 2 * np.pi * J_integrated_R

    else:
        # Fixed Grid Integration
        R_points = np.linspace(0.001, R_effective, N_R)  # Avoid R=0
        J_profile = compute_j_factor_profile(R_points, rho_0, r_s, gamma,r_3d_max=5*r_s, N_s=N_s)

        # Integration über Ringe: ∫₀^R_max J(R') * R' dR' * 2π
        integrand_R = J_profile * R_points
        J_integrated = 2 * np.pi * np.trapezoid(integrand_R, R_points)

    # Konvertiere Einheiten: [M☉²/kpc⁵] → [GeV²/cm⁵]

    M_sun_GeV = 1.118e57  # GeV/cm²
    kpc_cm = 3.086e21     # cm

    conversion_factor = (M_sun_GeV**2) / (kpc_cm**5)
    J_GeV_cm5 = J_integrated * conversion_factor

    return {
        'J_factor': J_GeV_cm5,
        'log10_J': np.log10(J_GeV_cm5),
        'R_max_used': R_effective,
        'alpha_max': alpha_max,
        'distance_kpc': distance_kpc
    }




# =====================
# Mock-Erzeugung & Fit
# =====================

def fit_mock_sample(sample_size, v, num_samples=10, r_pl=r_p_glob):
    
    gamma_fixed = gamma_glob  # oder 0.0 für Core-Profile
    
    parameter = dict(
        rho0=rho_0_glob,   # [M⊙/kpc^3]
        rs=r_s_glob ,       # [kpc]
        gamma=gamma_glob ,    # inner slope
        rstar=r_p_glob ,    # [kpc]
        rlim=10*r_p_glob ,     # [kpc]
        vlim=40, #v,   # [km/s]
        beta=0        # anisotropy
    ) #Cusp/Core gamma=1/0 ; I/II r_s=1/0.2
    
    model = Plummer.Model(**parameter)

    #model = Eddington.ModelEddington(rho0=rho_0_glob, rs=r_s_glob, gamma=gamma_glob, rstar=r_p_glob)

    profiles = []
    r_vals = np.logspace(-3, 1, 512)

    for i in range(num_samples):
        logger.info(f"→ Sample {i+1}/{num_samples} für N={sample_size}")
        try:
            _sigma_los_cache.clear()
            samples = rejection_sample(model_class=model,samplesize=sample_size,r_vr_vt=True)
        except Exception as e:
            logger.info(f" Fehler beim Sampling: {e}")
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
        rho0_true, rs_true, gamma_true, r_pl_true = rho_0_glob ,r_p_glob ,gamma_glob , r_p_glob

        # Binned Dispersionsmittelwerte & Fehler berechnen (wie im Code)
        if sample_size < 1000:
            n_bins_t = min(int(np.sqrt(sample_size)), 15)
            bins_t = np.logspace(np.log10(r_proj.min()*0.9), np.log10(r_proj.max()*1.1), n_bins_t+1)
        else:
            n_bins_core = 25      # 25 Bins bei r < 1.0 kpc
            n_bins_outer = 12     # 12 Bins bei r >= 1.0 kpc
            r_boundary = 1.0
            
            # Erstelle zwei separate Bin-Arrays
            bins_core = np.linspace(r_proj.min()*0.9, r_boundary, n_bins_core)
            bins_outer = np.logspace(np.log10(r_boundary), np.log10(r_proj.max()*1.1), n_bins_outer)
            
            bins_t = np.unique(np.concatenate([bins_core, bins_outer]))
            logger.info(f"Adaptive Binning: {len(bins_t)} Bins total (Core: {n_bins_core}, Outer: {n_bins_outer})")
        
        r_centers = 0.5 * (bins_t[:-1] + bins_t[1:])
        sigmas_true = sigma_los_vectorized(r_proj, rho0_true, rs_true, gamma_true, r_pl_true)
        ll_true = logL_single_star_numba(r_proj, v_los, r_pl, sigmas_true)
#------------------------   

        use_single_star = (sample_size <= 100000)
        bounds = glob_bounds

        if use_single_star:
            logger.info(" Verwende beschleunigten Single-Star-Fit")
            start = time.perf_counter()
            if sample_size < 1000:
                res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=100, popsize=15, seed=75, a=20)
            elif sample_size < 5000:
                res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=25, popsize=5, seed=75, a=20)
            else:
                res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=6, popsize=3, seed=75, a=20)
            end = time.perf_counter()
            logger.info(f"Optimierung dauerte {end - start:.4f} Sekunden")
        
        else:
            logger.info(" Verwende binned Likelihood")
            
            if sample_size < 1000:
                n_bins = min(int(np.sqrt(sample_size)), 15)
                bins = np.logspace(np.log10(r_proj.min()*0.9), np.log10(r_proj.max()*1.1), n_bins+1)
            else:
                n_bins_core = 25      # 25 Bins bei r < 1.0 kpc
                n_bins_outer = 12     # 12 Bins bei r >= 1.0 kpc
                r_boundary = 1.0
                
                # Erstelle zwei separate Bin-Arrays
                bins_core = np.linspace(r_proj.min()*0.9, r_boundary, n_bins_core)
                bins_outer = np.logspace(np.log10(r_boundary), np.log10(r_proj.max()*1.1), n_bins_outer)

                bins = np.unique(np.concatenate([bins_core, bins_outer]))
                logger.info(f"Adaptive Binning: {len(bins)} Bins total (Core: {n_bins_core}, Outer: {n_bins_outer})")
            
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
            logger.info("Anzahl valider Bins:", np.sum(valid), "von", len(r_centers))
            logger.info("Gesamtzahl Sterne in validen Bins:", np.sum(counts_valid))
            def neg_logL(p_log):
                rho0, rs, gamma = to_physical_space(p_log)
                return -logL_binned((rho0, rs), r_proj, v_los, r_pl, gamma, bins, r_centers, dr, area_cache, nu_cache, valid, r_valid, sigma_o, err_o, counts_valid)
            
            start = time.perf_counter()
            res = fit_dark_matter_binned(neg_logL, bounds, max_runtime=300, maxiter=30, popsize=5, seed=35)
            end = time.perf_counter()
            logger.info(f"Optimierung dauerte {end - start:.4f} Sekunden")
        
#-------------------- Heatmap
        rho0_vals = np.linspace(np.log10(bounds[0][0]), np.log10(bounds[0][1]), 50)
        rs_vals = np.linspace(np.log10(bounds[1][0]), np.log10(bounds[1][1]), 50)
        if i==0 and sample_size <= 5000:
            heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
            compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed, heatmap_file, n_processes=4, grid_resolution=35)
            #compute_heatmap_adaptive(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, coarse_resolution=10, fine_resolution=20, n_processes=4)

  #      if i==0 and sample_size > 5000:
  #          heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
  #          compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed, heatmap_file, n_processes=2, grid_resolution=20)
            #compute_heatmap_adaptive(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, coarse_resolution=10, fine_resolution=20, n_processes=4)
#--------------------

        if res.success and np.all(np.isfinite(res.x)):
            
            rho_fit = gnfw_density(r_vals, *to_physical_space(res.x))
            profiles.append(rho_fit)
            # Fit-Werte
            rho0_fit = to_physical_space(res.x)[0]
            rs_fit = to_physical_space(res.x)[1]
            gamma_fit = to_physical_space(res.x)[2]
            # Modell-Dispersion mit Fit-Parametern
            sigmas_fit_vec = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl)
            ll_fit = logL_single_star_numba(r_proj, v_los, r_pl, sigmas_fit_vec)
            # Berechne mittleren Korrektur-Faktor
            diff_sigma = sigmas_fit_vec - sigmas_true
            mean_diff = np.mean(diff_sigma)
            std_diff = np.std(diff_sigma)
            factor_ratio = sigmas_fit_vec / sigmas_true
            
            # Log-Likelihood für Fit-Parameter
            logger.info(f"Likelihood True Params: {ll_true:.2f}")
            logger.info(f"Likelihood Fit Params: {ll_fit:.2f}")
            logger.info(f" Fit {i+1}: rho_0={rho0_fit:.2e}, r_s={rs_fit:.2f}, gamma={gamma_fit:.2f}")
            
            
# --------------------- Standard J-Faktor (Punkt-Schätzer)
            j_result = compute_j_factor_angular(
                R_max=3.0,  # kpc
                rho_0=rho0_fit,
                r_s=rs_fit, 
                gamma=gamma_fit,
                alpha_max=0.5,  # degrees, standard für dwarf studies
                distance_kpc=50,  # Angenommene Distanz für Mock
                N_R=100,
                N_s=150,
                integration_method='fixed'
            )
            
            # Für größere Samples: Unsicherheitspropagation
            #j_stats = None
            #if sample_size >= 100:
            #    j_stats = j_factor_uncertainty_propagation(
            #        r_proj, v_los, r_pl, bounds,
            #        alpha_max=0.5,
            #        distance_kpc=50,
            #        n_bootstrap=min(200, sample_size),  # Adaptive bootstrap
            #        fit_kwargs={'maxiter': 20, 'popsize': 5}
            #    )
            logger.info(f"   log₁₀(J) = {j_result['log10_J']:.2f}")
            #if j_stats:
            #    logger.info(f"   mit Unsicherheit: +{j_stats['log10_J_68_upper']:.2f}/-{j_stats['log10_J_68_lower']:.2f}")
            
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
                    'rs_fit': rs_fit,
                    'gamma_fit': gamma_fit,
                    'log10_J_point': j_result['log10_J']
                    })
        else:
            logger.info(f" Fit {i+1} fehlgeschlagen")
            if not np.isfinite(res.x[0]):
                logger.info("rho_0 infinite")
            if not np.isfinite(res.x[1]):
                logger.info("r_s infinite")
            if not np.isfinite(res.x[2]):
                logger.info("gamma infinite")
            if not res.success:
                logger.info("Kein Minimum gefunden")   
            with open(CSV_FILE, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writerow({
                    'sample_size': sample_size,
                    'realization': i+1,
                    'mean_factor': float('nan'),
                    'std_factor': float('nan'),
                    'min_factor': float('nan'),
                    'max_factor': float('nan'),
                    'mean_diff': float('nan'),
                    'std_diff': float('nan'),
                    'll_true': float('nan'),
                    'll_fit': float('nan'),
                    'rho0_fit': float('nan'),
                    'rs_fit': float('nan'),
                    'gamma_fit': float('nan'),
                    'log10_J_point': float('nan')
                    })
        
    if not profiles:
        return r_vals, np.full((1, len(r_vals)), np.nan)
    return r_vals, np.array(profiles)  
        

# =====================
# Plot-Erstellung
# =====================

def plot_profiles_all_sizes():
    sample_sizes = [20,100,1000, 10000]
    colors = ['tab:red', 'tab:orange', 'tab:blue', 'tab:green']
    labels = ['20 Sterne', '100 Sterne', '1000 Sterne', '10.000 Sterne']

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    r_vals_plot = np.logspace(-2, 1, 100)
 #   rho_true = einasto_density(r_vals_plot, 1e7, 0.75, 0.15)   #Cusp I
    rho_true = gnfw_density(r_vals_plot, rho_0=rho_0_glob , r_s=r_s_glob , gamma=gamma_glob)
    v_lim = v_esc(15, rho_0_glob, r_s_glob, gamma_glob) / np.sqrt(2)
    logger.info(f"Maximalgeschwindigkeit {v_lim} km/s")

    for ax, sample_size, color, label in zip(axes, sample_sizes, colors, labels):
        r_vals, profiles = fit_mock_sample(sample_size, v = v_lim)
        if np.all(np.isnan(profiles)):
            ax.set_title(f"{label}\n(kein gültiges Profil)")
            continue
        #comprehensive_bias_analysis_and_plots(sample_size)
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
    
    fig.suptitle(f"Figure 1: DM-Dichteprofil-Rekonstruktion je Samplegröße gamma={gamma_glob:.1f}, r_s={r_s_glob:.1f}", fontsize=14)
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
    def close_logger_handlers():
        logger = logging.getLogger()
        handlers = logger.handlers[:]
        for handler in handlers:
            handler.close()
            logger.removeHandler(handler)
    close_logger_handlers()

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()                   # nötig, falls EXE gebaut wird
    main()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
# =============================================================================
# VOLLSTÄNDIGE BIAS-ANALYSE UND KORREKTUR-PLOTS
# Analysiert ALLE Größen: Parameter, sigma_los, DM-Dichte + Bias-korrigierte Plots
# =============================================================================


def comprehensive_bias_analysis_and_plots(sample_size):
    # Lade Daten für diese Sample-Size
    try:
        df = pd.read_csv(CSV_FILE)
        subset = df[(df['sample_size'] == sample_size) & df['mean_factor'].notna()]
    except Exception as e:
        logger.info(f"Fehler beim Laden: {e}")
        return None
    
    # Wahre Parameter
    TRUE_RHO0 = rho_0_glob
    TRUE_RS = r_s_glob 
    TRUE_GAMMA = gamma_glob
    r_pl = r_p_glob

    
    # =========================
    # 1. PARAMETER BIAS-ANALYSE
    # =========================
    
    param_results = {}
    param_data = [
        ('rho0_fit', TRUE_RHO0, 'ρ₀', 'M☉/kpc³'),
        ('rs_fit', TRUE_RS, 'r_s', 'kpc'),
        ('gamma_fit', TRUE_GAMMA, 'γ', '')
    ]
    
    for param_col, true_val, label, unit in param_data:
        if param_col not in subset.columns:
            continue
            
        fitted_vals = subset[param_col].values
        
        
        if len(fitted_vals) < 3:
            continue
        
        # Statistiken
        fitted_mean = np.mean(fitted_vals)
        fitted_std = np.std(fitted_vals)
        abs_bias = fitted_mean - true_val
        rel_bias = (fitted_mean - true_val) / true_val
        
        # Lineare Beziehung: fitted = a * true + b
        linear_slope = fitted_mean / true_val  # Da true_val konstant
        linear_intercept = fitted_mean - linear_slope * true_val
        
        # Signifikanz
        t_stat, p_val = stats.ttest_1samp(fitted_vals, true_val)
        
        # Korrektur-Faktoren
        mult_correction = true_val / fitted_mean
        add_correction = true_val - fitted_mean
        
        logger.info(f"  {label} ({unit}):")
        logger.info(f"    Wahr: {true_val:.3e}, Fit: {fitted_mean:.3e} ± {fitted_std:.3e}")
        logger.info(f"    Linearer Fehler: {label}_fit = {linear_slope:.4f} × {label}_true + {linear_intercept:.3e}")
        logger.info(f"    Absoluter Bias: {abs_bias:+.3e}")
        logger.info(f"    Relativer Bias: {rel_bias*100:+.2f}%")
        logger.info(f"    Signifikanz: t={t_stat:.3f}, p={p_val:.6f}")
        logger.info(f"    Korrektur: {label}_corrected = {mult_correction:.4f} × {label}_fit + {add_correction:.3e}")
        
        param_results[param_col] = {
            'true_val': true_val,
            'fitted_mean': fitted_mean,
            'fitted_std': fitted_std,
            'linear_slope': linear_slope,
            'linear_intercept': linear_intercept,
            'mult_correction': mult_correction,
            'add_correction': add_correction,
            'rel_bias': rel_bias
        }
    
    # =========================
    # 2. SIGMA_LOS BIAS-ANALYSE
    # =========================
    
    r_grid = np.logspace(-2, 0.5, 50)
    
    # CSV-Daten laden
    df = pd.read_csv(CSV_FILE)
    subset = df[(df['sample_size'] == sample_size) & 
                df['rho0_fit'].notna() & 
                df['rs_fit'].notna() & 
                df['gamma_fit'].notna()]
    
    if len(subset) == 0:
        logger.info("Keine erfolgreichen Fits gefunden.")
        return None
    
    # Wahre Parameter
    rho0_true = rho_0_glob
    rs_true = r_s_glob
    gamma_true = gamma_glob
    
    # Wahres Sigma-Profil
    sigma_true = sigma_los_vectorized(r_grid, rho0_true, rs_true, gamma_true, r_pl)
    
    # Arrays für alle Fit-Profile sammeln
    all_sigma_true = []
    all_sigma_fit = []
    
    for idx, row in subset.iterrows():
        rho0_fit = row['rho0_fit']
        rs_fit = row['rs_fit'] 
        gamma_fit = row['gamma_fit']
        
        sigma_fit = sigma_los_vectorized(r_grid, rho0_fit, rs_fit, gamma_fit, r_pl)
        
        # Für jeden Radius-Punkt sammeln
        all_sigma_true.extend(sigma_true)
        all_sigma_fit.extend(sigma_fit)
    
    # Lineare Regression: sigma_fit = a * sigma_true + b
    all_sigma_true = np.array(all_sigma_true)
    all_sigma_fit = np.array(all_sigma_fit)
    
    # Methode 1: scipy.stats.linregress (einfachste)
    slope, intercept, r_value, p_value, std_err = stats.linregress(all_sigma_true, all_sigma_fit)
    
    # Methode 2: numpy.polyfit (Alternative)
    # coeffs = np.polyfit(all_sigma_true, all_sigma_fit, 1)
    # slope, intercept = coeffs
    
    # Statistiken
    r_squared = r_value**2
    
    logger.info(f"Lineare Bias-Korrektur für Sample-Size {sample_size}:")
    logger.info(f"sigma_fit = {slope:.4f} * sigma_true + {intercept:.3e}")
    logger.info(f"R² = {r_squared:.4f}, p-Wert = {p_value:.2e}")
    logger.info(f"Standardfehler der Steigung = {std_err:.4f}")
    
    # Bias-korrigierte Version: sigma_corrected = (sigma_fit - b) / a
    def apply_bias_correction(sigma_fit_values):
        return (sigma_fit_values - intercept) / slope
    
    bias_results={
        'slope': slope,
        'intercept': intercept, 
        'r_squared': r_squared,
        'p_value': p_value,
        'std_err': std_err,
        'correction_function': apply_bias_correction}

    os.makedirs("bias_analysis", exist_ok=True)

    r_grid = np.logspace(-2, 0.5, 50)
    
    all_sigma_true = []
    all_sigma_fit = []
    
    for idx, row in subset.iterrows():
        sigma_fit = sigma_los_vectorized(r_grid, row['rho0_fit'], row['rs_fit'], row['gamma_fit'], r_pl)
        all_sigma_true.extend(sigma_true)
        all_sigma_fit.extend(sigma_fit)
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot mit Regression
    ax1.scatter(all_sigma_true, all_sigma_fit, alpha=0.6, s=1)
    
    # Regressionslinie
    x_line = np.linspace(min(all_sigma_true), max(all_sigma_true), 100)
    y_line = bias_results['slope'] * x_line + bias_results['intercept']
    ax1.plot(x_line, y_line, 'r-', linewidth=2, 
             label=f'Fit: y = {bias_results["slope"]:.3f}x + {bias_results["intercept"]:.2e}')
    
    # Ideale 1:1 Linie
    ax1.plot(x_line, x_line, 'k--', alpha=0.7, label='Ideal (1:1)')
    
    ax1.set_xlabel('σ_true [km/s]')
    ax1.set_ylabel('σ_fit [km/s]') 
    ax1.set_title(f'Linear Bias Analysis (N={len(subset)})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuen-Plot
    residuals = np.array(all_sigma_fit) - (bias_results['slope'] * np.array(all_sigma_true) + bias_results['intercept'])
    ax2.scatter(all_sigma_true, residuals, alpha=0.6, s=1)
    ax2.axhline(0, color='red', linestyle='--')
    ax2.set_xlabel('σ_true [km/s]')
    ax2.set_ylabel('Residuals [km/s]')
    ax2.set_title('Residuals')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join("bias_analysis", f"linear_bias_analysis_{sample_size}.png"), dpi=150)
    plt.close()
    
    # =========================
    # 3. DM-DICHTE BIAS-ANALYSE
    # =========================
    
    logger.info(" DM-DICHTE BIAS-ANALYSE:")
    logger.info("-" * 25)
    
    # Berechne DM-Dichte-Profile für repräsentativen Radius-Bereich
    r_test = np.logspace(-2, 1, 20)  # 0.01 bis 10 kpc
    
    # Wahre DM-Dichte
    rho_true = gnfw_density_vectorized(r_test, TRUE_RHO0, TRUE_RS, TRUE_GAMMA)
    
    # Mittlere gefittete Parameter für DM-Dichte
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        rho0_fit_mean = param_results['rho0_fit']['fitted_mean']
        rs_fit_mean = param_results['rs_fit']['fitted_mean']  
        gamma_fit_mean = param_results['gamma_fit']['fitted_mean']
        
        # Gefittete DM-Dichte
        rho_fit_profile = gnfw_density_vectorized(r_test, rho0_fit_mean, rs_fit_mean, gamma_fit_mean)
        
        # Bias-korrigierte DM-Dichte
        rho0_corrected = rho0_fit_mean * param_results['rho0_fit']['mult_correction']
        rs_corrected = rs_fit_mean * param_results['rs_fit']['mult_correction']  
        gamma_corrected = gamma_fit_mean * param_results['gamma_fit']['mult_correction']
        
        rho_corrected_profile = gnfw_density_vectorized(r_test, rho0_corrected, rs_corrected, gamma_corrected)
        
        # DM-Dichte Bias-Statistiken
        rho_rel_diff = (rho_fit_profile - rho_true) / rho_true
        rho_mean_bias = np.mean(rho_rel_diff) * 100
        rho_std_bias = np.std(rho_rel_diff) * 100
        
        logger.info(f"  Mittlerer relativer Bias: {rho_mean_bias:+.2f}% ± {rho_std_bias:.2f}%")
        logger.info(f"  Bias-Range: {np.min(rho_rel_diff)*100:+.1f}% bis {np.max(rho_rel_diff)*100:+.1f}%")
        
        density_results = {
            'r_test': r_test,
            'rho_true': rho_true,
            'rho_fit': rho_fit_profile,
            'rho_corrected': rho_corrected_profile,
            'mean_bias_percent': rho_mean_bias
        }
    else:
        logger.info("  Nicht genügend Parameter-Daten für DM-Dichte-Analyse")
        density_results = None
    
    # =========================
    # 4. ERSTELLE KORREKTUR-PLOTS
    # =========================
    
    r_grid = np.logspace(-2, 0.5, 50)
    r_density = np.logspace(-2, 1, 20)
    
    # Wahre Profile
    
    logger.info(f"Erstelle {len(subset)} individuelle Fit-Plots...")
    
    for idx, row in subset.iterrows():
        # Fit-Profile
        sigma_fit = sigma_los_vectorized(r_grid, row['rho0_fit'], row['rs_fit'], row['gamma_fit'], r_pl)
        rho_fit = gnfw_density_vectorized(r_density, row['rho0_fit'], row['rs_fit'], row['gamma_fit'])
        
        # Linear bias-korrigierte Profile
        sigma_corrected = bias_results['correction_function'](sigma_fit)
        # Für Dichte: analoge Korrektur (falls gewünscht, separate Analyse nötig)
        
        # Plot erstellen
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Sigma_los
        ax1.loglog(r_grid, sigma_true, 'k-', linewidth=2, label='True')
        ax1.loglog(r_grid, sigma_fit, 'r--', linewidth=2, label='Fit')
        ax1.loglog(r_grid, sigma_corrected, 'g-', linewidth=2, label='Linear Bias-korrigiert')
        ax1.set_xlabel('Radius [kpc]')
        ax1.set_ylabel('σ_los [km/s]')
        ax1.set_title(f'σ_los - Realization {int(row["realization"])}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # DM-Dichte
        ax2.loglog(r_density, rho_true, 'k-', linewidth=2, label='True')
        ax2.loglog(r_density, rho_fit, 'r--', linewidth=2, label='Fit')
        ax2.set_xlabel('Radius [kpc]')
        ax2.set_ylabel('ρ [M☉/kpc³]')
        ax2.set_title(f'DM-Dichte - Realization {int(row["realization"])}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = f"profile_fit_{sample_size}_{int(row['realization']):03d}.png"
        plt.savefig(os.path.join("bias_analysis", filename), dpi=150, bbox_inches='tight')
        plt.close()
        
    logger.info("Plots gespeichert in: bias_analysis")
    
    return {
        'sample_size': sample_size,
        'n_fits': len(subset),
        'parameters': param_results,
        'sigma': bias_results,
        'density': density_results
    }

def gnfw_density_vectorized(r, rho_0, r_s, gamma):
    """
    Berechnet gNFW Dichte-Profil (vektorisiert)
    """
    x = r / r_s
    return rho_0 / (x**gamma * (1 + x)**(3 - gamma))


def create_bias_correction_plots(sample_size, param_results, sigma_results, density_results, r_pl):
    
    fig = plt.figure(figsize=(20, 15))
    
    # =========================
    # Plot 1: Parameter Bias (2x2 Grid oben links)
    # =========================
    
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # Parameter Bias Balkendiagramm
    ax1 = fig.add_subplot(gs[0, 0])
    
    param_names = []
    rel_biases = []
    colors = ['red', 'green', 'blue']
    
    for i, (param_col, data) in enumerate(param_results.items()):
        param_name = param_col.replace('_fit', '')
        param_names.append(param_name)
        rel_biases.append(data['rel_bias'] * 100)
    
    bars = ax1.bar(param_names, rel_biases, color=colors[:len(param_names)], alpha=0.7)
    ax1.axhline(0, color='black', linestyle='--', alpha=0.7)
    ax1.set_ylabel('Relativer Bias [%]')
    ax1.set_title(f'Parameter Bias (N={sample_size})')
    ax1.grid(True, alpha=0.3)
    
    # Werte auf Balken anzeigen
    for bar, bias in zip(bars, rel_biases):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + np.sign(height)*0.5,
                f'{bias:+.1f}%', ha='center', va='bottom' if height > 0 else 'top')
    
    # =========================
    # Plot 2: Sigma_los Profile
    # =========================
    
    ax2 = fig.add_subplot(gs[0, 1:3])
    
    # Erstelle Radius-Grid für Sigma-Profile
    r_sigma = np.logspace(-2, 0.5, 50)  # 0.01 bis ~3 kpc
    
    # Wahre Parameter für Sigma-Berechnung
    TRUE_RHO0 = rho_0_glob
    TRUE_RS = r_s_glob
    TRUE_GAMMA = gamma_glob
    
    # Berechne Sigma-Profile
    sigma_true = sigma_los_vectorized(r_sigma, TRUE_RHO0, TRUE_RS, TRUE_GAMMA, r_pl)
    
    # Gefittete Parameter (Mittelwerte)
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        rho0_fit = param_results['rho0_fit']['fitted_mean']
        rs_fit = param_results['rs_fit']['fitted_mean']
        gamma_fit = param_results['gamma_fit']['fitted_mean']
        
        sigma_fit = sigma_los_vectorized(r_sigma, rho0_fit, rs_fit, gamma_fit, r_pl)
        
        # Bias-korrigierte Parameter
        rho0_corrected = rho0_fit * param_results['rho0_fit']['mult_correction']
        rs_corrected = rs_fit * param_results['rs_fit']['mult_correction']
        gamma_corrected = gamma_fit * param_results['gamma_fit']['mult_correction']
        
        sigma_param_corrected = sigma_los_vectorized(r_sigma, rho0_corrected, rs_corrected, gamma_corrected, r_pl)
        
        # Sigma-direkt-korrigiert
        sigma_direct_corrected = sigma_fit * sigma_results['mult_correction'] + sigma_results['add_correction']
        
        # Plots
        ax2.loglog(r_sigma, sigma_true, 'k-', linewidth=3, label='True Profile', alpha=0.8)
        ax2.loglog(r_sigma, sigma_fit, 'r--', linewidth=2, label=f'Fit Profile (Bias: {sigma_results["mult_bias_percent"]:+.1f}%)')
        ax2.loglog(r_sigma, sigma_param_corrected, 'g:', linewidth=2, label='Parameter-corrected')
        ax2.loglog(r_sigma, sigma_direct_corrected, 'b:', linewidth=2, label='σ-direct-corrected')
        
    else:
        # Nur wahres Profil falls Parameter fehlen
        ax2.loglog(r_sigma, sigma_true, 'k-', linewidth=3, label='True Profile')
        ax2.text(0.5, 0.5, 'Parameter fehlen\\nfür Fit-Profile', 
                transform=ax2.transAxes, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    ax2.set_xlabel('Projected Radius r [kpc]')
    ax2.set_ylabel('σ_los [km/s]')
    ax2.set_title(f'σ_los Profile Comparison (N={sample_size})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # =========================
    # Plot 3: DM-Dichte Profile
    # =========================
    
    ax3 = fig.add_subplot(gs[0, 3])
    
    if density_results is not None:
        r_test = density_results['r_test']
        rho_true = density_results['rho_true']
        rho_fit = density_results['rho_fit'] 
        rho_corrected = density_results['rho_corrected']
        
        ax3.loglog(r_test, rho_true, 'k-', linewidth=3, label='True Density', alpha=0.8)
        ax3.loglog(r_test, rho_fit, 'r--', linewidth=2, 
                  label=f'Fit Density (Bias: {density_results["mean_bias_percent"]:+.1f}%)')
        ax3.loglog(r_test, rho_corrected, 'g:', linewidth=2, label='Bias-corrected')
        
        ax3.set_xlabel('Radius r [kpc]')
        ax3.set_ylabel('ρ(r) [M☉/kpc³]')
        ax3.set_title('DM Density Profile')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'DM-Dichte\\nAnalyse nicht\\nmöglich', 
                transform=ax3.transAxes, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        ax3.set_title('DM Density (N/A)')
    
    # =========================
    # Plot 4: Bias-Trends (untere Reihe)
    # =========================
    
    # Sigma Bias vs Radius
    ax4 = fig.add_subplot(gs[1, :2])
    
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        factor_ratio = sigma_fit / sigma_true
        diff_ratio = sigma_fit - sigma_true
        
        ax4.semilogx(r_sigma, factor_ratio, 'o-', markersize=3, alpha=0.7, label='σ_fit / σ_true')
        ax4.axhline(1.0, color='black', linestyle='--', alpha=0.7, label='Perfect (1.0)')
        ax4.axhline(sigma_results['factor_mean'], color='red', linestyle=':', 
                   label=f'Mean: {sigma_results["factor_mean"]:.3f}')
        
        ax4_twin = ax4.twinx()
        ax4_twin.semilogx(r_sigma, diff_ratio, 's-', markersize=3, alpha=0.7, color='orange', label='σ_fit - σ_true')
        ax4_twin.axhline(0.0, color='gray', linestyle='--', alpha=0.7)
        ax4_twin.axhline(sigma_results['diff_mean'], color='orange', linestyle=':', 
                        label=f'Mean: {sigma_results["diff_mean"]:.2f}')
        
        ax4.set_xlabel('Radius r [kpc]')
        ax4.set_ylabel('Multiplicative Bias', color='blue')
        ax4_twin.set_ylabel('Additive Bias [km/s]', color='orange')
        ax4.set_title('Sigma Bias vs Radius')
        ax4.legend(loc='upper left')
        ax4_twin.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)
    
    # DM-Dichte Bias vs Radius  
    ax5 = fig.add_subplot(gs[1, 2:])
    
    if density_results is not None:
        rho_rel_diff = (rho_fit - rho_true) / rho_true * 100
        
        ax5.semilogx(r_test, rho_rel_diff, 'o-', markersize=4, color='purple', alpha=0.7)
        ax5.axhline(0, color='black', linestyle='--', alpha=0.7)
        ax5.axhline(density_results['mean_bias_percent'], color='red', linestyle=':', 
                   label=f'Mean: {density_results["mean_bias_percent"]:+.1f}%')
        
        ax5.set_xlabel('Radius r [kpc]')
        ax5.set_ylabel('Density Relative Bias [%]')
        ax5.set_title('DM Density Bias vs Radius')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # =========================
    # Plot 5: Korrektur-Zusammenfassung (Textbox)
    # =========================
    
    ax6 = fig.add_subplot(gs[2, :])
    ax6.axis('off')
    
    # Erstelle Zusammenfassungstext
    correction_text = f"""BIAS-KORREKTUR-ZUSAMMENFASSUNG für N = {sample_size}

 PARAMETER-KORREKTUREN:"""
    
    for param_col, data in param_results.items():
        param_name = param_col.replace('_fit', '')
        correction_text += f"\\n   {param_name}_c = {data['mult_correction']:.4f} × {param_name}_fit"
        if abs(data['add_correction']) > 1e-10:
            correction_text += f" + {data['add_correction']:.3e}"
    
    correction_text += f"""

 SIGMA_LOS-KORREKTUREN:
   σ_cor = {sigma_results['mult_correction']:.4f} × σ_fit + {sigma_results['add_correction']:.3f}
   Multiplikativer Bias: {sigma_results['mult_bias_percent']:+.2f}%

"""
    
    ax6.text(0.05, 0.95, correction_text, transform=ax6.transAxes, 
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    # Speichere Plot
    plt.suptitle(f'Comprehensive Bias Analysis and Correction - Sample Size N = {sample_size}', 
                fontsize=16, y=0.98)
    
    filename = f'bias_analysis_N{sample_size}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f" Plot gespeichert: {filename}")

# =========================
# HAUPT-ANALYSE-FUNKTION
# =========================

def run_comprehensive_bias_analysis(sample_sizes_to_analyze=None):
    """
    Führt vollständige Bias-Analyse für gewünschte Sample-Sizes durch
    """
    
    if sample_sizes_to_analyze is None:
        # Automatisch alle verfügbaren Sample-Sizes aus CSV
        try:
            df = pd.read_csv(CSV_FILE)
            sample_sizes_to_analyze = sorted(df['sample_size'].unique())
            logger.info(f"Analysiere alle verfügbaren Sample-Sizes: {sample_sizes_to_analyze}")
        except:
            logger.info(" CSV-Datei nicht gefunden! Verwende Default-Sizes.")
            sample_sizes_to_analyze = [20, 100, 1000, 10000]
    
    logger.info("\\n STARTE VOLLSTÄNDIGE BIAS-ANALYSE")
    logger.info("=" * 50)
    
    all_results = []
    
    for sample_size in sample_sizes_to_analyze:
        results = comprehensive_bias_analysis_and_plots(sample_size)
        if results:
            all_results.append(results)
    
    logger.info("\\n VOLLSTÄNDIGE BIAS-ANALYSE ABGESCHLOSSEN")
    logger.info("=" * 50)
    logger.info("Generierte Dateien:")
    for size in sample_sizes_to_analyze:
        logger.info(f"  - bias_analysis_N{size}.png")
    
    return all_results 
    
    
    
    
    
    
    