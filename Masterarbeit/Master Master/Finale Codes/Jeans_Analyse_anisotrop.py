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
r_s_glob=1.0
r_p_glob=r_s_glob
rho_0_glob=6.4e7
beta_glob=0.0

#(Parameter mit konstanter Anisotropie):
glob_bounds = [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)]
# [rho_0, r_s, gamma, beta]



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
'll_true', 'll_fit', 'rho0_fit', 'rs_fit', 'gamma_fit', 'beta_fit','log10_J_point'
]
# Falls Datei noch nicht existiert, erstelle sie mit Header
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()


r_fine = np.logspace(-4, 0, 2048)    
r_coarse = np.logspace(0, 2, 2048)   
R_GRID = np.concatenate([r_fine, r_coarse[1:]])   
GAMMA_GRID = np.linspace(-1, 3, 2048)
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
    log_rho0, log_rs, gamma, beta = p_log
    return (10**log_rho0, 10**log_rs, gamma, beta)

def get_log_bounds(bounds):
    (rho0_min, rho0_max), (rs_min, rs_max), (gamma_min, gamma_max), (beta_min, beta_max) = bounds
    return [(np.log10(rho0_min), np.log10(rho0_max)),
            (np.log10(rs_min), np.log10(rs_max)),
            (gamma_min, gamma_max),
            (beta_min, beta_max)]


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
def eff_plummer_density(r, rpl, q):
    rrl2 = (r / rpl)**2
    A = 1.0 + rrl2
    B = rrl2 * (1.0/q**2 - 1.0)
    C = 1.0 + rrl2 / q**2   # = A + B
    return (3.0*A + 2.0*B) / (4.0 * np.pi * rpl**3 * A**2 * C**1.5)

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
        numerator = (2*x**2 + 4*x + 2) * np.log(x + 1) - 3*x**2 - 2*x
        denominator = 2 * x**3 * (x**2 + 2*x + 1)
        pre = 12 * np.pi * G * rho_0 * r_s**3 / (3 - gamma)
        return pre * (x**(3 - gamma)) * numerator / denominator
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
def sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl, beta, q=1, a = 32):
    sigmas = np.empty(r_proj.shape)
    for i in prange(r_proj.size):
        sigmas[i] = sigma_los_scalar_fast(r_proj[i], rho_0, r_s, gamma, r_pl, beta, q, a)
    return sigmas

@njit(fastmath=True)
def sigma_los_scalar_fast(r, rho_0, r_s, gamma, r_pl, beta_param, q=1, a=32):
    
    epsilon = min(1e-3, 0.1*r)
    R_max = 25 * r_pl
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
          
        r_arr = np.linspace(r_i + 1e-5, R_max, N_points)
        #r_arr = np.logspace(np.log10(r_i + epsilon), np.log10(R_max),N_points)
        M_arr = mass_gnfw_vectorized(r_arr, rho_0, r_s, gamma)
        if q==1:
            nu_arr = plummer_density(r_arr, r_pl)
        else:
            nu_arr = eff_plummer_density(r_arr, r_pl, q)
        g_rarr = r_arr**(2*beta_param)
        
        integrand = nu_arr * M_arr * g_rarr / r_arr**2
        integral = np.trapezoid(integrand, r_arr)
        g_ri = r_i**(2*beta_param)
        integrals[i] = integral / (g_ri + 1e-12)
    
    nusigma_r2 = integrals
    delta_valid = delta[valid]
    # Anisotropie-Gewicht: [1 - β(r) R²/r²]
    beta_weights = 1.0 - beta_param * r**2 / r3d_valid**2
    # Sicherstellen, dass Gewichte positiv sind
    beta_weights = np.maximum(beta_weights, 0.0)
    
    # Integration: ∫ ν σ_r² [1 - β R²/r²] r/√(r²-R²) dr
    integrand_los = nusigma_r2 * beta_weights * r3d_valid / np.sqrt(delta_valid)
    num = np.trapezoid(integrand_los, r3d_valid)
    denom = q * plummer_surface_density(r, r_pl)
    
    return np.sqrt(2.0 * num / denom)

_sigma_los_cache = {}
def sigma_los_model_cached(r_proj, rho_0, r_s, gamma, r_pl, beta, q=1, a = 32):
    key = (tuple(r_proj), rho_0, r_s, gamma, r_pl, beta, q)
    if key in _sigma_los_cache:
        return _sigma_los_cache[key]

    result = sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl, beta, q, a)
    _sigma_los_cache[key] = result
    return result

# =====================
# Single Likelihood
# =====================
@njit(fastmath=True, parallel=True)
def logL_weighted_numba(v_los, sigmas, delta_v, weights):
    """
    Identisch zu logL_single_star_numba mit use_weight=False,
    aber mit externem Metallizitäts-Gewicht pro Stern.
    """
    ll = 0.0
    for i in prange(len(v_los)):
        s2dv2 = sigmas[i]**2 + delta_v[i]**2
        ll_star = -0.5 * (np.log(2.0 * np.pi * s2dv2) + v_los[i]**2 / s2dv2)
        ll += weights[i] * ll_star
    return ll

@njit(fastmath=True, parallel=True)
def logL_single_star_numba(r_proj, v_los, r_pl, sigmas, delta_v=None, use_weight=False, weight_scale=3):
    ll = 0.0
    for i in prange(r_proj.size):
        s2 = sigmas[i]**2
        dv2 = delta_v[i]**2
        s2dv2 = s2 + dv2
        v2   = v_los[i] **2
        ll_star = -0.5 * (np.log(2 * np.pi * s2dv2) + v2 / s2dv2)
        if use_weight:
            weight = np.exp(-0.5 * (r_proj[i] / r_pl*weight_scale)**2)
        else:
            weight = 1.0
        ll += weight * ll_star
    return ll

def fit_dark_matter(r_proj, v_los, r_pl, bounds, r_min, r_max, delta_v=None, q=1, max_runtime=300, maxiter=50, popsize=15, seed=35, a=32):
    # Transformiere bounds in log10-space
    log_bounds = get_log_bounds(bounds)    
    start_time = time.time()
    if delta_v is None:
        n_stars = len(r_proj)
        delta_v = np.full(n_stars, 2.0)
    elif np.isscalar(delta_v):
        n_stars = len(r_proj)
        delta_v = np.full(n_stars, delta_v)


    def negL_log(pars_log):
        try:
            rho_0, r_s, gamma, beta = to_physical_space(pars_log)
            
            if not (np.isfinite(rho_0) and np.isfinite(r_s) and np.isfinite(gamma)):
                return 1e10
            if rho_0 <= 0 or r_s <= 0:
                return 1e10
                
            sigmas = sigma_los_model_cached(r_proj, rho_0, r_s, gamma, r_pl, beta, q, a)
            
            if not np.all(np.isfinite(sigmas)):
                return 1e10
                
            ll = logL_single_star_numba(r_proj, v_los, r_pl, sigmas, delta_v)
            if not np.isfinite(ll):
                return 1e10
        
            
            return -ll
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


def fit_dark_matter_binned_fast(r_proj, v_los, r_pl, bounds, maxruntime=300, maxiter=30, popsize=5, seed=35, a=32):
    n_sample = len(r_proj)
    if n_sample <= 1000:
        n_bins_core = max(int(np.sqrt(n_sample)), 8)
        n_bins_outer = 10
        r_boundary = 1.0
    else:
        n_bins_core = 25
        n_bins_outer = 12
        r_boundary = 1.0
        
    bins_core = np.linspace(r_proj.min() * 0.9, r_boundary, n_bins_core)
    bins_outer = np.logspace(np.log10(r_boundary), np.log10(r_proj.max() * 1.1), n_bins_outer)
    bins = np.unique(np.concatenate([bins_core, bins_outer]))
    
    r_centers = 0.5 * (bins[:-1] + bins[1:])
    dr = np.gradient(r_centers)
    
    area_cache = 2.0 * np.pi * r_centers * dr
    nu_cache = plummer_density(r_centers, r_pl)
    
    logger.info(f"Binned: {len(r_centers)} Bins erstellt")
    
    sigma_obs, _, _ = binned_statistic(r_proj, v_los, statistic='std', bins=bins)
    counts, _, _ = binned_statistic(r_proj, v_los, statistic='count', bins=bins)
    sigma_err = sigma_obs / np.sqrt(np.maximum(counts, 2))
    
    valid = (counts > 1) & np.isfinite(sigma_obs) & np.isfinite(sigma_err)
    r_valid = r_centers[valid]
    sigma_o = sigma_obs[valid]
    err_o = sigma_err[valid]
    counts_valid = counts[valid].astype(np.int64)
    
    n_valid = np.sum(valid)
    logger.info(f"Binned: {n_valid} gültige Bins, {np.sum(counts_valid)} Sterne")
    if n_valid < 5:
        logger.error("Zu wenige gültige Bins!")
        return None
    
    log_bounds = get_log_bounds(bounds)
    def neglogL_plog(pars_log):
        try:
            rho_0, r_s, gamma, beta = to_physical_space(pars_log)
            params = np.array([rho_0, r_s, gamma, beta])
            ll = logL_binned_fast(params, r_centers, r_pl, area_cache, nu_cache, valid, r_valid, sigma_o, err_o, counts_valid, a=a)
            return ll
        except Exception:
            return 1e10
    
    start_time = time.time()
    def callback_fn(xk, convergence):
        elapsed = time.time() - start_time
        if elapsed > maxruntime:
            logger.info(f"Abbruch nach {elapsed:.1f}s")
            return True
        return False
    
    res = differential_evolution(neglogL_plog, log_bounds, maxiter=maxiter, popsize=popsize, seed=seed, callback=callback_fn, tol=0.1)
    res_local = minimize(neglogL_plog, res.x, bounds=log_bounds, method='L-BFGS-B',
                        options={'maxiter': 20000, 'ftol': 1e-4, 'gtol': 1e-4, 'maxfun': 100000})
    if res_local.fun < res.fun:
        logger.info(f"Polishing: {(res.fun - res_local.fun)/res.fun*100:.2f}% Verbesserung")
        return res_local
    return res

@njit(fastmath=True, parallel=True)
def logL_binned_fast(params, r_centers, r_pl, area_cache, nu_cache, valid, r_valid, sigma_o, err_o, counts_valid,  q=1, a=32):
    rho_0, r_s, gamma, beta = params
    
    if not np.isfinite(rho_0) or not np.isfinite(r_s):
        return 1e10
    if rho_0 <= 0 or r_s <= 0:
        return 1e10
    
    sigmas = sigma_los_model_cached(r_valid, rho_0, r_s, gamma, r_pl, beta, q, a)
    
    if not np.all(np.isfinite(sigmas)):
        return 1e10
    
    errostable = np.maximum(err_o, 1e-5)
    gauss_ll = gaussian_logL_numba(sigma_o, sigmas, errostable)
    
    area = area_cache[valid]
    nu = nu_cache[valid]
    n_total = np.sum(counts_valid)
    norm_factor = np.sum(area_cache * nu_cache)
    
    lam = np.clip((area * nu / norm_factor) * n_total, 1e-10, None)
    poisson_ll = np.sum(counts_valid * np.log(lam) - lam - gammaln(counts_valid + 1))
    
    total_ll = gauss_ll + poisson_ll
    
    if not np.isfinite(total_ll):
        return 1e10
    
    return -total_ll


# =====================
# Heatmap
# =====================
def build_sigma_interpolator(r_proj, r_pl, gamma_fixed, beta, bounds, grid_resolution=15):
    """Erzeugt und gibt einen RegularGridInterpolator zurück."""
    rho0_min, rho0_max = bounds[0]
    rs_min,   rs_max   = bounds[1]
    rho0_grid = np.logspace(np.log10(rho0_min), np.log10(rho0_max), grid_resolution)
    rs_grid   = np.logspace(np.log10(rs_min),   np.log10(rs_max),   grid_resolution)
    sigma_grid = np.empty((len(rho0_grid), len(rs_grid), len(r_proj)))
    for i, rho0 in enumerate(rho0_grid):
        for j, rs in enumerate(rs_grid):
            sigma_grid[i, j] = sigma_los_model_cached(r_proj, rho0, rs, gamma_fixed, r_pl, beta, q=1)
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

def compute_heatmap(rho0_vals, rs_vals, r_proj, v_los, r_pl, gamma_fixed, beta,
                    filename, n_processes, grid_resolution, chunk_size=256):
    
    start = time.perf_counter()
    bounds = [(10**rho0_vals[0], 10**rho0_vals[-1]),
              (10**rs_vals[0], 10**rs_vals[-1])]

    interpolator = build_sigma_interpolator(
        r_proj, r_pl, gamma_fixed, beta, bounds, grid_resolution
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




def compute_heatmap_adaptive(rho0_vals, rs_vals, r_proj, v_los, r_pl, gamma_fixed, beta,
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
        coarse_rho0, coarse_rs, r_proj_cut, v_los_cut, r_pl, gamma_fixed, beta, None, n_processes=2, grid_resolution=coarse_resolution)
    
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
    
    fine_heatmap = compute_heatmap(fine_rho0, fine_rs, r_proj_cut, v_los_cut, r_pl, gamma_fixed, beta, filename, n_processes=4, grid_resolution=fine_resolution) 
    return fine_heatmap



# =============================================================================
# J-FAKTOR BERECHNUNG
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
            J_profile[i] = 0.0
            
        if s_max > 0.01:
            s_points = np.linspace(-s_max, s_max, N_s)
            integrand = np.empty(N_s)
            for j in range(N_s):
                integrand[j] = j_factor_los_integrand(s_points[j], R, rho_0, r_s, gamma)
            J_profile[i] = np.trapezoid(integrand, s_points)
        else:
            J_profile[i] = 0.0
    
    return J_profile

def compute_j_factor_angular(r_3d_max, rho_0, r_s, gamma, alpha_max, distance_kpc, 
                           N_R=100, N_s=500, integration_method='adaptive'):

    # Konvertiere Winkel zu projiziertem Radius
    alpha_rad = np.radians(alpha_max)
    R_max_angle = distance_kpc * np.tan(alpha_rad)
    R_effective = min(r_3d_max, R_max_angle)

    if integration_method == 'adaptive':
        # Adaptive Integration mit scipy
        def integrand_1d(R):
            J_R = compute_j_factor_profile(np.array([R]), rho_0, r_s, gamma, r_3d_max=r_3d_max, N_s=N_s)[0]
            return R * J_R

    # Integration nur über R, phi analytisch als 2π
        R_pts = np.linspace(0.001, R_effective, N_R)
        y_pts = np.array([integrand_1d(R) for R in R_pts])
        J_integrated_R = np.trapezoid(y_pts, R_pts)
        J_integrated = (2 * np.pi / distance_kpc**2) * J_integrated_R

    else:
        # Fixed Grid Integration
        R_points = np.linspace(0.001, R_effective, N_R)
        J_profile = compute_j_factor_profile(R_points, rho_0, r_s, gamma,r_3d_max=r_3d_max, N_s=N_s)

        # Integration über Ringe: ∫₀^R_max J(R') * R' dR' * 2π
        integrand_R = J_profile * R_points
        J_integrated = (2 * np.pi / distance_kpc**2) * np.trapezoid(integrand_R, R_points)
        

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

def calculate_sigma_los_radial(rproj, vlos, vlos_err=None, nbins=20, r_min=None, r_max=None):
    
    if np.isscalar(vlos_err):
        vlos_err_array = np.full_like(vlos, float(vlos_err))  # [2.0, 2.0, 2.0, ...]
    else:
        vlos_err_array = np.asarray(vlos_err)
    
    # Bin-Grenzen definieren
    if r_min is None:
        r_min = np.min(rproj) * 0.9
    if r_max is None:
        r_max = np.max(rproj) * 1.1
    
    # Logarithmische Bins
    bins = np.logspace(np.log10(r_min), np.log10(r_max), nbins + 1)
    r_centers = 0.5 * (bins[:-1] + bins[1:])
    sigma_obs, _, _ = binned_statistic(rproj, vlos, statistic='std', bins=bins)
    count, _, _ = binned_statistic(rproj, vlos, statistic='count', bins=bins)
    sigma_los_err = sigma_obs / np.sqrt(np.maximum(2 * (count - 1), 1))
    vlos_err_sq, _, _ = binned_statistic(rproj, vlos_err_array**2, statistic='mean', bins=bins)
    sigma_intr_sq = np.maximum(sigma_obs**2 - vlos_err_sq, 0)
    sigma_intr = np.sqrt(sigma_intr_sq)
    
    return r_centers, sigma_obs, sigma_intr, sigma_los_err, count




# =====================
# Mock-Erzeugung & Fit
# =====================

def fit_mock_sample(sample_size, v, num_samples=10, r_pl=r_p_glob):
    
    gamma_fixed = gamma_glob  # oder 0.0 für Core-Profile
    beta_fixed = beta_glob
    
    parameter = dict(
        rho0=rho_0_glob,   # [M⊙/kpc^3]
        rs=r_s_glob ,       # [kpc]
        gamma=gamma_glob ,    # inner slope
        rstar=r_p_glob ,    # [kpc]
        rlim=10*r_p_glob ,     # [kpc]
        vlim=40, #v,   # [km/s]
        beta=beta_glob      # anisotropy
    ) #Cusp/Core gamma=1/0 ; I/II r_s=1/0.2
    
    model = Plummer.Model(**parameter)

    profiles = []
    r_vals = np.logspace(-3, 1, 512)
    main_seed = 42
    rng = np.random.RandomState(main_seed)
    
    for i in range(num_samples):
        logger.info(f"→ Sample {i+1}/{num_samples} für N={sample_size}")
        start_sample = time.perf_counter()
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
        
        sigmas_true = sigma_los_vectorized(r_proj, rho0_true, rs_true, gamma_true, r_pl_true, beta_glob, q=1)
        n_stars = len(r_proj)
        delta_v = np.full(n_stars, 2.0)
        ll_true = logL_single_star_numba(r_proj, v_los, r_pl, sigmas_true, delta_v)
#------------------------   

        use_single_star = (sample_size <= 100000)
        bounds = glob_bounds
        random_seed = rng.randint(0, 2**31)

        if use_single_star:
            logger.info(" Verwende Single-Star-Fit")
            start = time.perf_counter()
            if sample_size < 1000:
                res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=20 , popsize=15, seed=random_seed, a=32)
            elif sample_size < 5000:
                res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=15, popsize=5, seed=random_seed, a=32)
            else:
                res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=6, popsize=4, seed=random_seed, a=32)
            end = time.perf_counter()
            logger.info(f"Optimierung dauerte {end - start:.4f} Sekunden")
        
        else:
            logger.info("Verwende Binned Likelihood")
            start = time.perf_counter()
            res = fit_dark_matter_binned_fast(r_proj, v_los, r_pl, bounds, maxruntime=300, maxiter=15, popsize=5, seed=random_seed, a=32)
            end = time.perf_counter()
            logger.info(f"Binned-Fit dauerte {end-start:.2f}s")
        
#-------------------- Heatmap
        rho0_vals = np.linspace(np.log10(bounds[0][0]), np.log10(bounds[0][1]), 50)
        rs_vals = np.linspace(np.log10(bounds[1][0]), np.log10(bounds[1][1]), 50)
        if i==0 and sample_size <= 500:
            heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
            compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed, beta_fixed, heatmap_file, n_processes=4, grid_resolution=40)
            #compute_heatmap_adaptive(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, coarse_resolution=10, fine_resolution=20, n_processes=4)

        if i==0 and sample_size > 500:
            heatmap_file = f"heatmaps/heatmap_N{sample_size}_i{i}.png"
            compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed, beta_fixed, heatmap_file, n_processes=2, grid_resolution=20)
            #compute_heatmap_adaptive(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, coarse_resolution=10, fine_resolution=20, n_processes=4)
#--------------------

        if res.success and np.all(np.isfinite(res.x)):
            
            rho_fit = gnfw_density(r_vals, *to_physical_space(res.x)[:3])
            profiles.append(rho_fit)
            # Fit-Werte
            rho0_fit = to_physical_space(res.x)[0]
            rs_fit = to_physical_space(res.x)[1]
            gamma_fit = to_physical_space(res.x)[2]
            beta_fit = to_physical_space(res.x)[3]
            # Modell-Dispersion mit Fit-Parametern
            sigmas_fit_vec = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl, beta_fit, q=1)
            n_stars = len(r_proj)
            delta_v = np.full(n_stars, 2.0)
            ll_fit = logL_single_star_numba(r_proj, v_los, r_pl, sigmas_fit_vec, delta_v)
            # Berechne mittleren Korrektur-Faktor
            diff_sigma = sigmas_fit_vec - sigmas_true
            mean_diff = np.mean(diff_sigma)
            std_diff = np.std(diff_sigma)
            factor_ratio = sigmas_fit_vec / sigmas_true
            
            #sigma_los plotting
            if i<=10:
                nbins = max(int(np.sqrt(len(r_proj))/2), 5)  # Auto Bin-Anzahl
                r_obs, sigma_obs, sigma_intr, sigma_err, count = calculate_sigma_los_radial(r_proj, v_los, vlos_err=2.0, nbins=nbins)
                r_smooth = np.logspace(np.log10(r_pl*0.01), np.log10(r_pl*15), 200)
                sigma_fit_smooth = sigma_los_vectorized(r_smooth, rho0_fit, rs_fit, gamma_fit, r_pl, beta_fit, q=1, a=32)
                sigma_true_smooth = sigma_los_vectorized(r_smooth, rho0_true, rs_true, gamma_true, r_pl, beta_fixed, q=1, a=32)
    
                fig, ax = plt.subplots(figsize=(10, 7))
                ax.plot(r_smooth, sigma_true_smooth, 'b--', linewidth=2.5, label=f'True: ρ₀={rho0_true:.2e}, r_s={rs_true:.2f}, γ={gamma_true:.2f}', alpha=0.6)
    
                ax.plot(r_smooth, sigma_fit_smooth, 'r-', linewidth=2.5, label=f'Fit: ρ₀={rho0_fit:.2e}, r_s={rs_fit:.2f}, γ={gamma_fit:.2f}')
    
                ax.errorbar(r_obs, sigma_obs, yerr=sigma_err, fmt='o', color='darkblue', markersize=7, capsize=5, capthick=2, label='Beobachtet (roh)', alpha=0.8, elinewidth=2)
    
                if np.any(np.abs(sigma_obs - sigma_intr) > 0.01):  # nur wenn unterschiedlich
                    ax.errorbar(r_obs, sigma_intr, yerr=sigma_err, fmt='s', color='darkgreen', markersize=6, capsize=4, capthick=1.5, label='Intrinsic (Messfehler korr.)', alpha=0.6, elinewidth=1.5)


                ax.scatter(r_proj, np.abs(v_los), alpha=0.2, s=15, color='gray', label='Einzelne Sterne')
                ax.set_xlabel('Projected Radius $r$ [kpc]', fontsize=13)
                ax.set_ylabel('Line-of-sight dispersion $\\sigma_{los}$ [km/s]', fontsize=13)
                ax.set_xscale('log')
                ax.set_yscale('linear')
                ax.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
                ax.legend(fontsize=10, loc='best')
                
                title_str = f'Velocity Dispersion Profile (N={len(r_proj)} Sterne, {nbins} Bins)\n'
                title_str += f'Sample-Größe: {sample_size} | Realisierung: {i+1}'
                ax.set_title(title_str, fontsize=12)
    
                plt.tight_layout()
                plt.savefig(f'heatmaps/SigmalosVergleich_{sample_size}_{i:02d}.png', dpi=150, bbox_inches='tight')
                logger.info(f'Sigma_los Vergleich Plot gespeichert (i={i})')
                plt.close()
            
            
            
            # Log-Likelihood für Fit-Parameter
            logger.info(f"Likelihood True Params: {ll_true:.2f}")
            logger.info(f"Likelihood Fit Params: {ll_fit:.2f}")
            logger.info(f" Fit {i+1}: rho_0={rho0_fit:.2e}, r_s={rs_fit:.2f}, gamma={gamma_fit:.2f}, beta={beta_fit:.2f}")
            
# --------------------- Standard J-Faktor
            j_result = compute_j_factor_angular(
                r_3d_max=25 * r_pl,  
                rho_0=rho0_fit,
                r_s=rs_fit, 
                gamma=gamma_fit,
                alpha_max=0.5,  # degrees, Standardwert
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
                    'beta_fit': beta_fit,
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
        
        end_sample = time.perf_counter()
        logger.info(f"Sampling dauerte {end_sample - start_sample:.4f} Sekunden")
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
    rho_true = gnfw_density(r_vals_plot, rho_0=rho_0_glob , r_s=r_s_glob, gamma=gamma_glob)
    v_lim = v_esc(15, rho_0_glob, r_s_glob, gamma_glob) / np.sqrt(2)
    logger.info(f"Maximalgeschwindigkeit {v_lim} km/s")

    for ax, sample_size, color, label in zip(axes, sample_sizes, colors, labels):
        r_vals, profiles = fit_mock_sample(sample_size, v = v_lim)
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
    
    fig.suptitle(f"DM-Dichteprofil-Rekonstruktion je Samplegröße γ={gamma_glob:.1f}, $r_s$={r_s_glob:.1f}", fontsize=14)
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
    
    
