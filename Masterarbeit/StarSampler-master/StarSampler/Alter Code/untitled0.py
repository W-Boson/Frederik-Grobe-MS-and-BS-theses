# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 13:56:46 2025

@author: micro
"""

import logging
import sys
import numpy as np
from scipy.special import hyp2f1


#True-Werte
gamma_glob=1.0
r_s_glob=1.0
r_p_glob=r_s_glob
rho_0_glob=6.4e7
glob_bounds=[(1e5, 1e10), (0.1, 10.0), (-1, 2.9)]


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



r_fine = np.logspace(-3, 1, 3000)    # 0.001 ≤ r/rs ≤ 10 
r_coarse = np.logspace(1, 2.5, 3000)   # 10 ≤ r/rs ≤ 316
R_GRID = np.concatenate([r_fine, r_coarse[1:]])   
GAMMA_GRID = np.linspace(-1, 3, 1200)
HYP = np.zeros((len(R_GRID), len(GAMMA_GRID)))

for i, r_norm in enumerate(R_GRID):
    for j, gamma_val in enumerate(GAMMA_GRID):
        HYP[i, j] = hyp2f1(3 - gamma_val, 3 - gamma_val, 4 - gamma_val, -r_norm)
logger.info("✅ Hypergeometrie-Lookup-Tabelle fertig gebaut!")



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
    
def mass_gnfw_vectorized(r_array, rho_0, r_s, gamma):
    """Vektorisierte Version von mass_gnfw_analytic_scalar"""
    result = np.empty(len(r_array))
    for i in range(len(r_array)):
        result[i] = mass_gnfw_analytic_scalar(r_array[i], rho_0, r_s, gamma)
    return result  
    
def plummer_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

def plummer_surface_density(r, r_pl):
    """
    Equation 22
    """
    return 1 / (np.pi * r_pl**2) * (1 + (r / r_pl)**2)**(-2)
    
def sigma_los_scalar_fast(r, rho_0, r_s, gamma, r_pl, a = 1):
    epsilon = 1e-3
    R_max = 2000 * r_pl
    r3d = np.linspace(r + epsilon, R_max, 96)
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d_valid = r3d[valid]
    integrals = np.empty(len(r3d_valid)) 
    
    for i in range(len(r3d_valid)):
        r_i = r3d_valid[i]
        if r_i < 2 * r_s:
            N_points = 150*a
        if r_i < 10 * r_s:
            N_points = 128*a
        elif r_i < 50 * r_s:
            N_points = 64*a
        else:
            N_points = 32*a
        
        r_arr = np.linspace(r_i + 1e-5, R_max, N_points)
        M_arr = mass_gnfw_vectorized(r_arr, rho_0, r_s, gamma)
        integrand = plummer_density(r_arr, r_pl) * M_arr / (r_arr * r_arr)
        try:
            integrals[i] = np.trapezoid(integrand, r_arr)
        except:
            # Fallback auf feste 100-Punkte-Integration
            r_arr = np.linspace(r_i+1e-5, R_max, 128)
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

def sigma_los_vectorized(r_proj, rho_0, r_s, gamma, r_pl, a = 1):
    """Adaptive vectorized Version"""
    sigmas = np.empty(r_proj.shape)
    for i in range(r_proj.size):
        sigmas[i] = sigma_los_scalar_fast(r_proj[i], rho_0, r_s, gamma, r_pl, a)
    return sigmas





def main():
    answer = sigma_los_scalar_fast(1, 6.4e7,1,1,1, a = 1)
    logger.info(f"Sigma_los: {answer}")
    
    
    
    
    
    
def test_sigma_los_consistency(r_proj, rho0, rs, gamma, r_pl):
    """Vergleiche σ_los zwischen Plummer und Fit-Code"""
    
    # Aus Plummer-Model
    model = Plummer.Model(rho0=rho0, rs=rs, gamma=gamma, rstar=r_pl)
    sigma_plummer = np.array([np.sqrt(model.sigma2r_scalar(r)) for r in r_proj])
    
    # Aus Fit-Code
    sigma_fit = sigma_los_vectorized(r_proj, rho0, rs, gamma, r_pl)
    
    # Vergleich
    diff = sigma_fit - sigma_plummer
    rel_diff = diff / sigma_plummer * 100
    
    print(f"Mean relative difference: {np.mean(rel_diff):.3f}%")
    print(f"Std relative difference:  {np.std(rel_diff):.3f}%")
    print(f"Max absolute difference:  {np.max(np.abs(diff)):.3f} km/s")
    
    if np.abs(np.mean(rel_diff)) > 1.0:
        print("❌ SIGNIFIKANTER BIAS > 1% gefunden!")
    
    return np.mean(rel_diff), np.std(rel_diff)

# Test mit True-Parametern
bias_mean, bias_std = test_sigma_los_consistency(r_proj, 6.4e7, 1.0, 1.0, 1.0)
    
    
    
    
    
    
    
    
    