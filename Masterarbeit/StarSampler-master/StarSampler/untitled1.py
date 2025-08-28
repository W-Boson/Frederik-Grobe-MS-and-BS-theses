# -*- coding: utf-8 -*-
"""
Created on Wed Aug 27 14:12:24 2025

@author: micro
"""

# Optimierte Heatmap-Implementierung für deinen Code
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from multiprocessing import Pool
import os
import time

# =====================
# Optimierte Heatmap mit Interpolation
# =====================


def compute_heatmap_replacement(rho0_vals, rs_vals, r_proj, v_los, r_pl, gamma_fixed,
                               r_min, r_max, filename, n_grid=200, n_processes=4):
    """
    Ersatz-Funktion für die originale compute_heatmap mit mehreren Optimierungsoptionen.
    """
    n_points = len(rho0_vals) * len(rs_vals)
    
    if n_points > 1000:
        # Für große Grids: Adaptive Methode
        print(f"Großes Grid ({n_points} Punkte) - verwende adaptive Methode")
        return compute_heatmap_adaptive(rho0_vals, rs_vals, r_proj, v_los, r_pl, 
                                       gamma_fixed, r_min, r_max, filename)
    elif n_points > 400:
        # Für mittlere Grids: Interpolation
        print(f"Mittleres Grid ({n_points} Punkte) - verwende Interpolation")
        return compute_heatmap_optimized(rho0_vals, rs_vals, r_proj, v_los, r_pl,
                                        gamma_fixed, r_min, r_max, filename,
                                        use_interpolation=True)
    else:
        # Für kleine Grids: Originale Methode mit Optimierungen
        print(f"Kleines Grid ({n_points} Punkte) - verwende optimierte Original-Methode")
        return compute_heatmap_optimized(rho0_vals, rs_vals, r_proj, v_los, r_pl,
                                        gamma_fixed, r_min, r_max, filename,
                                        use_interpolation=False)
    
    
# =====================
# Weitere Optimierungen für sigma_los_scalar
# =====================

@njit
def sigma_los_scalar_optimized(r, rho_0, r_s, gamma, r_pl):
    """
    Optimierte Version von sigma_los_scalar mit reduzierten Integrationspunkten
    und vorallokierten Arrays.
    """
    epsilon = 1e-3
    
    # Reduzierte Anzahl von Punkten für schnellere Berechnung
    r3d = np.linspace(r + epsilon, 10.0, 60)  # Statt 80
    delta = r3d**2 - r**2
    valid = delta > 0
    r3d_valid = r3d[valid]
    
    n_valid = r3d_valid.size
    result = np.empty(n_valid)  # Vorallokiert statt Liste
    
    for i in range(n_valid):
        r_i = r3d_valid[i]
        r_arr = np.linspace(r_i + 1e-3, 10.0, 80)  # Statt 100
        
        # Vorallokierte Arrays
        M_arr = np.empty_like(r_arr)
        plummer_arr = np.empty_like(r_arr)
        
        # Berechnung in einer Schleife für bessere Cache-Performance
        for j in range(r_arr.size):
            M_arr[j] = mass_enclosed_trapz(r_arr[j], rho_0, r_s, gamma)
            plummer_arr[j] = plummer_density(r_arr[j], r_pl)
        
        integrand = plummer_arr * M_arr / (r_arr**2)
        result[i] = np.trapz(integrand, r_arr)
    
    # Rest der Berechnung
    nu_arr = plummer_density(r3d_valid, r_pl)
    sqrt_delta = np.sqrt(delta[valid])
    
    numerator = np.trapz(result * r3d_valid / sqrt_delta, r3d_valid)
    denominator = np.trapz(nu_arr * r3d_valid / sqrt_delta, r3d_valid)
    
    return np.sqrt(numerator / denominator)




# =====================
# Integration in deinen Code
# =====================

# Ersetze in deinem fit_mock_sample die Zeile:
# compute_heatmap(rho0_vals, rs_vals,r_proj, v_los,r_pl, gamma_fixed,r_proj.min(), r_proj.max(), heatmap_file, n_grid=200, n_processes=4)
# 
# Mit:
# compute_heatmap_replacement(rho0_vals, rs_vals, r_proj, v_los, r_pl, gamma_fixed, r_proj.min(), r_proj.max(), heatmap_file, n_grid=200, n_processes=4)

# Optional: Ersetze auch sigma_los_vectorized mit der optimierten Version:
# sigma_los_vectorized = sigma_los_vectorized_optimized