# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 13:33:41 2025

@author: micro

Post-Processing für StarSampler Output

Fügt hinzu:
- Elliptizität & Positionswinkel
- Metallizitäten (mit Multipop + Gradient)
- Binary Effekte
- Kontaminanten
- Beobachtungsfehler
"""

import numpy as np
import pandas as pd

def apply_ellipticity(x, y, z, ellipticity, PA_deg, inclination_deg):
    """
    Wende Elliptizität und Orientierung an
    
    Parameters:
    -----------
    x, y, z : arrays [kpc]
        Kartesische Koordinaten
    ellipticity : float
        ε = 1 - b/a
    PA_deg : float
        Position Angle [deg]
    inclination_deg : float
        Inklination [deg] (90 = edge-on)
    
    Returns:
    --------
    x_proj, y_proj, z_proj : arrays [kpc]
        Transformierte Koordinaten
    """
    PA = np.radians(PA_deg)
    inc = np.radians(inclination_deg)
    q = 1 - ellipticity
    
    # Rotation um z-Achse (Position Angle)
    x_rot = x * np.cos(PA) - y * np.sin(PA)
    y_rot = x * np.sin(PA) + y * np.cos(PA)
    
    # Elliptizität (Stauchung entlang y)
    y_ellip = y_rot * q
    
    # Inklination (Rotation um x)
    y_proj = y_ellip * np.cos(inc) - z * np.sin(inc)
    z_proj = y_ellip * np.sin(inc) + z * np.cos(inc)
    
    return x_rot, y_proj, z_proj

def assign_metallicities(r_3d, has_multipop, 
                        frac_metal_rich, 
                        feh_mean_rich, feh_mean_poor, 
                        feh_sigma, feh_gradient):
    """
    Weise [Fe/H] Werte zu
    
    Parameters:
    -----------
    r_3d : array [kpc]
        3D Radien
    has_multipop : bool
        Multiple Populationen?
    frac_metal_rich : float
        Fraction metal-rich
    feh_mean_rich, feh_mean_poor : float
        Mean [Fe/H] für rich/poor
    feh_sigma : float
        Dispersion [dex]
    feh_gradient : float
        d[Fe/H]/dr [dex/kpc]
    
    Returns:
    --------
    feh : array [dex]
        Metallizitäten
    population : array
        Population ID (0=poor, 1=rich)
    """
    N_stars = len(r_3d)
    feh = np.zeros(N_stars)
    population = np.zeros(N_stars, dtype=int)
    
    if has_multipop:
        # Sortiere nach Radius
        N_rich = int(frac_metal_rich * N_stars)
        indices_sorted = np.argsort(r_3d)
        
        # Metal-rich: kleinere Radien
        rich_indices = indices_sorted[:N_rich]
        poor_indices = indices_sorted[N_rich:]
        
        feh[rich_indices] = np.random.normal(feh_mean_rich, feh_sigma, N_rich)
        feh[poor_indices] = np.random.normal(feh_mean_poor, feh_sigma, N_stars - N_rich)
        
        population[rich_indices] = 1
        population[poor_indices] = 0
    else:
        # Einfach mit Gradient
        feh = (feh_mean_poor + feh_gradient * r_3d + 
              np.random.normal(0, feh_sigma, N_stars))
    
    return feh, population

def add_binary_motion(vx, vy, vz, f_binary, v_binary_rms):
    """
    Addiere Binary-Geschwindigkeiten
    
    Parameters:
    -----------
    vx, vy, vz : arrays [km/s]
        Geschwindigkeiten
    f_binary : float
        Binary fraction
    v_binary_rms : float
        RMS binary velocity [km/s]
    
    Returns:
    --------
    vx_new, vy_new, vz_new : arrays [km/s]
    is_binary : array (bool)
    """
    N_stars = len(vx)
    N_binary = int(f_binary * N_stars)
    is_binary = np.zeros(N_stars, dtype=bool)
    
    if N_binary == 0:
        return vx, vy, vz, is_binary
    
    # Wähle Binary-Sterne
    binary_indices = np.random.choice(N_stars, N_binary, replace=False)
    is_binary[binary_indices] = True
    
    # Addiere Binary-Geschwindigkeit
    v_binary = np.random.normal(0, v_binary_rms, (N_binary, 3))
    
    vx_new = vx.copy()
    vy_new = vy.copy()
    vz_new = vz.copy()
    
    vx_new[binary_indices] += v_binary[:, 0]
    vy_new[binary_indices] += v_binary[:, 1]
    vz_new[binary_indices] += v_binary[:, 2]
    
    return vx_new, vy_new, vz_new, is_binary

def add_contaminants(x, y, z, vx, vy, vz, feh, 
                    f_contaminant, rlim, vlim):
    """
    Füge Kontaminanten hinzu (MW Hintergrund)
    
    Parameters:
    -----------
    x, y, z : arrays [kpc]
    vx, vy, vz : arrays [km/s]
    feh : array [dex]
    f_contaminant : float
        Contaminant fraction
    rlim, vlim : float
        Sampling limits
    
    Returns:
    --------
    x_all, y_all, z_all, vx_all, vy_all, vz_all, feh_all
    is_member : array (bool)
    """
    N_stars = len(x)
    N_cont = int(f_contaminant * N_stars)
    is_member = np.ones(N_stars + N_cont, dtype=bool)
    
    if N_cont == 0:
        return x, y, z, vx, vy, vz, feh, is_member
    
    # Generiere Kontaminanten
    r_cont = np.random.uniform(0, rlim, N_cont)
    theta_cont = np.arccos(np.random.uniform(-1, 1, N_cont))
    phi_cont = np.random.uniform(0, 2*np.pi, N_cont)
    
    x_cont = r_cont * np.sin(theta_cont) * np.cos(phi_cont)
    y_cont = r_cont * np.sin(theta_cont) * np.sin(phi_cont)
    z_cont = r_cont * np.cos(theta_cont)
    
    # Geschwindigkeit: Höhere Dispersion
    sigma_cont = vlim * 0.5
    vx_cont = np.random.normal(0, sigma_cont, N_cont)
    vy_cont = np.random.normal(0, sigma_cont, N_cont)
    vz_cont = np.random.normal(0, sigma_cont, N_cont)
    
    # Metallizität: MW-ähnlich
    feh_cont = np.random.normal(-0.8, 0.3, N_cont)
    
    # Kombiniere
    x_all = np.concatenate([x, x_cont])
    y_all = np.concatenate([y, y_cont])
    z_all = np.concatenate([z, z_cont])
    vx_all = np.concatenate([vx, vx_cont])
    vy_all = np.concatenate([vy, vy_cont])
    vz_all = np.concatenate([vz, vz_cont])
    feh_all = np.concatenate([feh, feh_cont])
    
    is_member[:N_stars] = True
    is_member[N_stars:] = False
    
    return x_all, y_all, z_all, vx_all, vy_all, vz_all, feh_all, is_member

def add_observational_errors(vz, feh, 
                             v_los_err_mean=2.5, 
                             feh_err_mean=0.15):
    """
    Addiere realistische Beobachtungsfehler
    
    Parameters:
    -----------
    vz : array [km/s]
        Line-of-sight Geschwindigkeiten
    feh : array [dex]
        Metallizitäten
    v_los_err_mean, feh_err_mean : float
        Typische Messfehler
    
    Returns:
    --------
    v_los_obs, feh_obs, dv_los, dfeh
    """
    N_stars = len(vz)
    
    # Fehler (Gauss-verteilt)
    dv_los = np.random.normal(0, v_los_err_mean, N_stars)
    dfeh = np.random.normal(0, feh_err_mean, N_stars)
    
    v_los_obs = vz + dv_los
    feh_obs = feh + dfeh
    
    return v_los_obs, feh_obs, dv_los, dfeh