# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 13:34:41 2025

@author: micro

Kompletter Workflow: Rejection Sampling + Post-Processing
"""

import numpy as np
import pandas as pd
from EnhancedPlummer import EnhancedModel
import star_sampler
from mock_data_postprocessing import *

def create_complete_mock_catalog(galaxy_params, dm_params, 
                                 N_stars_target=500,
                                 seed=42):
    """
    Erstellt kompletten Mock-Katalog mit ALLEN Tier-Parametern
    
    Parameters:
    -----------
    galaxy_params : dict
        Alle Galaxie-Parameter (Tier 1-3)
    dm_params : dict
        DM-Parameter (rho_0, r_s, gamma, beta)
    N_stars_target : int
        Anzahl Sterne
    seed : int
        Random seed
    
    Returns:
    --------
    mock_catalog : pd.DataFrame
        Kompletter Mock-Katalog
    """
    np.random.seed(seed)
    
    # ===== SCHRITT 1: Erstelle Model =====
    model = EnhancedModel(
        # DM + Stellar
        rho0=dm_params['rho_0'],
        rs=dm_params['r_s'],
        gamma=dm_params['gamma'],
        rstar=galaxy_params['R_h_kpc'],
        beta=dm_params.get('beta', 0.0),
        
        # Tier 1
        ellipticity=galaxy_params.get('ellipticity_e', 0.0),
        PA=galaxy_params.get('PA_deg', 0.0),
        inclination=galaxy_params.get('inclination_deg', 90.0),
        distance_kpc=galaxy_params['d_kpc'],
        v_sys=galaxy_params['v_sys_kms'],
        
        # Tier 2
        has_multipop=galaxy_params.get('has_multipop', False),
        frac_metal_rich=galaxy_params.get('frac_metal_rich', 0.4),
        feh_mean_rich=galaxy_params.get('feh_mean_rich', -1.5),
        feh_mean_poor=galaxy_params.get('feh_mean', -2.3),
        feh_sigma=galaxy_params.get('feh_sigma', 0.3),
        scale_rich=galaxy_params.get('scale_rich', 0.5),
        feh_gradient=galaxy_params.get('feh_gradient', 0.0),
        
        # Tier 3
        f_binary=galaxy_params.get('f_binary', 0.0),
        v_binary_rms=galaxy_params.get('v_binary_rms', 3.0),
        f_contaminant=galaxy_params.get('f_contaminant', 0.0),
        
        # Limits
        rlim=galaxy_params.get('rlim', 10.0),
        vlim=galaxy_params.get('vlim', 30.0)
    )
    
    # ===== SCHRITT 2: Rejection Sampling =====
    print(f"Generating {N_stars_target} mock stars...")
    x, y, z, vx, vy, vz = star_sampler.rejection_sample(
        model, 
        samplesize=N_stars_target,
        r_vr_vt=True
    )
    
    # 3D Radius
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    
    # ===== SCHRITT 3: Post-Processing =====
    
    # 3a) Elliptizität
    if model.ellipticity > 0:
        x, y, z = apply_ellipticity(
            x, y, z, 
            model.ellipticity, 
            galaxy_params.get('PA_deg', 0.0),
            galaxy_params.get('inclination_deg', 90.0)
        )
    
    # 3b) Metallizitäten
    feh, population = assign_metallicities(
        r_3d, 
        model.has_multipop,
        model.frac_metal_rich,
        model.feh_mean_rich,
        model.feh_mean_poor,
        model.feh_sigma,
        model.feh_gradient
    )
    
    # 3c) Binaries
    vx, vy, vz, is_binary = add_binary_motion(
        vx, vy, vz, 
        model.f_binary, 
        model.v_binary_rms
    )
    
    # 3d) Kontaminanten
    x, y, z, vx, vy, vz, feh, is_member = add_contaminants(
        x, y, z, vx, vy, vz, feh,
        model.f_contaminant,
        model.Xlim[1],
        model.Vlim[1]
    )
    
    # Update r_3d, r_proj nach Kontaminanten
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    r_proj = np.sqrt(x**2 + y**2)
    
    # 3e) Systemic velocity
    vz += model.v_sys
    
    # 3f) Beobachtungsfehler
    v_los_obs, feh_obs, dv_los, dfeh = add_observational_errors(
        vz, feh,
        v_los_err_mean=2.5,
        feh_err_mean=0.15
    )
    
    # ===== SCHRITT 4: Erstelle DataFrame =====
    N_total = len(x)
    
    mock_catalog = pd.DataFrame({
        # IDs
        'ID': np.arange(N_total),
        
        # Positionen [kpc]
        'x_kpc': x,
        'y_kpc': y,
        'z_kpc': z,
        'r_3d_kpc': r_3d,
        'r_proj_kpc': r_proj,
        
        # Geschwindigkeiten [km/s] (WAHR)
        'vx_true_kms': vx,
        'vy_true_kms': vy,
        'vz_true_kms': vz,
        'v_los_true_kms': vz,
        
        # Geschwindigkeiten [km/s] (BEOBACHTET)
        'v_los_obs_kms': v_los_obs,
        'dv_los_kms': dv_los,
        
        # Metallizität [dex]
        'feh_true': feh,
        'feh_obs': feh_obs,
        'dfeh': dfeh,
        
        # Flags
        'is_member': is_member,
        'is_binary': np.concatenate([is_binary, np.zeros(N_total - len(is_binary), dtype=bool)]),
        'population': np.concatenate([population, np.full(N_total - len(population), -1)])
    })
    
    print(f"✓ Created {N_total} stars ({np.sum(is_member)} members, {N_total - np.sum(is_member)} contaminants)")
    
    return mock_catalog