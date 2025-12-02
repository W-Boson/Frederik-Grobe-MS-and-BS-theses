# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 13:35:33 2025

@author: micro

Beispiel: Mock-Daten für Ursa Minor mit ALLEN Parametern
"""

import numpy as np
from create_complete_mock_catalog import create_complete_mock_catalog

# ===== GALAXIE-PARAMETER (aus Beobachtungen) =====
umi_params = {
    # Tier 1: Strukturell
    'd_kpc': 76,
    'R_h_kpc': 0.32,
    'ellipticity_e': 0.34,
    'PA_deg': 45.0,           # Position Angle
    'inclination_deg': 75.0,  # Leicht gekippt
    
    # Tier 1: Kinematisch
    'v_sys_kms': -223.5,
    'sigma_los_kms': 9.5,
    
    # Tier 2: Chemie
    'has_multipop': True,
    'frac_metal_rich': 0.4,
    'feh_mean': -2.09,
    'feh_mean_rich': -1.5,
    'feh_mean_poor': -2.3,
    'feh_sigma': 0.35,
    'scale_rich': 0.5,
    'feh_gradient': -0.05,  # Leichter Gradient
    
    # Tier 3: Binaries & Kontaminanten
    'f_binary': 0.05,        # 5% Binaries
    'v_binary_rms': 3.0,
    'f_contaminant': 0.1,    # 10% Kontaminanten
    
    # Sampling
    'rlim': 10.0,
    'vlim': 30.0
}

# ===== DM-PARAMETER (aus Jeans-Fit oder Literatur) =====
dm_params_umi = {
    'rho_0': 6.4e7,  # M_sun/kpc^3
    'r_s': 0.7,      # kpc
    'gamma': 1.0,    # NFW
    'beta': 0.0      # Isotrop
}

# ===== ERSTELLE MOCK-KATALOG =====
mock_umi = create_complete_mock_catalog(
    umi_params,
    dm_params_umi,
    N_stars_target=892,  # Gleiche Anzahl wie echte Daten
    seed=42
)

# ===== SPEICHERE =====
mock_umi.to_csv('mock_ursa_minor_complete.csv', index=False)

# ===== STATISTIKEN =====
print("\n" + "="*60)
print("MOCK-KATALOG STATISTIKEN")
print("="*60)

members = mock_umi[mock_umi['is_member']]
print(f"\nMitglieder: {len(members)} / {len(mock_umi)} total")
print(f"Binaries: {np.sum(members['is_binary'])} ({np.sum(members['is_binary'])/len(members)*100:.1f}%)")
print(f"Kontaminanten: {np.sum(~mock_umi['is_member'])} ({np.sum(~mock_umi['is_member'])/len(mock_umi)*100:.1f}%)")

print(f"\nKinematik (Members):")
print(f"  <v_los> = {members['v_los_obs_kms'].mean():.2f} km/s")
print(f"  σ_los = {members['v_los_obs_kms'].std():.2f} km/s")

print(f"\nMetallizität (Members):")
print(f"  <[Fe/H]> = {members['feh_obs'].mean():.2f} dex")
print(f"  σ[Fe/H] = {members['feh_obs'].std():.2f} dex")

metal_rich = members[members['population'] == 1]
metal_poor = members[members['population'] == 0]
print(f"\nPopulationen:")
print(f"  Metal-rich: {len(metal_rich)} (<[Fe/H]> = {metal_rich['feh_obs'].mean():.2f})")
print(f"  Metal-poor: {len(metal_poor)} (<[Fe/H]> = {metal_poor['feh_obs'].mean():.2f})")

print("="*60)