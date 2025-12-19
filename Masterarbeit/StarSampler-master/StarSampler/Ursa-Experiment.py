# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 14:12:36 2025

@author: micro
"""

import numpy as np
from create_complete_mock_catalog import create_complete_mock_catalog
from simple_stellar_plot import plot_stellar_positions_2d

# ===== GALAXIE-PARAMETER (aus Beobachtungen) =====
umi_params = {
    # Tier 1: Strukturell
    'd_kpc': 76,
    'R_h_kpc': 0.32,
    'ellipticity_e': 0.34,
    'PA_deg': 45.0,           # Position Angle
    'inclination_deg': 75.0,  # Leicht gekippt
    
    # Tier 1: Kinematisch
    'v_sys_kms': -244.6,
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
    
    # Sampling
    'rlim': 10.0*0.32,
    'vlim': 40.0
}

# ===== DM-PARAMETER (aus Jeans-Fit oder Literatur) =====
dm_params_umi = {
    'rho_0': 9.98e8,  # M_sun/kpc^3
    'r_s': 0.445,      # kpc
    'gamma': 1.02,    # NFW
    'beta': -0.299     # Isotrop
}

# ===== ERSTELLE MOCK-KATALOG =====
mock_umi = create_complete_mock_catalog(
    umi_params,
    dm_params_umi,
    N_stars_target=9000,  # Gleiche Anzahl wie echte Daten
    seed=42
)

# ===== SPEICHERE =====
mock_umi.to_csv('mock_ursa_minor_complete.csv', index=False)

# ===== STATISTIKEN =====
print("\n" + "="*60)
print("MOCK-KATALOG STATISTIKEN")
print("="*60)

print(f"\nStars: {len(mock_umi)} total")
print(f"Binaries: {np.sum(mock_umi['is_binary'])} ({np.sum(mock_umi['is_binary'])/len(mock_umi)*100:.1f}%)")


print(f"\nKinematik (mock_umi):")
print(f"  <v_los> = {mock_umi['v_los_obs_kms'].mean():.2f} km/s")
print(f"  σ_los = {mock_umi['v_los_obs_kms'].std():.2f} km/s")

print(f"\nMetallizität (mock_umi):")
print(f"  <[Fe/H]> = {mock_umi['feh_obs'].mean():.2f} dex")
print(f"  σ[Fe/H] = {mock_umi['feh_obs'].std():.2f} dex")

metal_rich = mock_umi[mock_umi['population'] == 1]
metal_poor = mock_umi[mock_umi['population'] == 0]
print(f"\nPopulationen:")
print(f"  Metal-rich: {len(metal_rich)} (<[Fe/H]> = {metal_rich['feh_obs'].mean():.2f})")
print(f"  Metal-poor: {len(metal_poor)} (<[Fe/H]> = {metal_poor['feh_obs'].mean():.2f})")

print("="*60)



x = mock_umi['x_kpc'].to_numpy()
y = mock_umi['y_kpc'].to_numpy()
z = mock_umi['z_kpc'].to_numpy()

positions = np.vstack([x, y, z])

# Plummer-Radius (oder Halblichtradius) setzen
r_pl_mock = umi_params['R_h_kpc']

# Plot aufrufen
plot_stellar_positions_2d(positions, sample_size=len(mock_umi),r_pl=r_pl_mock,
    save_path='mock_umi_positions_2d.png'  # oder None für nur Anzeige
)
