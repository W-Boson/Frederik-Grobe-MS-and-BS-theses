# -*- coding: utf-8 -*-
"""
Generalized Jeans Analysis for dwarf Spheroidal Galaxies
WITH Metallicity Integration
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import core Jeans functions
from Jeans_Analyse_anisotrop import (
    fit_dark_matter, gnfw_density, to_physical_space,
    sigma_los_vectorized, logL_single_star_numba,
    compute_j_factor_angular, calculate_sigma_los_radial
)

# Import metallicity functions
from jeans_metallicity_part_2 import (
    classify_metallicity_population,
    weight_by_metallicity,
    split_by_metallicity_populations,
    plot_metallicity_diagnostics,
    plot_population_spatial_distribution,
    plot_population_kinematics,
    plot_weight_comparison,
    print_population_statistics,
    combine_population_results,
    print_combined_results_table,
    analyze_populations_with_combination,
    fit_dark_matter_weighted,
    fit_dark_matter_shared_halo
)

import os
DATA_DIR = os.path.join(os.path.dirname(__file__), "Galaxie-Daten")

output_dir = 'jeans_results'
os.makedirs(output_dir, exist_ok=True)


# ============================================================
# GALAXY CONFIGURATION DATABASE
# ============================================================

GALAXY_CONFIG = {
    'ursa_minor': {
        'name': 'Ursa Minor',
        'ra_center_deg': 227.24, #(15 + 9/60 + 7.7/3600) * 15  15h09m07.7s
        'dec_center_deg': 67.22, # 67 + 13/60 + 4/3600,        67°13′04″
        'distance_kpc': 76.0,
        'plummer_radius_kpc': 0.407,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,  # J-factor integration angle [deg]
        'q': 0.45
    },
    'ursa_minor_mock': {
        'name': 'Ursa Minor',
        'ra_center_deg': 227.24, #(15 + 9/60 + 7.7/3600) * 15  15h09m07.7s
        'dec_center_deg': 67.22, # 67 + 13/60 + 4/3600,        67°13′04″
        'distance_kpc': 76.0,
        'plummer_radius_kpc': 0.407,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,  # J-factor integration angle [deg]
        'q': 0.45
    },
    'ursa_minor_mock_2': {
        'name': 'Ursa Minor',
        'ra_center_deg': 227.24, #(15 + 9/60 + 7.7/3600) * 15  15h09m07.7s
        'dec_center_deg': 67.22, # 67 + 13/60 + 4/3600,        67°13′04″
        'distance_kpc': 76.0,
        'plummer_radius_kpc': 0.407,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,  # J-factor integration angle [deg]
        'q': 0.45
    },
    'carina': {
        'name': 'Carina',
        'ra_center_deg': 100.41,
        'dec_center_deg': -50.96,
        'distance_kpc': 106.0,
        'plummer_radius_kpc': 0.308,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.64,
        'feh_mean': -1.72,             
        'feh_uncertainty': 0.33,        
    },
    'carina_mock': {
        'name': 'Carina',
        'ra_center_deg': 100.41,
        'dec_center_deg': -50.96,
        'distance_kpc': 106.0,
        'plummer_radius_kpc': 0.308,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.64
    },
    'carina_mock_2': {
        'name': 'Carina',
        'ra_center_deg': 100.41,
        'dec_center_deg': -50.96,
        'distance_kpc': 106.0,
        'plummer_radius_kpc': 0.308,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.64
    },
    'fornax': {
        'name': 'Fornax',
        'ra_center_deg': 39.96,
        'dec_center_deg': -34.50,
        'distance_kpc': 147.0,
        'plummer_radius_kpc': 0.838,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.8,
        'q': 0.71,
        'feh_mean': -1.04,
        'feh_uncertainty': 0.33
    },
    'fornax_mock': {
        'name': 'Fornax',
        'ra_center_deg': 39.96,
        'dec_center_deg': -34.50,
        'distance_kpc': 147.0,
        'plummer_radius_kpc': 0.838,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.8,
        'q': 0.71
    },
    'fornax_mock_2': {
        'name': 'Fornax',
        'ra_center_deg': 39.96,
        'dec_center_deg': -34.50,
        'distance_kpc': 147.0,
        'plummer_radius_kpc': 0.838,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.8,
        'q': 0.71
    },
    'sculptor': {
        'name': 'Sculptor',
        'ra_center_deg': 15.02,
        'dec_center_deg': -33.72,
        'distance_kpc': 86.0,
        'plummer_radius_kpc': 0.280,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.67,
        'feh_mean': -1.68,
        'feh_uncertainty': 0.46
    },
    'sculptor_mock': {
        'name': 'Sculptor',
        'ra_center_deg': 15.02,
        'dec_center_deg': -33.72,
        'distance_kpc': 86.0,
        'plummer_radius_kpc': 0.280,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.67
    },
    'sculptor_mock_2': {
        'name': 'Sculptor',
        'ra_center_deg': 15.02,
        'dec_center_deg': -33.72,
        'distance_kpc': 86.0,
        'plummer_radius_kpc': 0.280,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.67
    },
    'sextans': {
        'name': 'Sextans',
        'ra_center_deg': 153.26,
        'dec_center_deg': -1.61,
        'distance_kpc': 86.0,
        'plummer_radius_kpc': 0.413,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.70,
        'feh_mean': -1.94,
        'feh_uncertainty': 0.47
    },
    'sextans_mock': {
        'name': 'Sextans',
        'ra_center_deg': 153.26,
        'dec_center_deg': -1.61,
        'distance_kpc': 86.0,
        'plummer_radius_kpc': 0.413,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.70
    },
    'draco': {
        'name': 'Draco',
        'ra_center_deg': 260.07,
        'dec_center_deg': 57.92,
        'distance_kpc': 76.0,
        'plummer_radius_kpc': 0.214,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.71
    },
    'draco_mock': {
        'name': 'Draco',
        'ra_center_deg': 260.07,
        'dec_center_deg': 57.92,
        'distance_kpc': 76.0,
        'plummer_radius_kpc': 0.214,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.71
    }
}



# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================
def clean_metallicity_values(col):
    """
    Clean metallicity column from various missing value placeholders.
    
    Handles: '  -  ', '-', 'nan', 'NaN', 'N/A', '', etc.
    """
    if isinstance(col, pd.Series):
        col_str = col.astype(str).str.strip()
    else:
        col_str = pd.Series(col).astype(str).str.strip()
    
    # Replace common missing value placeholders
    col_str = col_str.replace(['  -  ', ' - ', '-', 'nan', 'NaN', 'N/A', 'na', '', 'None'], np.nan)
    
    # Convert to numeric, coerce errors to NaN
    col_numeric = pd.to_numeric(col_str, errors='coerce')
    
    return col_numeric.to_numpy()


def load_keck_data(filename, galaxy_key):
    
    config = GALAXY_CONFIG[galaxy_key]
    
    # Read CSV
    df = pd.read_csv(filename)
    
    # Extract coordinates
    ra = df['ra'].astype(float).to_numpy()
    dec = df['dec'].astype(float).to_numpy()
    
    # Angular distance calculation
    ra0 = config['ra_center_deg']
    dec0 = config['dec_center_deg']
    delta_ra = (ra - ra0) * np.cos(np.radians(dec0))
    delta_dec = dec - dec0
    delta_deg = np.sqrt(delta_ra**2 + delta_dec**2)
    delta_arcmin = delta_deg * 60
    
    # Convert to projected kpc
    r_proj_all = delta_arcmin * (config['distance_kpc'] * np.tan(np.radians(1/60)))
    
    # Membership filter
    first_val = df['mem_dsph'].iloc[0]
    if isinstance(first_val, str):
        members = df['mem_dsph'].astype(str).str.strip() == "1.00"
    else:
        members = df['mem_dsph'] >= 0.99
    
    # Extract member data
    r_proj = r_proj_all[members]
    v_los = df.loc[members, 'vlos'].astype(float).to_numpy()
    dv_los = df.loc[members, 'vlos_error'].astype(float).to_numpy()
    v_mean = np.mean(v_los)
    v_los_centered = v_los - v_mean
    
    # Coordinates for plotting
    ra_members = ra[members]
    dec_members = dec[members]
    
    # Plummer radius
    #factor = (0.5**(-2/3) - 1)**(-0.5)
    #r_pl = factor * config['half_mass_radius_kpc']
    r_pl = config['plummer_radius_kpc']
    
    # Metallicity loading (if available)
    if 'feh_unique' in df.columns:
        feh_all = clean_metallicity_values(df['feh_unique'])
        
        if 'feh_error_unique' in df.columns:
            feh_err_all = clean_metallicity_values(df['feh_error_unique'])
        elif 'feh_error' in df.columns:
            feh_err_all = clean_metallicity_values(df['feh_error'])
        else:
            feh_err_all = np.full(len(df), np.nan)
    
    elif 'feh' in df.columns:
        feh_all = clean_metallicity_values(df['feh'])
        
        if 'feh_error' in df.columns:
            feh_err_all = clean_metallicity_values(df['feh_error'])
        else:
            feh_err_all = np.full(len(df), np.nan)
    
    else:
        feh_all = np.full(len(df), np.nan)
        feh_err_all = np.full(len(df), np.nan)
    
    # Extract for members only
    feh = feh_all[members]
    feh_err = feh_err_all[members]
    
    
    delta_ra = (ra - ra0) * np.cos(np.radians(dec0)) * 60  # arcmin
    delta_dec = (dec - dec0) * 60  # arcmin
    distance_kpc = config['distance_kpc']
    delta_ra_kpc = delta_ra * distance_kpc * np.tan(np.radians(1/60))
    delta_dec_kpc = delta_dec * distance_kpc * np.tan(np.radians(1/60))
    
    return {
        'r_proj': r_proj,
        'v_los': v_los,
        'v_mean': v_mean,
        'v_los_centered': v_los_centered,
        'dv_los': dv_los,
        'ra': ra_members,
        'dec': dec_members,
        'ra_center': ra0,
        'dec_center': dec0,
        'delta_ra_kpc': delta_ra_kpc,
        'delta_dec_kpc': delta_dec_kpc,
        'r_pl': r_pl,
        'n_stars': len(r_proj),
        'feh': feh,
        'feh_error': feh_err,
    }


def convert_sigfe_to_absolute_feh(sigfe_array, sigfe_err_array, galaxy_key):
    """
    Konvertiere MMFS ΣFe → absolute [Fe/H] Werte
    """
    
    config = GALAXY_CONFIG[galaxy_key]
    
    feh_anchor = config.get('feh_mean')
    feh_uncertainty = config.get('feh_uncertainty')
    
    # Wenn keine Ankerpunkte definiert: warnen und fallback
    if feh_anchor is None or feh_uncertainty is None:
        print(f"⚠️  WARNING: {config.get('name', galaxy_key)} hat keine "
              f"feh_mean/feh_uncertainty in Config!")
        print(f"   feh_mean = {feh_anchor}, feh_uncertainty = {feh_uncertainty}")
        print(f"   Fallback: Verwende SigFe direkt als [Fe/H]-Proxy")
        
        # Fallback: SigFe direkt als [Fe/H]-Proxy nutzen
        valid_mask = ~(np.isnan(sigfe_array) | np.isnan(sigfe_err_array))
        sigfe_valid = sigfe_array[valid_mask]
        
        return {
            'feh': sigfe_array.copy(),  # Direkter Rückgabe
            'feh_err': sigfe_err_array.copy(),
            'feh_anchor': None,
            'feh_uncertainty': None,
            'k_calibration': None,
            'sigfe_mean': np.mean(sigfe_valid) if len(sigfe_valid) > 0 else np.nan,
            'sigfe_std': np.std(sigfe_valid) if len(sigfe_valid) > 0 else np.nan,
            'sigfe_sem': np.nan,
            'n_stars_with_sigfe': len(sigfe_valid),
            'n_total_stars': len(sigfe_array),
            'method': 'Direct (kein Ankerpunkt verfügbar)',
        }
    
    valid_mask = ~(np.isnan(sigfe_array) | np.isnan(sigfe_err_array))
    sigfe_valid = sigfe_array[valid_mask]
    sigfe_err_valid = sigfe_err_array[valid_mask]
    
    if len(sigfe_valid) == 0:
        raise ValueError(f"Keine gültigen ΣFe Werte in {config.get('name', galaxy_key)}!")
    
    # ============================================================
    # STATISTICS: ΣFe Durchschnitt und Unsicherheit
    # ============================================================
    
    sigfe_mean = np.mean(sigfe_valid)
    sigfe_std = np.std(sigfe_valid)
    sigfe_sem = sigfe_std / np.sqrt(len(sigfe_valid))
    
    if sigfe_std > 0.001:  # Nur wenn messbare Streuung existiert
        k_calibration = feh_uncertainty / sigfe_std
        k_source = f"bestimmt aus σ_[Fe/H]={feh_uncertainty:.3f} / σ_ΣFe={sigfe_std:.4f}"
    else:
        # Fallback, wenn keine Streuung: verwende literatur default
        k_calibration = 5.5  # Walker et al. (2009) default
        k_source = f"default (keine ΣFe-Streuung gemessen)"
        print(f"⚠️  ΣFe hat keine messbare Streuung ({sigfe_std:.4f}), "
              f"verwende k={k_calibration} dex/Å")
    
    feh_absolute = feh_anchor + k_calibration * (sigfe_array - sigfe_mean)
    
    k_sigma_sigfe = k_calibration * sigfe_err_array
    feh_err_propagated = np.sqrt(k_sigma_sigfe**2 + feh_uncertainty**2)
    
    return {
        'feh': feh_absolute,
        'feh_err': feh_err_propagated,
        'feh_anchor': feh_anchor,
        'feh_uncertainty': feh_uncertainty,
        'k_calibration': k_calibration,
        'sigfe_mean': sigfe_mean,
        'sigfe_std': sigfe_std,
        'sigfe_sem': sigfe_sem,
        'n_stars_with_sigfe': len(sigfe_valid),
        'n_total_stars': len(sigfe_array),
        'method': (f'Anchor point with auto-calibrated k={k_calibration:.2f} dex/Å '
                  f'({k_source})'),
    }


def load_mmfs_data(filename, galaxy_key):
    
    config = GALAXY_CONFIG[galaxy_key]
    
    # ========== KOORDINATEN UND MITGLIEDSCHAFT ==========
    
    # Read CSV
    df = pd.read_csv(filename)
    
    # Convert RA from h:m:s to degrees
    ra = (df['RAh'] + df['RAm']/60 + df['RAs']/3600) * 15
    
    # Convert Dec from d:m:s to degrees
    dec_sign = df['DE_sign'].apply(lambda x: -1 if x == '-' else 1)
    dec = dec_sign * (df['DEd'] + df['DEm']/60 + df['DEs']/3600)
    
    # Angular distance
    ra0 = config['ra_center_deg']
    dec0 = config['dec_center_deg']
    delta_ra = (ra - ra0) * np.cos(np.radians(dec0))
    delta_dec = dec - dec0
    delta_deg = np.sqrt(delta_ra**2 + delta_dec**2)
    delta_arcmin = delta_deg * 60
    
    # Convert to projected kpc
    r_proj_all = delta_arcmin * (config['distance_kpc'] * np.tan(np.radians(1/60)))
    
    # Membership filter
    if 'PM' in df.columns:
        members = df['PM'] > 0.5
    else:
        members = np.ones(len(df), dtype=bool)
    
    # Extract velocities
    if 'VHel_weighted' in df.columns and df['VHel_weighted'].notna().any():
        v_los_all = df['VHel_weighted'].fillna(df['VHel'])
        dv_los_all = df['e_VHel_weighted'].fillna(df['e_VHel'])
    else:
        v_los_all = df['VHel']
        dv_los_all = df['e_VHel']
    
    r_proj = r_proj_all[members].to_numpy()
    v_los = v_los_all[members].to_numpy()
    dv_los = dv_los_all[members].to_numpy()
    
    v_mean = np.mean(v_los)
    v_los_centered = v_los - v_mean
    
    # Plummer radius
    r_pl = config['plummer_radius_kpc']
    
    # ========== 🆕 METALLIZITÄT: Intelligente Auswahl ==========
    
    feh_conversion_info = None
    feh = np.full(len(df), np.nan)
    feh_err = np.full(len(df), np.nan)
    
    # Prüfe verfügbare Daten
    has_anchor = ('feh_mean' in config and config['feh_mean'] is not None and 
                  'feh_uncertainty' in config and config['feh_uncertainty'] is not None)
    has_sigfe = 'SigFe' in df.columns and 'e_SigFe' in df.columns
    has_feh = 'feh' in df.columns
    
    galaxy_name = config.get('name', galaxy_key)
    
    # --- Option 1: ΣFe + Ankerpunkt ---
    if has_sigfe and has_anchor:
        print(f"✅ {galaxy_name}: Konvertiere ΣFe → [Fe/H]")
        print(f"   Ankerpunkt: [Fe/H]_mean = {config['feh_mean']:.2f} ± {config['feh_uncertainty']:.2f} dex")
        
        # Extrahiere ΣFe Rohdaten (alle Sterne, auch non-members)
        sigfe_all = df['SigFe'].to_numpy().astype(float)
        sigfe_err_all = df['e_SigFe'].to_numpy().astype(float)
        
        # Konversion
        conversion_result = convert_sigfe_to_absolute_feh(
            sigfe_all, sigfe_err_all, galaxy_key)
        
        # Speichere Konversions-Info
        feh_conversion_info = {
            'method': conversion_result['method'],
            'k_calibration': conversion_result['k_calibration'],
            'feh_anchor': conversion_result['feh_anchor'],
            'feh_uncertainty': conversion_result['feh_uncertainty'],
            'sigfe_mean': conversion_result['sigfe_mean'],
            'sigfe_std': conversion_result['sigfe_std'],
            'n_stars_with_sigfe': conversion_result['n_stars_with_sigfe'],
        }
        
        # Extrahiere für Mitglieder nur
        feh_all = conversion_result['feh']
        feh_err_all = conversion_result['feh_err']
        feh = feh_all[members]
        feh_err = feh_err_all[members]
        
        print(f"   → k_calibration (auto): {conversion_result['k_calibration']:.2f} dex/Å")
        print(f"   → ΣFe: {conversion_result['sigfe_mean']:.3f} ± {conversion_result['sigfe_std']:.3f} Å")
        print(f"   → [Fe/H] (member): {np.nanmean(feh):.2f} dex (n={np.sum(~np.isnan(feh))})")
    
    # --- Option 2: ΣFe ohne Ankerpunkt ---
    elif has_sigfe and not has_anchor:
        print(f"⚠️  {galaxy_name}: ΣFe vorhanden, aber KEIN Ankerpunkt")
        print(f"   → Verwende ΣFe direkt als [Fe/H]-Proxy (keine absolute Skala)")
        
        feh_all = df['SigFe'].to_numpy().astype(float)
        feh_err_all = df['e_SigFe'].to_numpy().astype(float)
        feh = feh_all[members]
        feh_err = feh_err_all[members]
    
    # --- Option 3: Existierende [Fe/H] Spalte ---
    elif has_feh:
        print(f"ℹ️  {galaxy_name}: Verwende existierende [Fe/H] Spalte (kein ΣFe)")
        
        feh_all = clean_metallicity_values(df['feh'])
        if 'feh_error' in df.columns:
            feh_err_all = clean_metallicity_values(df['feh_error'])
        else:
            feh_err_all = np.full(len(df), np.nan)
        
        feh = feh_all[members]
        feh_err = feh_err_all[members]
    
    # --- Option 4: Keine Metallizitätsdaten ---
    else:
        print(f"⚠️  {galaxy_name}: KEINE Metallizitätsdaten gefunden")
        print(f"   (weder ΣFe noch [Fe/H] Spalte)")
    
    # ========== KOORDINATEN FÜR PLOTTING ==========
    
    delta_ra = (ra - ra0) * np.cos(np.radians(dec0)) * 60  # arcmin
    delta_dec = (dec - dec0) * 60  # arcmin
    distance_kpc = config['distance_kpc']
    delta_ra_kpc = delta_ra * distance_kpc * np.tan(np.radians(1/60))
    delta_dec_kpc = delta_dec * distance_kpc * np.tan(np.radians(1/60))
    
    return {
        'r_proj': r_proj,
        'v_los': v_los,
        'v_mean': v_mean,
        'v_los_centered': v_los_centered,
        'dv_los': dv_los,
        'ra': ra[members].to_numpy(),
        'dec': dec[members].to_numpy(),
        'ra_center': ra0,
        'dec_center': dec0,
        'delta_ra_kpc': delta_ra_kpc,
        'delta_dec_kpc': delta_dec_kpc,
        'r_pl': r_pl,
        'n_stars': len(r_proj),
        'feh': feh,
        'feh_error': feh_err,
        'feh_conversion_info': feh_conversion_info
    }


# ============================================================
# ANALYSIS PIPELINE
# ============================================================

def analyze_galaxy(data_file, galaxy_key, data_format='keck',
                   plot=True, compute_jfactor=True,
                   metallicity_method='none', alpha_weight=1.5,
                   n_populations=2, combination_method='population'):
    
    print(f"\n{'='*80}")
    print(f"🔬 UNIVERSAL JEANS ANALYSIS: {GALAXY_CONFIG[galaxy_key]['name']}")
    print(f"   Format: {data_format.upper()} | Method: {metallicity_method}")
    print(f"{'='*80}\n")
    
    boundaries_used = None
    weights = None
    pop_info = None
    full_results = {}
    
    # 1. DATEN LADEN
    if data_format == 'keck':
        data = load_keck_data(data_file, galaxy_key)
    elif data_format == 'mmfs':
        data = load_mmfs_data(data_file, galaxy_key)
    else:
        raise ValueError(f"Unknown data format: {data_format}")
    
    config = GALAXY_CONFIG[galaxy_key]
    
    print(f"✅ Loaded {data['n_stars']} member stars")
    print(f"   r_proj: {data['r_proj'].min():.3f}-{data['r_proj'].max():.3f} kpc")
    
    if plot:
        plot_stellar_distribution(data, config)
        
    # ========================================
    # 3. JEANS ANALYSE JE NACH METHODE
    # ========================================
    
    if 'feh' in data and np.sum(~np.isnan(data['feh'])) > 0:
        # FeH-Daten vorhanden
        if metallicity_method == 'populations':
            met_info = classify_metallicity_population(data['feh'], n_populations=n_populations)
            print(f"🌟 [Fe/H] data: {met_info['n_measured']}/{met_info['n_total']} stars")
            print(f"   Range: [{met_info['feh_min']:.2f}, {met_info['feh_max']:.2f}]")
        else:
            met_info = classify_metallicity_population(data['feh'])
            print(f"🌟 [Fe/H] data: {met_info['n_measured']}/{met_info['n_total']} stars")
            print(f"   Range: [{met_info['feh_min']:.2f}, {met_info['feh_max']:.2f}]")

        data['metallicity_info'] = met_info
    else:
        # Keine FeH-Daten
        print("   No FeH data available")
        data['metallicity_info'] = None

    if metallicity_method == 'none':
        print("   MODE: NONE (Standard Jeans)")
        dv_fit = data['dv_los'].copy()
        res = fit_dark_matter(data['r_proj'], data['v_los_centered'], data['r_pl'], config['bounds'], data['r_proj'].min(), data['r_proj'].max(), delta_v=dv_fit, q=config['q'], max_runtime=1600, maxiter=30, popsize=5, seed=42)
        full_results = {'res': res}
        result_type = metallicity_method
    
    elif metallicity_method == 'weighted':
        print(f"   MODE: WEIGHTED (alpha={alpha_weight:.1f})")
        if data['metallicity_info'] is None:
            print("   Warning: No FeH data, falling back to 'none'")
            return analyze_galaxy(data_file, galaxy_key, data_format, plot, compute_jfactor, metallicity_method='none')
        weights, boundaries_used, pop_info = weight_by_metallicity(data['feh'], method='old_stars', alpha_weight=alpha_weight, adaptive=True)
        data['boundaries_used'] = boundaries_used
        print(f"   Weights: [{weights.min():.2f}, {weights.max():.2f}] (mean={weights.mean():.2f})")
        print(f"   Boundaries: {boundaries_used}")
        res = fit_dark_matter_weighted(
        data['r_proj'], data['v_los_centered'], data['r_pl'],
        config['bounds'], data['r_proj'].min(), data['r_proj'].max(),
        delta_v=data['dv_los'], weights=weights, q=config['q'], maxiter=30, popsize=5, seed=42)
        full_results = {'res': res}
        result_type = metallicity_method
    
    #elif metallicity_method in ['populations', 'binned']:
    #    print(f"   MODE: {metallicity_method.upper()} (n={n_populations})")
    #    if data['metallicity_info'] is None:
    #        print("   Warning: No FeH data, falling back to 'none'")
    #        return analyze_galaxy(data_file, galaxy_key, data_format, plot, compute_jfactor, metallicity_method='none')
    #    full_results = analyze_populations_with_combination(data=data, galaxy_key=galaxy_key, config=config, fit_dark_matter=fit_dark_matter, n_populations=n_populations, combination_method=combination_method, plot=plot)
    #    
    #    # Extrahiere kombinierte Parameter für einheitlichen Output
    #    combined = full_results['combined_results']
    #    rho0_fit, rs_fit, gamma_fit, beta_fit = combined['rho0'], combined['rs'], combined['gamma'], combined['beta']
    #    result_type = f"{metallicity_method}_combined"
    #    res = None
    #    boundaries_used = None
    #    pops = full_results['populations']
    #    if pops:
    #        boundaries_used = sorted([popinfo['boundaries'][1] for popid, popinfo in pops.items() if popinfo.get('boundaries', [None, None])[1] != np.inf])
    
    elif metallicity_method == 'populations':
        print(f" MODE: POPULATIONS (shared halo, n={n_populations})")
        if data['metallicity_info'] is None:
            print(" Warning: No FeH data, falling back to 'none'")
            return analyze_galaxy(data_file, galaxy_key, data_format, plot,
                              compute_jfactor, metallicity_method='none')

        populations = split_by_metallicity_populations(
            data, adaptive=True, n_populations=n_populations)

        if not populations or len(populations) < 2:
            print(" Warning: Could not identify 2 populations, falling back to 'none'")
            return analyze_galaxy(data_file, galaxy_key, data_format, plot,
                              compute_jfactor, metallicity_method='none')

        def pop_data(mask):
            return {
                'r_proj': data['r_proj'][mask],
                'v_los':  data['v_los_centered'][mask],
                'dv_los': data['dv_los'][mask],
                'r_pl':   config['plummer_radius_kpc'],
                }

        masks = [populations[k]['mask'] for k in sorted(populations)]
        shared_result = fit_dark_matter_shared_halo(
            pop_data(masks[0]), pop_data(masks[1]),
            config, max_runtime=1600, maxiter=30, popsize=5, seed=42)

        if not shared_result['success']:
            print(" Warning: Shared halo fit failed, falling back to 'none'")
            return analyze_galaxy(data_file, galaxy_key, data_format, plot,
                              compute_jfactor, metallicity_method='none')

        rho0_fit  = shared_result['rho0']
        rs_fit    = shared_result['rs']
        gamma_fit = shared_result['gamma']
        beta_fit  = shared_result['beta']
        result_type = 'populations_shared_halo'
        res = None
        
        # combined_results-Struktur für einheitlichen Downstream-Code
        combined_results = {
            'rho0':   rho0_fit,
            'rs':     rs_fit,
            'gamma':  gamma_fit,
            'beta':   beta_fit,
            'beta0':  shared_result['beta0'],
            'beta1':  shared_result['beta1'],
            'loglikelihood': shared_result['loglikelihood'],
            'method': 'shared_halo',
            'weights': {k: 1.0 / len(populations) for k in populations},
            }
        full_results = {
            'combined_results': combined_results,   # ← J-Faktor + Return greifen hier
            'shared_result':    shared_result,
            'populations':      populations,
            }
        boundaries_used = sorted([
            popinfo['boundaries'][1]
            for popid, popinfo in populations.items()
            if popinfo.get('boundaries', [None, None])[1] not in (None, np.inf)
            ])

        if plot:
            try:
                plot_population_spatial_distribution(
                    data, populations, galaxy_name=config['name'])
                plot_population_kinematics(
                    data, populations, config['name'], config, full_results)
            except Exception as e:
                print(f" Warning: Could not generate population plots: {e}")
    
    
    
    
    else:
        raise ValueError(f"Unknown metallicity_method: {metallicity_method}")

    # 4. PARAMETER EXTRAKTION (für none/weighted)
    if res is not None:
        rho0_fit, rs_fit, gamma_fit, beta_fit = to_physical_space(res.x)
        ll_fit = res.fun
        fit_success = res.success
    else:
        ll_fit = np.nan
        fit_success = True
    
    print(f"\n✅ FIT RESULTS ({result_type}):")
    print(f"   ρ₀ = {rho0_fit:.2e} M☉/kpc³")
    print(f"   rs = {rs_fit:.3f} kpc")
    print(f"   γ = {gamma_fit:.3f}")
    print(f"   β = {beta_fit:.3f}")
    
    if plot:
        if 'combined_results' in full_results:
            plot_fit_results(data, rho0_fit=full_results['combined_results']['rho0'],
                     rs_fit=full_results['combined_results']['rs'],
                     gamma_fit=full_results['combined_results']['gamma'],
                     beta_fit=full_results['combined_results']['beta'],
                     r_pl=data['r_pl'], config=config)
        else:
            plot_fit_results(data, res, data['r_pl'], config)
    
    if plot and data.get('metallicity_info') is not None:
        galaxy_name = config['name']
        
        if metallicity_method == 'weighted':
            print("   Generating weighted diagnostics...")
            plot_metallicity_diagnostics(data, galaxy_name)
            plot_weight_comparison(data['feh'],boundaries=data.get('boundaries_used'), current_weights=weights, methods=['old_stars'], alpha_weight=alpha_weight)
        
        
    j_result = None
    if compute_jfactor:
        print("\n Computing J-factor...")
        
        # Hole Parameter je nach Modus
        if metallicity_method in ['none', 'weighted']:
            rho0_j, rs_j, gamma_j, beta_j = rho0_fit, rs_fit, gamma_fit, beta_fit
        elif metallicity_method == 'populations':
            # Aus full_results['combined_results']
            rho0_j = full_results['combined_results']['rho0']
            rs_j = full_results['combined_results']['rs'] 
            gamma_j = full_results['combined_results']['gamma']
            beta_j = full_results['combined_results']['beta']
        
        alpha_opt_rad = np.arctan(config['plummer_radius_kpc'] / config['distance_kpc'])
        alpha_opt_deg = np.degrees(alpha_opt_rad)
        j_result = compute_j_factor_angular(
            r_3d_max=10*data['r_pl'],
            rho_0=rho0_j, r_s=rs_j, gamma=gamma_j,
            alpha_max= alpha_opt_deg,
            distance_kpc=config['distance_kpc']
        )
        print(f"   log₁₀(J) = {j_result['log10_J']:.2f}")
    
    # EINHEITLICHER RETURN
    return {
        'galaxy': config['name'],
        'galaxy_key': galaxy_key,
        'n_stars': data['n_stars'],
        'rho0': rho0_fit if 'rho0_fit' in locals() else full_results['combined_results']['rho0'],
        'rs': rs_fit if 'rs_fit' in locals() else full_results['combined_results']['rs'],
        'gamma': gamma_fit if 'gamma_fit' in locals() else full_results['combined_results']['gamma'],
        'beta': beta_fit if 'beta_fit' in locals() else full_results['combined_results']['beta'],
        'r_pl': data['r_pl'],
        'log_likelihood': ll_fit if 'll_fit' in locals() else np.nan,
        'fit_success': fit_success if 'fit_success' in locals() else True,
        'j_factor': j_result,
        'distance_kpc': config['distance_kpc'],
        'data_format': data_format,
        'metallicity_method': metallicity_method,
        'alpha_weight': alpha_weight if metallicity_method == 'weighted' else None,
        'boundaries': boundaries_used,
        'metallicity_info': data.get('metallicity_info'),
        'populations': data.get('populations_adaptive'),
        'population_results': full_results if metallicity_method == 'populations' else None,
        'combined_results': full_results.get('combined_results', None) if isinstance(full_results, dict) else None,
        'result_type': result_type
    }
    
    

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_stellar_distribution(data, config):
    """Plot projected stellar distribution"""
    ra0 = data['ra_center']
    dec0 = data['dec_center']
    dist = config['distance_kpc']
    
    # Convert to projected kpc
    delta_ra_kpc = (data['ra'] - ra0) * np.cos(np.radians(dec0)) * 60 * (dist * np.tan(np.radians(1/60)))
    delta_dec_kpc = (data['dec'] - dec0) * 60 * (dist * np.tan(np.radians(1/60)))
    
    plt.figure(figsize=(7, 7))
    plt.scatter(delta_ra_kpc, delta_dec_kpc, s=2, alpha=0.6, color='purple')
    plt.axhline(0, color='gray', lw=0.5, ls='--')
    plt.axvline(0, color='gray', lw=0.5, ls='--')
    plt.gca().invert_xaxis()
    plt.xlabel("ΔRA [kpc]", fontsize=12)
    plt.ylabel("ΔDec [kpc]", fontsize=12)
    plt.title(f"{config['name']}: Stellar Distribution\n({data['n_stars']} members)", fontsize=13)
    plt.axis("equal")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()

    
def plot_fit_results(data, res=None, r_pl=None, config=None, rho0_fit=None, rs_fit=None, gamma_fit=None, beta_fit=None):
    # Priorisiere übergebene Parameter
    if rho0_fit is not None and rs_fit is not None:
        # Verwende direkt übergebene physical parameters
        pass
    elif res is not None:
        # Fallback zu res.x
        rho0_fit, rs_fit, gamma_fit, beta_fit = to_physical_space(res.x)
    else:
        print("Warning: No fit parameters available")
        return    
    
    # Figure 1: Density profile
    r_vals = np.logspace(-2, 1, 100)
    rho_vals = gnfw_density(r_vals, rho0_fit, rs_fit, gamma_fit)
    
    plt.figure(figsize=(7, 6))
    plt.plot(r_vals, rho_vals, 'b-', linewidth=2.5, label='Fitted gNFW profile')
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("r [kpc]", fontsize=12)
    plt.ylabel(r"$\rho_{\mathrm{DM}}(r)$ [M$_\odot$/kpc$^3$]", fontsize=12)
    plt.title(f"{config['name']}: Dark Matter Density Profile", fontsize=13)
    plt.grid(True, alpha=0.3, which='both')
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()
    
    # Figure 2: Velocity dispersion profile
    nbins = max(int(np.sqrt(len(data['r_proj']))/2), 5)
    r_obs, sigma_obs, sigma_intr, sigma_err, count = calculate_sigma_los_radial(
        data['r_proj'], data['v_los_centered'], vlos_err=data['dv_los'], nbins=nbins)
    
    r_smooth = np.logspace(np.log10(r_pl*0.01), np.log10(r_pl*15), 200)
    sigma_fit_smooth = sigma_los_vectorized(r_smooth, rho0_fit, rs_fit, gamma_fit, 
                                           r_pl, beta_fit, config['q'], a=32)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(r_smooth, sigma_fit_smooth, 'r-', linewidth=2.5, 
           label=f'Fit: ρ₀={rho0_fit:.2e}, rs={rs_fit:.2f}, γ={gamma_fit:.2f}, β={beta_fit:.2f}')
    ax.errorbar(r_obs, sigma_obs, yerr=sigma_err, fmt='o', color='darkblue', 
               markersize=7, capsize=5, capthick=2, label='Observed (raw)', 
               alpha=0.8, elinewidth=2)
    
    if np.any(np.abs(sigma_obs - sigma_intr) > 0.01):
        ax.errorbar(r_obs, sigma_intr, yerr=sigma_err, fmt='s', color='darkgreen', 
                   markersize=6, capsize=4, capthick=1.5, 
                   label='Intrinsic (measurement corrected)', alpha=0.6, elinewidth=1.5)
    
    if len(data['r_proj']) < 15000:
        ax.scatter(data['r_proj'], np.abs(data['v_los_centered']), 
                  alpha=0.2, s=15, color='gray', label='Individual stars')
    
    ax.set_xlabel('Projected Radius $r$ [kpc]', fontsize=13)
    ax.set_ylabel('Line-of-sight dispersion $\\sigma_{los}$ [km/s]', fontsize=13)
    ax.set_xscale('log')
    ax.set_yscale('linear')
    ax.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    ax.legend(fontsize=10, loc='best')
    ax.set_title('Velocity Dispersion Profile', fontsize=12)
    plt.tight_layout()
    plt.show()

# ============================================================
# BATCH ANALYSIS FOR MULTIPLE GALAXIES
# ============================================================
def save_per_galaxy_csvs(results_by_method: dict, outputdir: str):
    """
    Speichert pro Galaxie eine eigene CSV mit allen Methoden untereinander.
    
    results_by_method: dict  { method_label: dfresults (pd.DataFrame) }
        z.B. {'baseline': df_base, 'weighted': df_weighted, 'populations': df_pop}
    """
    # Alle Zeilen aller Methoden zusammenführen mit method-Spalte
    frames = []
    for method_label, df in results_by_method.items():
        df = df.copy()
        df['method'] = method_label
        frames.append(df)
    df_all = pd.concat(frames, ignore_index=True)

    # Pro galaxykey eine eigene CSV
    for galaxykey in df_all['galaxykey'].unique():
        df_gal = df_all[df_all['galaxykey'] == galaxykey].copy()
        galaxy_name = df_gal['galaxy'].iloc[0] if 'galaxy' in df_gal.columns else galaxykey

        rows = []
        for _, row in df_gal.iterrows():
            method = row.get('method', 'NA')
            nstars  = row.get('nstars', 'NA')
            rpl     = row.get('rpl', 'NA')
            rho0    = row.get('rho0', float('nan'))
            rs      = row.get('rs', float('nan'))
            gamma   = row.get('gamma', float('nan'))
            beta    = row.get('beta', float('nan'))
            log10J  = row.get('log10J', float('nan'))
            NFeH    = row.get('NFeH', 'NA')
            FeHmedian = row.get('FeHmedian', 'NA')
            FeHrange  = row.get('FeHrange', 'NA')
            combmethod = row.get('combinationmethod', 'NA')

            # Populations-Unterzeilen aus populationresults extrahieren
            pop_results = row.get('populationresults')
            if isinstance(pop_results, dict) and 'populations' in pop_results:
                pops = pop_results['populations']
                for pop_id in sorted(pops):
                    p = pops[pop_id]
                    bounds = p.get('boundaries', [float('-inf'), float('inf')])
                    feh_range = f"{bounds[0]:.3f} - {bounds[1]:.3f}" if bounds else 'NA'
                    rows.append({
                        'Method':       f"{method} / Pop {pop_id}",
                        'FeH_boundary': feh_range,
                        'Nstars':       p.get('nstars', 'NA'),
                        'rpl_kpc':      rpl,
                        'rho0':         p.get('rho0', float('nan')),
                        'rs_kpc':       p.get('rs', float('nan')),
                        'gamma':        p.get('gamma', float('nan')),
                        'beta':         p.get('beta', float('nan')),
                        'log10J':       float('nan'),
                        'NFeH':         p.get('nmeasured', 'NA'),
                        'FeH_median':   p.get('fehmedian', 'NA'),
                        'FeH_range':    feh_range,
                        'combination':  combmethod,
                    })
                # COMBINED-Zeile
                rows.append({
                    'Method':       f"{method} / COMBINED",
                    'FeH_boundary': 'NA',
                    'Nstars':       nstars,
                    'rpl_kpc':      rpl,
                    'rho0':         rho0,
                    'rs_kpc':       rs,
                    'gamma':        gamma,
                    'beta':         beta,
                    'log10J':       log10J,
                    'NFeH':         NFeH,
                    'FeH_median':   FeHmedian,
                    'FeH_range':    FeHrange,
                    'combination':  combmethod,
                })
            else:
                # Einfache Methode (baseline, weighted) – eine Zeile
                rows.append({
                    'Method':       method,
                    'FeH_boundary': 'NA',
                    'Nstars':       nstars,
                    'rpl_kpc':      rpl,
                    'rho0':         rho0,
                    'rs_kpc':       rs,
                    'gamma':        gamma,
                    'beta':         beta,
                    'log10J':       log10J,
                    'NFeH':         NFeH,
                    'FeH_median':   FeHmedian,
                    'FeH_range':    FeHrange,
                    'combination':  combmethod,
                })

        df_out = pd.DataFrame(rows)
        # Zahlen runden für Lesbarkeit
        for col in ['rho0', 'rs_kpc', 'gamma', 'beta', 'log10J']:
            if col in df_out.columns:
                df_out[col] = pd.to_numeric(df_out[col], errors='coerce').round(4)

        csvpath = f"{outputdir}/{galaxykey}.csv"
        df_out.to_csv(csvpath, index=False)
        print(f"  Per-galaxy CSV gespeichert: {csvpath}")




def batch_analyze(galaxy_files_dict, metallicity_method='none', alpha_weight=1.5):
    """
    Batch analyze multiple galaxies with optional metallicity integration.
    
    Parameters:
    -----------
    galaxy_files_dict : dict
        Dict of {galaxy_key: (data_file, data_format), ...}
    metallicity_method : str
        'none', 'weighted', 'populations', 'binned'
    alpha_weight : float
        Weighting strength (1.2-2.0)
    
    Returns:
    --------
    pd.DataFrame : Results for all galaxies
    """
    results = []
    
    for galaxy_key, (data_file, data_format) in galaxy_files_dict.items():
        try:
            result = analyze_galaxy(data_file, galaxy_key, data_format,
                                  plot=True, compute_jfactor=True,
                                  metallicity_method=metallicity_method,
                                  alpha_weight=alpha_weight)
            results.append(result)
        except Exception as e:
            print(f"\n❌ Error analyzing {galaxy_key}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create summary DataFrame
    df_results = pd.DataFrame(results)
    df_results['log10_J'] = df_results['j_factor'].apply(
        lambda x: x['log10_J'] if x else np.nan)
    df_results['FeH_median'] = df_results['metallicity_info'].apply(
        lambda x: x.get('feh_median', np.nan) if x else np.nan)
    df_results['FeH_range'] = df_results['metallicity_info'].apply(
        lambda x: f"{x.get('feh_min', np.nan):.2f}-{x.get('feh_max', np.nan):.2f}" 
        if x else "N/A")
    df_results['combination_method'] = df_results['combined_results'].apply(
        lambda x: x.get('method', 'N/A') if x else 'N/A')
    df_results['Pop1_weight'] = df_results['combined_results'].apply(
        lambda x: x.get('weights', {}).get(0, np.nan) if x else np.nan)
    df_results['Pop2_weight'] = df_results['combined_results'].apply(
        lambda x: x.get('weights', {}).get(1, np.nan) if x else np.nan)
    df_results['N_FeH'] = df_results['metallicity_info'].apply(
    lambda x: x.get('n_measured', np.nan) if x else np.nan)

    df_summary = pd.DataFrame({
    'galaxy': df_results['galaxy'].fillna('N/A'),
    'n_stars': df_results['n_stars'].fillna(0),
    'rho0': df_results['rho0'].fillna(np.nan),
    'rs': df_results['rs'].fillna(np.nan),
    'gamma': df_results['gamma'].fillna(np.nan),
    'beta': df_results['beta'].fillna(np.nan),
    'j-Factor (log10)': df_results['log10_J'].fillna(np.nan),
    'N_FeH': df_results['metallicity_info'].apply(lambda x: x.get('n_measured', np.nan) if x else np.nan),
    'FeH_median': df_results['metallicity_info'].apply(lambda x: x.get('feh_median', np.nan) if x else np.nan),
    'FeH_range': df_results['metallicity_info'].apply(
        lambda x: f"{x.get('feh_min', np.nan):.2f} - {x.get('feh_max', np.nan):.2f}" if x else 'N/A'),
    'boundaries': df_results['boundaries'].apply(lambda x: ', '.join([f"{b:.3f}" for b in x]) if x else 'NA'),
    'combination_method': df_results['combined_results'].apply(lambda x: x.get('method', 'N/A') if x else 'N/A')
    })

    # Speichere Summary
    output_dir = './jeans_results'
    csv_file = f"{output_dir}/batch_summary_{metallicity_method}.csv"
    df_summary.to_csv(csv_file, index=False)
    print(f"✓ Kompakte Summary gespeichert: {csv_file}")
    
    print(f"\n{'='*70}")
    print(f" BATCH ANALYSIS SUMMARY ({metallicity_method.upper()})")
    print(f"{'='*70}")
    print(df_results[['galaxy', 'n_stars', 'rho0', 'rs', 'gamma', 'beta', 'log10_J',
                      'N_FeH', 'FeH_median', 'combination_method']].round(3).to_string(index=False))
        

    return df_results



# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    
    files = {
         'ursa_minor': (os.path.join(DATA_DIR, 'table_keck_v2.csv'), 'keck'),
         'ursa_minor_mock': (os.path.join(DATA_DIR, 'mock_keck_format_UMi.csv'), 'keck'),
         'ursa_minor_mock_2': (os.path.join(DATA_DIR, 'two_pop_mock_UMi.csv'), 'keck'),
         'carina': (os.path.join(DATA_DIR, 'MMFS_Spectroscopy_Carina.csv'), 'mmfs'),
         'carina_mock': (os.path.join(DATA_DIR, 'mock_keck_format_Carina.csv'), 'keck'),
         'carina_mock_2': (os.path.join(DATA_DIR, 'two_pop_mock_Carina.csv'), 'keck'),
         'fornax': (os.path.join(DATA_DIR, 'MMFS_Spectroscopy_Fornax.csv'), 'mmfs'),
         'fornax_mock': (os.path.join(DATA_DIR, 'mock_keck_format_fornax.csv'), 'keck'),
         'fornax_mock_2': (os.path.join(DATA_DIR, 'two_pop_mock_fornax.csv'), 'keck'),
         'sculptor': (os.path.join(DATA_DIR, 'MMFS_Spectroscopy_Sculptor.csv'), 'mmfs'),
         'sculptor_mock': (os.path.join(DATA_DIR, 'mock_keck_format_sculptor.csv'), 'keck'),
         'sculptor_mock_2': (os.path.join(DATA_DIR, 'two_pop_mock_sculptor.csv'), 'keck'),
         'sextans': (os.path.join(DATA_DIR, 'MMFS_Spectroscopy_Sextans.csv'), 'mmfs'),
         'sextans_mock': (os.path.join(DATA_DIR, 'mock_keck_format_sextans.csv'), 'keck'),
         'draco': (os.path.join(DATA_DIR, 'Draco_Walker2023_MMFS_Format.csv'), 'mmfs'),
         'draco_mock': (os.path.join(DATA_DIR, 'mock_keck_format_draco.csv'), 'keck')
    }
    
    
    
    # ============================================================
    # RUN 1: BASELINE - WITHOUT METALLICITY
    # ============================================================
    print("\n" + "="*70)
    print(" JEANS ANALYSIS: BASELINE (NO METALLICITY)")
    print("="*70)
    results_baseline = batch_analyze(files, metallicity_method='none')
    
    # ============================================================
    # RUN 2: WITH METALLICITY WEIGHTING
    # ============================================================
    print("\n" + "="*70)
    print(" JEANS ANALYSIS: WITH METALLICITY WEIGHTING")
    print("="*70)
    results_weighted = batch_analyze(files, metallicity_method='weighted', alpha_weight=1.5)
    
    # ============================================================
    # RUN 3: POPULATION-BASED ANALYSIS
    # ============================================================
    print("\n" + "="*70)
    print(" JEANS ANALYSIS: POPULATION-BASED (WITH SPATIAL PLOTS)")
    print("="*70)
    results_populations = batch_analyze(files, metallicity_method='populations')
    
    
    
    
    # ============================================================
    # COMPARISON TABLE
    # ============================================================
    print("\n" + "="*70)
    print(" COMPARISON: BASELINE vs WEIGHTED vs POPULATIONS")
    print("="*70 + "\n")
    
    comparison_rows = []
    def pct_change(new, old):
        if pd.isna(new) or pd.isna(old) or abs(old) < 1e-6:
            return float('nan')
        return (new / old - 1) * 100

    for idx, row in results_weighted.iterrows():
        galaxy_key = row['galaxy_key']
        galaxy_display = f"{row['galaxy']} ({galaxy_key})"
        baseline_rows   = results_baseline[results_baseline['galaxy_key'] == galaxy_key]
        population_rows = results_populations[results_populations['galaxy_key'] == galaxy_key]
        
        if baseline_rows.empty or population_rows.empty:
            print(f"{galaxy_display}: ⚠️  Nicht in allen Methoden vorhanden.")
            continue
        baseline    = baseline_rows.iloc[0]
        weighted    = row
        populations = population_rows.iloc[0]

        print(f"{galaxy_display}:")
        print(f"  {'Method':<20} {'ρ₀ [M☉/kpc³]':<20} {'rs [kpc]':<15} {'γ':<10} {'β':<10}")
        print(f"  {'-'*65}")
        print(f"  {'BASELINE':<20} {baseline['rho0']:.2e}     {baseline['rs']:.3f}         {baseline['gamma']:.3f}    {baseline['beta']:.3f}")
        print(f"  {'WEIGHTED (α=1.5)':<20} {weighted['rho0']:.2e}     {weighted['rs']:.3f}         {weighted['gamma']:.3f}    {weighted['beta']:.3f}")
        print(f"  {'POPULATIONS':<20} {populations['rho0']:.2e}     {populations['rs']:.3f}         {populations['gamma']:.3f}    {populations['beta']:.3f}")
        print()
        
        # Calculate percentage changes
        print(f"  Percentage changes (WEIGHTED vs BASELINE):")
        print(f"    ρ₀: {(weighted['rho0']/baseline['rho0']-1)*100:+.1f}%")
        print(f"    rs: {(weighted['rs']/baseline['rs']-1)*100:+.1f}%")
        print(f"    γ:  {(weighted['gamma']/baseline['gamma']-1)*100:+.1f}%")
        print(f"    β:  {(weighted['beta']/baseline['beta']-1)*100:+.1f}%")
        print()
       
        print(f"  Percentage changes (POPULATIONS vs BASELINE):")
        print(f"    ρ₀: {(populations['rho0']/baseline['rho0']-1)*100:+.1f}%")
        print(f"    rs: {(populations['rs']/baseline['rs']-1)*100:+.1f}%")
        print(f"    γ:  {(populations['gamma']/baseline['gamma']-1)*100:+.1f}%")
        print(f"    β:  {(populations['beta']/baseline['beta']-1)*100:+.1f}%")
        print()
        
        for method_label, res in [('baseline', baseline), ('weighted', weighted), ('populations', populations)]:
            comparison_rows.append({
            'galaxy_key':         galaxy_key,
            'galaxy':             row['galaxy'],
            'method':             method_label,
            'rho0':               res['rho0'],
            'rs':                 res['rs'],
            'gamma':              res['gamma'],
            'beta':               res['beta'],
            'log10J':             res.get('log10_J', np.nan),
            'n_stars':             res.get('n_stars', np.nan),
            'pct_rho0_vs_base':   pct_change(res['rho0'],  baseline['rho0'])  if method_label != 'baseline' else np.nan,
            'pct_rs_vs_base':     pct_change(res['rs'],    baseline['rs'])    if method_label != 'baseline' else np.nan,
            'pct_gamma_vs_base':  pct_change(res['gamma'], baseline['gamma']) if method_label != 'baseline' else np.nan,
            'pct_beta_vs_base':   pct_change(res['beta'],  baseline['beta'])  if method_label != 'baseline' else np.nan,
        })
    df_comparison = pd.DataFrame(comparison_rows)
    comparison_file = f"{output_dir}/comparison_all_methods.csv"
    df_comparison.to_csv(comparison_file, index=False)
    print(f"\nVergleichstabelle gespeichert: {comparison_file}")
     
    results_by_method = {}
    if results_baseline is not None:
        results_by_method['baseline']    = results_baseline
    if results_weighted is not None:
        results_by_method['weighted']    = results_weighted
    if results_populations is not None:
        results_by_method['populations'] = results_populations
    save_per_galaxy_csvs(results_by_method, output_dir)
    
    
    print("="*70)
    print(" ✓ ANALYSIS COMPLETE")
    print("="*70)
    
    # Close logger handlers
    logger = logging.getLogger()
    handlers = logger.handlers[:]
    for handler in handlers:
        handler.close()
        logger.removeHandler(handler)