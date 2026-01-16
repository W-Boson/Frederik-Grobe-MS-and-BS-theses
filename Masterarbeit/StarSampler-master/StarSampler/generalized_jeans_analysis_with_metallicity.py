# -*- coding: utf-8 -*-
"""
Generalized Jeans Analysis for dwarf Spheroidal Galaxies
WITH Metallicity Integration
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import hyp2f1
import time

# Import core Jeans functions
from Jeans_Analyse_anisotrop import (
    fit_dark_matter, gnfw_density, to_physical_space,
    sigma_los_vectorized, logL_single_star_numba,
    compute_j_factor_angular, calculate_sigma_los_radial
)

# Import metallicity functions
from jeans_metallicity import (
    classify_metallicity_population,
    weight_by_metallicity,
    split_by_metallicity_populations,
    plot_metallicity_diagnostics,
    plot_population_spatial_distribution,
    plot_population_kinematics
)

# ============================================================
# GALAXY CONFIGURATION DATABASE
# ============================================================

GALAXY_CONFIG = {
    'ursa_minor': {
        'name': 'Ursa Minor',
        'ra_center_deg': (15 + 9/60 + 7.7/3600) * 15,  # 15h09m07.7s
        'dec_center_deg': 67 + 13/60 + 4/3600,  # 67°13′04″
        'distance_kpc': 76.0,
        'half_mass_radius_kpc': 0.15,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,  # J-factor integration angle [deg]
        'q': 0.44
    },
    'ursa_minor_mock': {
        'name': 'Ursa Minor (Mock)',
        'ra_center_deg': (15 + 9/60 + 7.7/3600) * 15,
        'dec_center_deg': 67 + 13/60 + 4/3600,
        'distance_kpc': 76.0,
        'half_mass_radius_kpc': 0.15,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.44
    },
    'carina': {
        'name': 'Carina',
        'ra_center_deg': (6 + 41/60 + 36.7/3600) * 15,
        'dec_center_deg': -(50 + 57/60 + 58/3600),
        'distance_kpc': 105.0,
        'half_mass_radius_kpc': 0.137,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.67
    },
    'fornax': {
        'name': 'Fornax',
        'ra_center_deg': (2 + 39/60 + 59.3/3600) * 15,
        'dec_center_deg': -(34 + 26/60 + 57/3600),
        'distance_kpc': 147.0,
        'half_mass_radius_kpc': 0.339,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.8,
        'q': 0.70
    },
    'sculptor': {
        'name': 'Sculptor',
        'ra_center_deg': (1 + 0/60 + 9.4/3600) * 15,
        'dec_center_deg': -(33 + 42/60 + 32/3600),
        'distance_kpc': 86.0,
        'half_mass_radius_kpc': 0.094,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.68
    },
    'sextans': {
        'name': 'Sextans',
        'ra_center_deg': (10 + 13/60 + 3/3600) * 15,
        'dec_center_deg': -(1 + 36/60 + 53/3600),
        'distance_kpc': 86.0,
        'half_mass_radius_kpc': 0.294,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-0.1, 2.9), (-0.5, 0.9)],
        'alpha_max': 0.5,
        'q': 0.65
    },
    'draco': {
        'name': 'Draco',
        'ra_center_deg': 260.06,
        'dec_center_deg': 57.915,
        'distance_kpc': 76.0,
        'half_mass_radius_kpc': 0.120,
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
    """
    Load Keck/DEIMOS format data
    
    Expected columns: ra, dec, vlos, vlos_error, mem_dsph
    Optional: feh_unique, feh_error_unique (or feh, feh_error)
    
    Returns:
    --------
    dict : Includes 'feh' and 'feh_error' if available
    """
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
    factor = (0.5**(-2/3) - 1)**(-0.5)
    r_pl = factor * config['half_mass_radius_kpc']
    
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
        'r_pl': r_pl,
        'n_stars': len(r_proj),
        'feh': feh,
        'feh_error': feh_err,
    }


def load_mmfs_data(filename, galaxy_key):
    """
    Load MMFS/Magellan format data
    
    Expected columns: Target, RAh, RAm, RAs, DE_sign, DEd, DEm, DEs,
    VHel, e_VHel, PM
    Optional: feh, feh_error
    
    Returns:
    --------
    dict : Includes 'feh' and 'feh_error' if available
    """
    config = GALAXY_CONFIG[galaxy_key]
    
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
    factor = (0.5**(-2/3) - 1)**(-0.5)
    r_pl = factor * config['half_mass_radius_kpc']
    
    # Metallicity loading (if available)
    if 'feh' in df.columns:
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
        'r_pl': r_pl,
        'n_stars': len(r_proj),
        'feh': feh,
        'feh_error': feh_err,
    }

# ============================================================
# ANALYSIS PIPELINE
# ============================================================

def analyze_galaxy(data_file, galaxy_key, data_format='keck',
                  plot=True, compute_jfactor=True,
                  metallicity_method='none', alpha_weight=1.5):
    
    print(f"\n{'='*70}")
    print(f" JEANS ANALYSIS: {GALAXY_CONFIG[galaxy_key]['name']}")
    print(f" Format: {data_format.upper()} | Method: {metallicity_method}")
    print(f"{'='*70}\n")
    
    # Load data
    print(f" Loading data from {data_file}...")
    if data_format == 'keck':
        data = load_keck_data(data_file, galaxy_key)
    elif data_format == 'mmfs':
        data = load_mmfs_data(data_file, galaxy_key)
    else:
        raise ValueError(f"Unknown data format: {data_format}")
    
    print(f" Loaded {data['n_stars']} member stars")
    print(f" r_proj range: {data['r_proj'].min():.3f} - {data['r_proj'].max():.3f} kpc")
    print(f" v_los mean: {data['v_mean']:.1f} km/s")
    print(f" v_los range: {data['v_los_centered'].min():.2f} - {data['v_los_centered'].max():.2f} km/s")
    
    # Estimate Plummer radius (alternative calculation for diagnostics)
    r_pl_median = np.median(data['r_proj']) * 0.7463
    print(f" Plummer radius (median): {r_pl_median:.3f} kpc")
    
    # Print metallicity info if available
    if 'feh' in data and not np.all(np.isnan(data['feh'])):
        met_info = classify_metallicity_population(data['feh'], data['feh_error'])
        print(f"\n 🌟 Metallicity Information:")
        print(f"   With [Fe/H] data: {met_info['n_measured']} / {met_info['n_total']} stars ({100*met_info['n_measured']/met_info['n_total']:.1f}%)")
        if met_info['n_measured'] > 0:
            print(f"   [Fe/H] range: [{met_info['feh_min']:.2f}, {met_info['feh_max']:.2f}]")
            print(f"   Median [Fe/H]: {met_info['feh_median']:.2f}")
            print(f"   Population II ([Fe/H]<-1.5): {met_info['pop2_count']} ({100*met_info['pop2_fraction']:.1f}%)")
            print(f"   Intermediate: {met_info['intermediate_count']} ({100*met_info['intermediate_fraction']:.1f}%)")
            print(f"   Younger: {met_info['younger_count']} ({100*met_info['younger_fraction']:.1f}%)")
        data['metallicity_info'] = met_info
    else:
        print(f" No metallicity data available")
        data['metallicity_info'] = None
    
    # Plot stellar positions
    if plot:
        plot_stellar_distribution(data, GALAXY_CONFIG[galaxy_key])
    
    # Fit dark matter profile
    config = GALAXY_CONFIG[galaxy_key]
    
    # Prepare velocity error array (with optional metallicity weighting)
    dv_for_fit = data['dv_los'].copy()
    
    if metallicity_method == 'weighted' and 'feh' in data:
        if not np.all(np.isnan(data['feh'])):
            print(f"\n ⚖️  Applying metallicity weighting")
            print(f"   Method: old_stars | α={alpha_weight:.1f}")
            weights = weight_by_metallicity(data['feh'], method='old_stars', alpha_weight=alpha_weight)
            print(f"   Weight range: [{weights.min():.3f}, {weights.max():.3f}]")
            print(f"   Mean weight: {weights.mean():.3f}")
            # Scale errors inversely with weight
            dv_for_fit = data['dv_los'] / np.sqrt(weights)
        else:
            print(f" Warning: metallicity_method='weighted' but no [Fe/H] data available")
            metallicity_method = 'none'
    
    print("\n🔬 Fitting gNFW profile...")
    print(f" Bounds: ρ₀ = [{config['bounds'][0][0]:.0e}, {config['bounds'][0][1]:.0e}] M☉/kpc³")
    print(f" rs = [{config['bounds'][1][0]:.2f}, {config['bounds'][1][1]:.2f}] kpc")
    print(f" γ = [{config['bounds'][2][0]:.2f}, {config['bounds'][2][1]:.2f}]")
    
    start = time.perf_counter()
    res = fit_dark_matter(
        data['r_proj'], data['v_los_centered'], data['r_pl'], config['bounds'],
        data['r_proj'].min(), data['r_proj'].max(), delta_v=dv_for_fit, q=config['q'],
        max_runtime=1600, maxiter=30, popsize=5, seed=42)
    end = time.perf_counter()
    
    print(f" Fit completed in {end - start:.2f} seconds")
    print(f" Success: {res.success}")
    
    # Extract parameters
    rho0_fit, rs_fit, gamma_fit, beta_fit = to_physical_space(res.x)
    
    print(f"\n FIT RESULTS:")
    print(f" ρ₀ = {rho0_fit:.2e} M☉/kpc³")
    print(f" rs = {rs_fit:.3f} kpc")
    print(f" γ = {gamma_fit:.3f}")
    print(f" β = {beta_fit:.3f}")
    
    # Compute likelihood
    sigma_fit = sigma_los_vectorized(data['r_proj'], rho0_fit, rs_fit, gamma_fit, 
                                    data['r_pl'], beta_fit, config['q'])
    ll_fit = logL_single_star_numba(data['r_proj'], data['v_los_centered'], 
                                   data['r_pl'], sigma_fit, data['dv_los'])
    
    print(f" Log-Likelihood: {ll_fit:.2f}")
    
    # Plot results
    if plot:
        plot_fit_results(data, res, data['r_pl'], config)
    
    # Additional metallicity diagnostic plots
    if plot and data['metallicity_info'] is not None:
        if metallicity_method == 'weighted' and 'feh' in data:
            print(f"\n 📊 Generating metallicity diagnostic plots...")
            try:
                plot_metallicity_diagnostics(data, galaxy_name=config['name'])
            except Exception as e:
                print(f" Warning: Could not generate metallicity plots: {e}")
    
    # J-factor calculation (always from global fit, not population-specific)
    j_result = None
    if compute_jfactor:
        print(f"\n Computing J-factor...")
        j_result = compute_j_factor_angular(
            r_3d_max=25*data['r_pl'],
            rho_0=rho0_fit,
            r_s=rs_fit,
            gamma=gamma_fit,
            alpha_max=config['alpha_max'],
            distance_kpc=config['distance_kpc'],
            N_R=500,
            N_s=500,
            integration_method='fixed'
        )
        print(f" log₁₀(J) = {j_result['log10_J']:.2f}")
        print(f" J = {j_result['J_factor']:.2e} GeV²/cm⁵")
        print(f" Integration angle: {j_result['alpha_max']:.2f}°")
    
    # Return results
    return {
        'galaxy': config['name'],
        'n_stars': data['n_stars'],
        'rho0': rho0_fit,
        'rs': rs_fit,
        'gamma': gamma_fit,
        'beta': beta_fit,
        'r_pl': data['r_pl'],
        'r_pl_median': r_pl_median,
        'log_likelihood': ll_fit,
        'fit_success': res.success,
        'j_factor': j_result,
        'distance_kpc': config['distance_kpc'],
        # Metallicity information
        'metallicity_method': metallicity_method,
        'alpha_weight': alpha_weight if metallicity_method == 'weighted' else None,
        'metallicity_info': data.get('metallicity_info', None),
        'data_format': data_format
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
    plt.scatter(delta_ra_kpc, delta_dec_kpc, s=8, alpha=0.6, color='purple')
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

def plot_fit_results(data, res, r_pl, config):
    """Plot density profile and velocity dispersion"""
    rho0_fit, rs_fit, gamma_fit, beta_fit = to_physical_space(res.x)
    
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
    
    print(f"\n{'='*70}")
    print(f" BATCH ANALYSIS SUMMARY ({metallicity_method.upper()})")
    print(f"{'='*70}\n")
    
    print(df_results[['galaxy', 'n_stars', 'rho0', 'rs', 'gamma', 'beta', 'log10_J']].to_string(index=False))
    
    return df_results

# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    
    files = {
        'ursa_minor': ('table_keck_v2.csv', 'keck'),
         'ursa_minor_mock': ('mock_umi_keck_format.csv', 'keck'),
         'carina': ('MMFS_Spectroscopy_Carina.csv', 'mmfs'),
         'fornax': ('MMFS_Spectroscopy_Fornax.csv', 'mmfs'),
         'sculptor': ('MMFS_Spectroscopy_Sculptor.csv', 'mmfs'),
         'sextans': ('MMFS_Spectroscopy_Sextans.csv', 'mmfs'),
         'draco': ('Draco_Walker2023_MMFS_Format.csv', 'mmfs')
    }
    
    
    # ============================================================
    # RUN 1: BASELINE - WITHOUT METALLICITY
    # ============================================================
    print("\n" + "="*70)
    print(" JEANS ANALYSIS: BASELINE (NO METALLICITY)")
    print("="*70)
    results_baseline = batch_analyze(files, metallicity_method='none')
    results_baseline.to_csv('jeans_analysis_results_baseline.csv', index=False)
    print("\n✓ Results saved to jeans_analysis_results_baseline.csv")
    
    # ============================================================
    # RUN 2: WITH METALLICITY WEIGHTING
    # ============================================================
    print("\n" + "="*70)
    print(" JEANS ANALYSIS: WITH METALLICITY WEIGHTING")
    print("="*70)
    results_weighted = batch_analyze(files, metallicity_method='weighted', alpha_weight=1.5)
    results_weighted.to_csv('jeans_analysis_results_weighted.csv', index=False)
    print("\n✓ Results saved to jeans_analysis_results_weighted.csv")
    
    # ============================================================
    # RUN 3: POPULATION-BASED ANALYSIS
    # ============================================================
    print("\n" + "="*70)
    print(" JEANS ANALYSIS: POPULATION-BASED (WITH SPATIAL PLOTS)")
    print("="*70)
    results_populations = batch_analyze(files, metallicity_method='populations')
    results_populations.to_csv('jeans_analysis_results_populations.csv', index=False)
    print("\n✓ Results saved to jeans_analysis_results_populations.csv")
    
    # ============================================================
    # POPULATION SPATIAL DISTRIBUTION PLOTS
    # ============================================================
    print("\n" + "="*70)
    print(" GENERATING POPULATION SPATIAL DISTRIBUTION PLOTS")
    print("="*70)
    
    for galaxy_key, (data_file, data_format) in files.items():
        print(f"\n Generating spatial plots for {galaxy_key}...")
        
        # Load data
        if data_format == 'keck':
            data = load_keck_data(data_file, galaxy_key)
        else:
            data = load_mmfs_data(data_file, galaxy_key)
        
        # Generate spatial distribution plots
        try:
            plot_population_spatial_distribution(data, GALAXY_CONFIG[galaxy_key])
            print(f" ✓ Spatial distribution plots generated for {galaxy_key}")
        except Exception as e:
            print(f" ⚠️  Warning: Could not generate spatial plots: {e}")
    
    # ============================================================
    # COMPARISON TABLE
    # ============================================================
    print("\n" + "="*70)
    print(" COMPARISON: BASELINE vs WEIGHTED vs POPULATIONS")
    print("="*70 + "\n")
    
    for idx, row in results_weighted.iterrows():
        galaxy = row['galaxy']
        
        baseline = results_baseline[results_baseline['galaxy'] == galaxy].iloc[0]
        weighted = row
        populations = results_populations[results_populations['galaxy'] == galaxy].iloc[0]
        
        print(f"{galaxy}:")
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
    
    print("="*70)
    print(" ✓ ANALYSIS COMPLETE")
    print("="*70)
    
    # Close logger handlers
    logger = logging.getLogger()
    handlers = logger.handlers[:]
    for handler in handlers:
        handler.close()
        logger.removeHandler(handler)