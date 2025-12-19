
# -*- coding: utf-8 -*-
"""
Generalized Jeans Analysis for dwarf Spheroidal Galaxies
Supports multiple data formats: Keck/DEIMOS and MMFS/Magellan
"""
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import hyp2f1
import time
from Jeans_Analyse_final import (
    fit_dark_matter, gnfw_density, to_physical_space, 
    sigma_los_vectorized, logL_single_star_numba, 
    compute_j_factor_angular, calculate_sigma_los_radial
)
from simple_stellar_plot import plot_stellar_positions_2d

# ============================================================
# GALAXY CONFIGURATION DATABASE
# ============================================================

GALAXY_CONFIG = {
    'ursa_minor': {
        'name': 'Ursa Minor',
        'ra_center_deg': (15 + 9/60 + 7.7/3600) * 15,  # 15h09m07.7s
        'dec_center_deg': 67 + 13/60 + 4/3600,         # 67°13′04″
        'distance_kpc': 76.0,
        'plummer_radius_kpc': 0.208,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-1, 2.9)],
        'alpha_max': 0.5,  # J-factor integration angle [deg]
    },
    'ursa_minor_mock': {
        'name': 'Ursa Minor',
        'ra_center_deg': (15 + 9/60 + 7.7/3600) * 15,  # 15h09m07.7s
        'dec_center_deg': 67 + 13/60 + 4/3600,         # 67°13′04″
        'distance_kpc': 76.0,
        'plummer_radius_kpc': 0.23,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-1, 2.9)],
        'alpha_max': 0.5,  # J-factor integration angle [deg]
    },
    'carina': {
        'name': 'Carina',
        'ra_center_deg': (6 + 41/60 + 36.7/3600) * 15,  # 06h41m36.7s
        'dec_center_deg': -(50 + 57/60 + 58/3600),      # -50°57′58″
        'distance_kpc': 105.0,
        'plummer_radius_kpc': 0.26,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-1, 2.9)],
        'alpha_max': 0.5,
    },
    'fornax': {
        'name': 'Fornax',
        'ra_center_deg': (2 + 39/60 + 59.3/3600) * 15,  # 02h39m59.3s
        'dec_center_deg': -(34 + 26/60 + 57/3600),      # -34°26′57″
        'distance_kpc': 147.0,
        'plummer_radius_kpc': 0.71,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-1, 2.9)],
        'alpha_max': 0.8,
    },
    'sculptor': {
        'name': 'Sculptor',
        'ra_center_deg': (1 + 0/60 + 9.4/3600) * 15,    # 01h00m09.4s
        'dec_center_deg': -(33 + 42/60 + 32/3600),      # -33°42′32″
        'distance_kpc': 86.0,
        'plummer_radius_kpc': 0.29,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-1, 2.9)],
        'alpha_max': 0.5,
    },
    'sextans': {
        'name': 'Sextans',
        'ra_center_deg': (10 + 13/60 + 3/3600) * 15,    # 10h13m03s
        'dec_center_deg': -(1 + 36/60 + 53/3600),       # -01°36′53″
        'distance_kpc': 86.0,
        'plummer_radius_kpc': 0.70,
        'bounds': [(1e5, 1e10), (0.1, 10.0), (-1, 2.9)],
        'alpha_max': 0.5,
    },
    'draco': {
    'name': 'Draco',
    'ra_center_deg': 260.06,
    'dec_center_deg': 57.915,
    'distance_kpc': 76.0,
    'plummer_radius_kpc': 0.22,
    'bounds': [(1e5, 1e10), (0.1, 10.0), (-1, 2.9)],
    'alpha_max': 0.5,
}
}

# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================

def load_keck_data(filename, galaxy_key):
    """
    Load Keck/DEIMOS format data

    Expected columns: ra, dec, vlos, vlos_error, mem_dsph
    """
    config = GALAXY_CONFIG[galaxy_key]

    # Read CSV
    df = pd.read_csv(filename)

    # Extract coordinates
    ra = df[' ra'].astype(float).to_numpy()
    dec = df[' dec'].astype(float).to_numpy()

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
    members = df[' mem_dsph'].astype(str).str.strip() == "1.00"

    # Extract member data
    r_proj = r_proj_all[members]
    v_los = df.loc[members, ' vlos'].astype(float).to_numpy()
    dv_los = df.loc[members, ' vlos_error'].astype(float).to_numpy()

    v_mean = np.mean(v_los)
    v_los_centered = v_los - v_mean

    # Coordinates for plotting
    ra_members = ra[members]
    dec_members = dec[members]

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
        'n_stars': len(r_proj)
    }

def load_mmfs_data(filename, galaxy_key):
    """
    Load MMFS/Magellan format data

    Expected columns: Target, RAh, RAm, RAs, DE_sign, DEd, DEm, DEs, 
                      VHel, e_VHel, PM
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

    # Membership filter (PM > 0.5 or use VHel_weighted if available)
    if 'PM' in df.columns:
        members = df['PM'] > 0.5
    else:
        # Alternative: use all stars (or implement custom filter)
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
        'n_stars': len(r_proj)
    }


def load_mock_data(csv_filename, v_sys_kms=None, filter_members=True):
    # Load CSV
    df = pd.read_csv(csv_filename)
    
    print(f" Total stars in catalog: {len(df)}")
    
    # Extract projected radii
    r_proj = df['r_proj_kpc'].astype(float).to_numpy()
    x = df['x_kpc'].to_numpy()
    y = df['y_kpc'].to_numpy()
    z = df['z_kpc'].to_numpy()
    positions = np.vstack([x, y, z])
    
    # Extract velocities (with observational errors)
    v_los = df['v_los_obs_kms'].astype(float).to_numpy()
    dv_los = df['dv_los_kms'].astype(float).to_numpy()
    
    # Calculate systemic velocity
    if v_sys_kms is None:
        v_mean = np.mean(v_los)
    else:
        v_mean = v_sys_kms
    
    # Center velocities on systemic velocity
    v_los_centered = v_los - v_mean
    
    # Extract metallicities (with observational errors)
    feh = df['feh_obs'].astype(float).to_numpy()
    dfeh = df['dfeh'].astype(float).to_numpy()
    
    # Extract other useful data
    is_binary = df['is_binary'].astype(float).to_numpy()
    population = df['population'].astype(float).to_numpy()
    
    return {
        'r_proj': r_proj,
        'v_los': v_los,
        'v_los_centered': v_los_centered,
        'dv_los': dv_los,
        'v_mean': v_mean,
        'feh': feh,
        'dfeh': dfeh,
        'is_binary': is_binary,
        'population': population,
        'n_stars': len(r_proj),
        'positions': positions
    }






# ============================================================
# ANALYSIS PIPELINE
# ============================================================

def analyze_galaxy(data_file, galaxy_key, data_format='keck', 
                   plot=True, compute_jfactor=True):

    print(f"\n{'='*60}")
    print(f"  JEANS ANALYSIS: {GALAXY_CONFIG[galaxy_key]['name']}")
    print(f"{'='*60}\n")

    # Load data
    print(f" Loading data from {data_file}...")
    config = GALAXY_CONFIG[galaxy_key]
    if data_format == 'keck':
        data = load_keck_data(data_file, galaxy_key)
        if plot:
            plot_stellar_distribution(data, GALAXY_CONFIG[galaxy_key])
    elif data_format == 'mmfs':
        data = load_mmfs_data(data_file, galaxy_key)
        if plot:
            plot_stellar_distribution(data, GALAXY_CONFIG[galaxy_key])
    elif data_format == 'mock':
        data = load_mock_data(data_file)
        if plot:
            plot_stellar_positions_2d(data['positions'], sample_size=data['n_stars'],r_pl=config['plummer_radius_kpc'],
                save_path=None)
    else:
        raise ValueError(f"Unknown data format: {data_format}")

    print(f"  Loaded {data['n_stars']} member stars")
    print(f"  r_proj range: {data['r_proj'].min():.3f} - {data['r_proj'].max():.3f} kpc")
    print(f"  v_los Druchschnitt {data['v_mean']:.1f}  km/s")
    print(f"  v_los range: {data['v_los_centered'].min():.2f} - {data['v_los_centered'].max():.2f} km/s")

    # Estimate Plummer radius
    r_pl_median = np.median(data['r_proj'])*0.7463
    print(f"  Plummer radius (median): {r_pl_median:.3f} kpc")

    

    # Fit dark matter profile
    print(f"\n🔬 Fitting gNFW profile...")
    print(f"  Bounds: ρ₀ = [{config['bounds'][0][0]:.0e}, {config['bounds'][0][1]:.0e}] M☉/kpc³")
    print(f"          rs = [{config['bounds'][1][0]:.2f}, {config['bounds'][1][1]:.2f}] kpc")
    print(f"          γ = [{config['bounds'][2][0]:.2f}, {config['bounds'][2][1]:.2f}]")

    start = time.perf_counter()
    res = fit_dark_matter(
        data['r_proj'], data['v_los_centered'], config['plummer_radius_kpc'], config['bounds'],
        data['r_proj'].min(), data['r_proj'].max(), delta_v= data['dv_los'],
        max_runtime=300, maxiter=30, popsize=5, seed=42
    )
    end = time.perf_counter()

    print(f" Fit completed in {end - start:.2f} seconds")
    print(f"  Success: {res.success}")

    # Extract parameters
    rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)

    print(f" \n FIT RESULTS:")
    print(f"  ρ₀ = {rho0_fit:.2e} M☉/kpc³")
    print(f"  rs = {rs_fit:.3f} kpc")
    print(f"  γ = {gamma_fit:.3f}")

    # Compute likelihood
    sigma_fit = sigma_los_vectorized(data['r_proj'], rho0_fit, rs_fit, gamma_fit, config['plummer_radius_kpc'])
    ll_fit = logL_single_star_numba(data['r_proj'], data['v_los_centered'], config['plummer_radius_kpc'], sigma_fit, data['dv_los'])
    print(f"  Log-Likelihood: {ll_fit:.2f}")

    # Plot results
    if plot:
        plot_fit_results(data, res, config['plummer_radius_kpc'], config)

    # J-factor calculation
    j_result = None
    if compute_jfactor:
        print(f"\n Computing J-factor...")
        j_result = compute_j_factor_angular(
            r_3d_max=25*config['plummer_radius_kpc'],
            rho_0=rho0_fit,
            r_s=rs_fit,
            gamma=gamma_fit,
            alpha_max=config['alpha_max'],
            distance_kpc=config['distance_kpc'],
            N_R=500,
            N_s=500,
            integration_method='fixed'
        )

        print(f"  log₁₀(J) = {j_result['log10_J']:.2f}")
        print(f"  J = {j_result['J_factor']:.2e} GeV²/cm⁵")
        print(f"  Integration angle: {j_result['alpha_max']:.2f}°")

    # Return results
    return {
        'galaxy': config['name'],
        'n_stars': data['n_stars'],
        'rho0': rho0_fit,
        'rs': rs_fit,
        'gamma': gamma_fit,
        'r_pl': config['plummer_radius_kpc'],
        'r_pl_median': r_pl_median,
        'log_likelihood': ll_fit,
        'fit_success': res.success,
        'j_factor': j_result,
        'distance_kpc': config['distance_kpc']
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
    plt.scatter(delta_ra_kpc, delta_dec_kpc, s=3, alpha=0.7, color='purple')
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

    rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)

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
    
    nbins = max(int(np.sqrt(len(data['r_proj']))/2), 5)  # Auto Bin-Anzahl
    r_obs, sigma_obs, sigma_intr, sigma_err, count = calculate_sigma_los_radial(data['r_proj'], data['v_los_centered'], vlos_err=data['dv_los'], nbins=nbins)
    r_smooth = np.logspace(np.log10(r_pl*0.01), np.log10(r_pl*15), 200)
    sigma_fit_smooth = sigma_los_vectorized(r_smooth, rho0_fit, rs_fit, gamma_fit, r_pl, a=32)
    #sigma_true_smooth = sigma_los_vectorized(r_smooth, rho0_true, rs_true, gamma_true, r_pl, a=32)

    fig, ax = plt.subplots(figsize=(10, 7))
    #ax.plot(r_smooth, sigma_true_smooth, 'b--', linewidth=2.5, label=f'True: ρ₀={rho0_true:.2e}, r_s={rs_true:.2f}, γ={gamma_true:.2f}', alpha=0.6)

    ax.plot(r_smooth, sigma_fit_smooth, 'r-', linewidth=2.5, label=f'Fit: ρ₀={rho0_fit:.2e}, r_s={rs_fit:.2f}, γ={gamma_fit:.2f}')

    ax.errorbar(r_obs, sigma_obs, yerr=sigma_err, fmt='o', color='darkblue', markersize=7, capsize=5, capthick=2, label='Beobachtet (roh)', alpha=0.8, elinewidth=2)

    if np.any(np.abs(sigma_obs - sigma_intr) > 0.01):  # nur wenn unterschiedlich
        ax.errorbar(r_obs, sigma_intr, yerr=sigma_err, fmt='s', color='darkgreen', markersize=6, capsize=4, capthick=1.5, label='Intrinsic (Messfehler korr.)', alpha=0.6, elinewidth=1.5)

    if len(data['r_proj']) < 10000:
        ax.scatter(data['r_proj'], np.abs(data['v_los_centered']), alpha=0.2, s=15, color='gray', label='Einzelne Sterne')

    ax.set_xlabel('Projected Radius $r$ [kpc]', fontsize=13)
    ax.set_ylabel('Line-of-sight dispersion $\\sigma_{los}$ [km/s]', fontsize=13)
    ax.set_xscale('log')
    ax.set_yscale('linear')
    ax.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    ax.legend(fontsize=10, loc='best')
    title_str = 'Velocity Dispersion Profile '
    ax.set_title(title_str, fontsize=12)
    plt.tight_layout()
    plt.show
    


# ============================================================
# BATCH ANALYSIS FOR MULTIPLE GALAXIES
# ============================================================

def batch_analyze(galaxy_files_dict):

    results = []

    for galaxy_key, (data_file, data_format) in galaxy_files_dict.items():
        try:
            result = analyze_galaxy(data_file, galaxy_key, data_format, 
                                   plot=True, compute_jfactor=True)
            results.append(result)
        except Exception as e:
            print(f"\n Error analyzing {galaxy_key}: {e}")
            continue

    # Create summary DataFrame
    df_results = pd.DataFrame(results)
    df_results['log10_J'] = df_results['j_factor'].apply(lambda x: x['log10_J'] if x else np.nan)

    print(f"\n{'='*60}")
    print("  BATCH ANALYSIS SUMMARY")
    print(f"{'='*60}\n")
    print(df_results[['galaxy', 'n_stars', 'rho0', 'rs', 'gamma', 'log10_J']].to_string(index=False))

    return df_results

# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":

    files = {
        'ursa_minor': ('table_keck_v2.csv', 'keck'),
        'carina': ('MMFS_Spectroscopy_Carina.csv', 'mmfs'),
        'fornax': ('MMFS_Spectroscopy_Fornax.csv', 'mmfs'),
        'sculptor': ('MMFS_Spectroscopy_Sculptor.csv', 'mmfs'),
        'sextans': ('MMFS_Spectroscopy_Sextans.csv', 'mmfs'),
        'draco': ('Draco_Walker2023_MMFS_Format.csv', 'mmfs')
        #,'ursa_minor_mock': ('mock_ursa_minor_complete.csv', 'mock')
    }

    results = batch_analyze(files)
    results.to_csv('jeans_analysis_results_batch.csv', index=False)
    print("\n✓ Results saved to jeans_analysis_results_batch.csv")

    

    # Example 1: Analyze single galaxy (Ursa Minor with Keck data)
    #result_umi = analyze_galaxy(
   #     data_file="table_keck_v2.csv",
   #     galaxy_key="ursa_minor",
   #     data_format="keck",
   #     plot=True,
   #     compute_jfactor=True
   # )
   # result_umi = analyze_galaxy(
   #     data_file="MMFS_Spectroscopy_Carina.csv",
   #     galaxy_key="carina",
   #     data_format="mmfs",
   #     plot=True,
   #     compute_jfactor=True
   # )
   # result_umi = analyze_galaxy(
   #     data_file="MMFS_Spectroscopy_Fornax.csv",
   #     galaxy_key="fornax",
   #     data_format="mmfs",
   #     plot=True,
   #     compute_jfactor=True
   # )
   # result_umi = analyze_galaxy(
   #     data_file="MMFS_Spectroscopy_Sculptor.csv",
   #     galaxy_key="sculptor",
   #     data_format="mmfs",
   #     plot=True,
   #     compute_jfactor=True
   # )
   # result_umi = analyze_galaxy(
   #     data_file="MMFS_Spectroscopy_Sextans.csv",
   #     galaxy_key="sextans",
   #     data_format="mmfs",
   #     plot=True,
   #     compute_jfactor=True
   # )
   # result_umi = analyze_galaxy(
   #     data_file="Draco_Walker2023_MMFS_Format.csv",
   #     galaxy_key="draco",
   #     data_format="mmfs",
   #     plot=True,
   #     compute_jfactor=True
   # )

    def close_logger_handlers():
        logger = logging.getLogger()
        handlers = logger.handlers[:]
        for handler in handlers:
            handler.close()
            logger.removeHandler(handler)
    close_logger_handlers()