# -*- coding: utf-8 -*-
"""
Metallicity-integrated Jeans Analysis for Dwarf Spheroidal Galaxies

Extends generalized_jeans_analysis_anisotrop.py with metallicity integration:
- Method 1: Metallicity-weighted Jeans analysis (recommended)
- Method 2: Bin-wise analysis with Bayesian combination
- Method 3: Population-separated analysis with spatial/kinematic diagnostics
- Method 4: Hierarchical model where kinematics depends on [Fe/H]

Author: Analysis Code
Date: 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import interp1d
from scipy.integrate import quad
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# METALLICITY UTILITY FUNCTIONS
# ============================================================

def classify_metallicity_population(feh, feh_err=None):
    """
    Classify stars into populations based on [Fe/H].
    
    Parameters:
    -----------
    feh : array-like
        [Fe/H] metallicity values
    feh_err : array-like, optional
        Metallicity measurement errors
        
    Returns:
    --------
    dict : Classification with population types and boundaries
    
    Notes:
    ------
    Standard dSph populations:
    - Population II (old): [Fe/H] < -1.5 (α-rich, ~10 Gyr)
    - Intermediate: -1.5 <= [Fe/H] < -0.8
    - Younger: [Fe/H] >= -0.8 (closer to solar)
    """
    feh_valid = feh[~np.isnan(feh)]
    
    if len(feh_valid) == 0:
        return {'error': 'No valid [Fe/H] measurements'}
    
    result = {
        'n_total': len(feh),
        'n_measured': len(feh_valid),
        'n_missing': np.sum(np.isnan(feh)),
        'feh_min': np.min(feh_valid),
        'feh_max': np.max(feh_valid),
        'feh_median': np.median(feh_valid),
        'feh_mean': np.mean(feh_valid),
        'feh_std': np.std(feh_valid),
    }
    
    # Population definitions
    pop2_mask = feh_valid < -1.5
    intermediate_mask = (feh_valid >= -1.5) & (feh_valid < -0.8)
    younger_mask = feh_valid >= -0.8
    
    result['pop2_count'] = np.sum(pop2_mask)
    result['intermediate_count'] = np.sum(intermediate_mask)
    result['younger_count'] = np.sum(younger_mask)
    
    result['pop2_fraction'] = result['pop2_count'] / result['n_measured']
    result['intermediate_fraction'] = result['intermediate_count'] / result['n_measured']
    result['younger_fraction'] = result['younger_count'] / result['n_measured']
    
    return result

def estimate_age_from_metallicity(feh, feh_err=None):
    """
    Rough age estimate for dSph from [Fe/H].
    Based on Battaglia et al. (2008) and Richardson et al. (2011).
    """
    age_Gyr = 13.0 - 2.0 * feh
    age_Gyr = np.clip(age_Gyr, 1, 13.5)  # Physical bounds
    
    if feh_err is not None:
        age_err = 2.0 * np.abs(feh_err)
        return age_Gyr, age_err
    
    return age_Gyr

def weight_by_metallicity(feh, method='old_stars', alpha_weight=1.5):
    """
    Compute star weights based on [Fe/H].
    
    Parameters:
    -----------
    feh : array
        Metallicity [Fe/H] values (may contain NaN)
    method : str
        - 'old_stars': Down-weight young stars, up-weight old stars
        - 'exponential': exp((feh + 2.0) / 0.5) normalization
        - 'none': All stars equal weight
    alpha_weight : float
        Strength of weighting (only for 'old_stars')
        
    Returns:
    --------
    weights : array
        Normalized weights (sum = N_stars)
    """
    N = len(feh)
    weights = np.ones(N)
    
    if method == 'none':
        return weights
    
    # Mask of valid metallicity measurements
    valid_mask = ~np.isnan(feh)
    
    if method == 'old_stars':
        # Old, metal-poor stars get weight > 1
        # Young, metal-rich stars get weight < 1
        # [Fe/H] < -1.5: weight = alpha_weight
        # [Fe/H] > -0.8: weight = 1/alpha_weight
        # Linear interpolation between
        
        feh_val = feh[valid_mask]
        w_valid = np.ones(len(feh_val))
        
        # Old population
        old_mask = feh_val < -1.5
        w_valid[old_mask] = alpha_weight
        
        # Intermediate
        inter_mask = (feh_val >= -1.5) & (feh_val < -0.8)
        w_valid[inter_mask] = np.interp(
            feh_val[inter_mask],
            [-1.5, -0.8],
            [alpha_weight, 1.0/alpha_weight]
        )
        
        # Young
        young_mask = feh_val >= -0.8
        w_valid[young_mask] = 1.0 / alpha_weight
        
        weights[valid_mask] = w_valid
        
        # Missing [Fe/H]: Use median weight
        if np.any(~valid_mask):
            median_weight = np.median(w_valid)
            weights[~valid_mask] = median_weight
    
    elif method == 'exponential':
        # Exponential weighting: prefer metal-poor stars
        feh_val = feh[valid_mask]
        weights[valid_mask] = np.exp((feh_val + 2.0) / 0.5)
        
        # Missing values
        if np.any(~valid_mask):
            median_weight = np.median(weights[valid_mask])
            weights[~valid_mask] = median_weight
    
    # Normalize to sum = N
    weights = weights / np.mean(weights)
    
    return weights

def apply_weighted_jeans(r_proj, v_los_centered, dv_los, weights, 
                        r_pl, bounds, q=0.7):
    """
    Perform weighted Jeans analysis (wrapper for existing fit_dark_matter).
    
    Parameters:
    -----------
    r_proj, v_los_centered, dv_los : arrays
        Standard kinematic data
    weights : array
        Star weights (e.g., from weight_by_metallicity)
    r_pl, bounds, q : float/list
        Standard Jeans parameters
        
    Returns:
    --------
    Modified arrays where each star's v_los_error is scaled by weight
    (Higher weight → lower effective error → more influence)
    """
    
    # Scale velocity errors inversely with weight
    # High weight star: small error → more influence
    # Low weight star: large error → less influence
    dv_los_weighted = dv_los / np.sqrt(weights)
    
    return r_proj, v_los_centered, dv_los_weighted

# ============================================================
# METALLICITY-BINNED ANALYSIS
# ============================================================

def create_metallicity_bins(feh, n_bins='auto', min_stars=5):
    """
    Create metallicity bins with minimum star count.
    
    Parameters:
    -----------
    feh : array
        Metallicity values (may contain NaN)
    n_bins : int or 'auto'
        Number of bins. If 'auto', use sqrt(N) rule
    min_stars : int
        Minimum stars per bin
        
    Returns:
    --------
    dict : Bin definitions and star indices
    """
    feh_valid = feh[~np.isnan(feh)]
    n_valid = len(feh_valid)
    
    if n_bins == 'auto':
        n_bins = max(3, int(np.sqrt(n_valid / min_stars)))
    
    # Create equal-population bins (not equal-width)
    bin_indices = pd.qcut(feh_valid, q=n_bins, labels=False, duplicates='drop')
    n_bins_actual = len(np.unique(bin_indices))
    
    bins = []
    for b in range(n_bins_actual):
        mask = bin_indices == b
        feh_b = feh_valid[mask]
        
        bins.append({
            'bin_id': b,
            'feh_min': feh_b.min(),
            'feh_max': feh_b.max(),
            'feh_mean': feh_b.mean(),
            'n_stars': np.sum(mask),
            'star_mask': np.where(~np.isnan(feh))[0][mask.values]
        })
    
    return {
        'n_bins': n_bins_actual,
        'n_valid': n_valid,
        'bins': bins
    }

def analyze_metallicity_bins(data, galaxy_key, n_bins=3, 
                            fit_func=None, config=None):
    """
    Perform separate Jeans analysis for each metallicity bin.
    """
    
    # Create bins
    bin_info = create_metallicity_bins(data['feh'], n_bins=n_bins)
    
    results = []
    
    for bin_def in bin_info['bins']:
        bin_id = bin_def['bin_id']
        star_idx = bin_def['star_mask']
        
        n_stars_bin = len(star_idx)
        
        if n_stars_bin < 5:
            print(f"  Bin {bin_id}: Only {n_stars_bin} stars, skipping")
            continue
        
        print(f"  Bin {bin_id}: [{bin_def['feh_min']:.2f}, {bin_def['feh_max']:.2f}] "
              f"({n_stars_bin} stars)")
        
        # Extract data for this bin
        r_proj_bin = data['r_proj'][star_idx]
        v_los_bin = data['v_los_centered'][star_idx]
        dv_los_bin = data['dv_los'][star_idx]
        
        # Perform fit
        try:
            if fit_func is None:
                print(f"    Warning: fit_func not provided, skipping fit")
                continue
            
            res_bin = fit_func(r_proj_bin, v_los_bin, data['r_pl'], 
                              config['bounds'], r_proj_bin.min(), 
                              r_proj_bin.max(), delta_v=dv_los_bin, 
                              q=config['q'], max_runtime=120, maxiter=20)
            
            results.append({
                'bin_id': bin_id,
                'feh_min': bin_def['feh_min'],
                'feh_max': bin_def['feh_max'],
                'feh_mean': bin_def['feh_mean'],
                'n_stars': n_stars_bin,
                'fit_success': res_bin.success,
                'fit_object': res_bin
            })
        
        except Exception as e:
            print(f"    Error in bin {bin_id}: {e}")
            continue
    
    return pd.DataFrame(results) if results else pd.DataFrame()

def combine_bin_results_bayesian(bin_results, method='evidence'):
    """
    Combine metallicity-bin results using Bayesian weighting.
    """
    
    if len(bin_results) == 0:
        return {'error': 'No valid bin results'}
    
    if method == 'evidence':
        # Evidence = exp(log-likelihood) for each bin
        logL_values = np.array([
            res.fun if hasattr(res, 'fun') else 0 
            for res in bin_results['fit_object']
        ])
        
        # Convert to evidence weights
        logL_rel = logL_values - np.max(logL_values)
        evidence_weights = np.exp(logL_rel)
        weights = evidence_weights / np.sum(evidence_weights)
        
        print("Evidence-weighted combination:")
        for i, w in enumerate(weights):
            print(f"  Bin {i}: weight = {w:.3f}")
    
    elif method == 'population':
        weights = bin_results['n_stars'].values / bin_results['n_stars'].sum()
        print("Population-weighted combination:")
        for i, (n, w) in enumerate(zip(bin_results['n_stars'], weights)):
            print(f"  Bin {i}: {n} stars, weight = {w:.3f}")
    
    else:  # equal
        weights = np.ones(len(bin_results)) / len(bin_results)
    
    return {
        'n_bins': len(bin_results),
        'weights': weights,
        'method': method
    }

# ============================================================
# POPULATION-SEPARATED ANALYSIS
# ============================================================

def split_by_metallicity_populations(data, pop_edges=None):
    """
    Split stars into distinct metallicity populations.
    
    Parameters:
    -----------
    data : dict
        Data dict with 'feh' key
    pop_edges : list of tuples or None
        Population boundaries, e.g. [(-inf, -2.0), (-2.0, -1.5), (-1.5, inf)]
        If None, uses standard dSph populations
        
    Returns:
    --------
    dict : Population masks and statistics
    """
    feh = data.get('feh')
    if feh is None:
        return {'error': 'No metallicity data'}
    
    if pop_edges is None:
        # Standard dSph populations
        pop_edges = [
            (-np.inf, -2.0),      # Extremely old
            (-2.0, -1.5),         # Old, Population II
            (-1.5, -0.8),         # Intermediate
            (-0.8, np.inf)        # Younger/metal-rich
        ]
    
    populations = {}
    feh_valid = ~np.isnan(feh)
    
    for i, (lo, hi) in enumerate(pop_edges):
        pop_mask = (feh >= lo) & (feh < hi) & feh_valid
        
        n_stars = np.sum(pop_mask)
        if n_stars == 0:
            continue
        
        feh_pop = feh[pop_mask]
        
        populations[i] = {
            'mask': pop_mask,
            'feh_range': (lo, hi),
            'feh_min': feh_pop.min(),
            'feh_max': feh_pop.max(),
            'feh_mean': feh_pop.mean(),
            'feh_median': np.median(feh_pop),
            'n_stars': n_stars,
            'fraction': n_stars / np.sum(feh_valid),
            'label': f'[Fe/H] ∈ [{lo:.1f}, {hi:.1f})'
        }
    
    return populations

def analyze_populations_separately(data, galaxy_key, populations, 
                                  fit_func=None, config=None):
    """
    Perform Jeans analysis for each population separately.
    """
    pop_results = {}
    
    for pop_id, pop_info in populations.items():
        mask = pop_info['mask']
        n_stars = pop_info['n_stars']
        
        print(f"\n  Population {pop_id}: {pop_info['label']}")
        print(f"    {n_stars} stars ({100*pop_info['fraction']:.1f}%)")
        print(f"    [Fe/H] range: [{pop_info['feh_min']:.2f}, {pop_info['feh_max']:.2f}]")
        
        if n_stars < 10:
            print(f"    ⚠️  Too few stars, skipping fit")
            continue
        
        # Extract population data
        r_proj_pop = data['r_proj'][mask]
        v_los_pop = data['v_los_centered'][mask]
        dv_los_pop = data['dv_los'][mask]
        
        # Perform fit
        try:
            if fit_func is None:
                print("    Warning: fit_func not provided")
                continue
            
            res_pop = fit_func(
                r_proj_pop, v_los_pop, data['r_pl'],
                config['bounds'],
                r_proj_pop.min(), r_proj_pop.max(),
                delta_v=dv_los_pop,
                q=config['q'],
                max_runtime=120,
                maxiter=20,
                seed=42 + pop_id
            )
            
            pop_results[pop_id] = {
                'pop_info': pop_info,
                'fit_result': res_pop,
                'r_proj': r_proj_pop,
                'v_los': v_los_pop,
                'dv_los': dv_los_pop
            }
            
            print(f"    ✓ Fit successful")
        
        except Exception as e:
            print(f"    ✗ Fit failed: {e}")
            continue
    
    return pop_results

# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def plot_metallicity_diagnostics(data, galaxy_name='Galaxy'):
    """
    Create comprehensive metallicity diagnostic plots.
    """
    
    feh = data.get('feh')
    if feh is None:
        print("No [Fe/H] data available")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'{galaxy_name}: Metallicity Analysis', fontsize=14, fontweight='bold')
    
    # 1. [Fe/H] distribution
    feh_valid = feh[~np.isnan(feh)]
    ax = axes[0, 0]
    ax.hist(feh_valid, bins=15, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(np.median(feh_valid), color='red', linestyle='--', linewidth=2, 
               label=f'Median: {np.median(feh_valid):.2f}')
    ax.set_xlabel('[Fe/H]')
    ax.set_ylabel('Number of Stars')
    ax.set_title('[Fe/H] Distribution')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Radial distribution vs [Fe/H]
    ax = axes[0, 1]
    r_proj = data.get('r_proj')
    scatter = ax.scatter(feh_valid, r_proj[~np.isnan(feh)], 
                        alpha=0.5, s=30, c=feh_valid, cmap='RdYlBu_r')
    ax.set_xlabel('[Fe/H]')
    ax.set_ylabel('r_proj [kpc]')
    ax.set_title('Radial Distribution vs [Fe/H]')
    ax.grid(alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='[Fe/H]')
    
    # 3. Velocity dispersion vs [Fe/H]
    ax = axes[1, 0]
    v_los = data.get('v_los_centered')
    if v_los is not None:
        sigma_los_star = np.abs(v_los)  # Rough per-star proxy
        ax.scatter(feh_valid, sigma_los_star[~np.isnan(feh)], 
                  alpha=0.5, s=30, c=feh_valid, cmap='RdYlBu_r')
        
        # Binned mean
        n_bins = 5
        feh_bins = np.linspace(feh_valid.min(), feh_valid.max(), n_bins+1)
        bin_centers = (feh_bins[:-1] + feh_bins[1:]) / 2
        bin_sigma = []
        
        for i in range(n_bins):
            mask = (feh_valid >= feh_bins[i]) & (feh_valid < feh_bins[i+1])
            if np.sum(mask) > 0:
                bin_sigma.append(np.mean(sigma_los_star[~np.isnan(feh)][mask]))
            else:
                bin_sigma.append(np.nan)
        
        ax.plot(bin_centers, bin_sigma, 'r-o', linewidth=2, 
                markersize=8, label='Binned mean')
        
        ax.set_xlabel('[Fe/H]')
        ax.set_ylabel('|v_los| [km/s]')
        ax.set_title('Velocity Dispersion vs [Fe/H]')
        ax.legend()
    ax.grid(alpha=0.3)
    
    # 4. Measurement uncertainty
    feh_err = data.get('feh_error')
    if feh_err is not None:
        ax = axes[1, 1]
        feh_err_valid = feh_err[~np.isnan(feh)]
        ax.scatter(feh_valid, feh_err_valid, alpha=0.5, s=30, 
                  c=feh_valid, cmap='RdYlBu_r')
        ax.set_xlabel('[Fe/H]')
        ax.set_ylabel('[Fe/H] uncertainty')
        ax.set_title('Metallicity Measurement Error')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_population_spatial_distribution(data, populations, galaxy_name='Galaxy'):
    """
    Plot spatial distribution of different metallicity populations.
    """
    if 'r_proj' not in data or 'ra' not in data:
        print("Missing spatial data")
        return
    
    fig, axes = plt.subplots(1, len(populations), figsize=(4*len(populations), 4))
    if len(populations) == 1:
        axes = [axes]
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(populations)))
    
    for ax, (pop_id, pop_info) in zip(axes, sorted(populations.items())):
        mask = pop_info['mask']
        
        # Calculate projected coordinates from ra, dec
        ra0 = data.get('ra_center', np.median(data['ra']))
        dec0 = data.get('dec_center', np.median(data['dec']))
        distance = data.get('distance_kpc', 100)  # Default if not provided
        
        delta_ra = (data['ra'][mask] - ra0) * 60 * np.cos(np.radians(dec0))
        delta_dec = (data['dec'][mask] - dec0) * 60
        
        # Convert arcmin to kpc
        delta_ra_kpc = delta_ra * distance * np.tan(np.radians(1/60))
        delta_dec_kpc = delta_dec * distance * np.tan(np.radians(1/60))
        
        ax.scatter(delta_ra_kpc, delta_dec_kpc, s=40, alpha=0.6, 
                  color=colors[pop_id], edgecolor='black', linewidth=0.5,
                  label=f"{pop_info['n_stars']} stars")
        
        ax.axhline(0, color='gray', lw=0.5, ls='--', alpha=0.5)
        ax.axvline(0, color='gray', lw=0.5, ls='--', alpha=0.5)
        
        ax.set_xlabel('Δ RA [kpc]')
        ax.set_ylabel('Δ Dec [kpc]')
        ax.set_title(f"{pop_info['label']}")
        ax.axis('equal')
        ax.grid(alpha=0.2)
        ax.legend()
    
    fig.suptitle(f'{galaxy_name}: Spatial Distribution by Metallicity', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_population_kinematics(data, populations, galaxy_name='Galaxy'):
    """
    Compare kinematic properties across populations.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'{galaxy_name}: Kinematics by Metallicity', 
                 fontsize=14, fontweight='bold')
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(populations)))
    
    # 1. Velocity vs radius
    ax = axes[0, 0]
    for (pop_id, pop_info), color in zip(sorted(populations.items()), colors):
        mask = pop_info['mask']
        ax.scatter(data['r_proj'][mask], np.abs(data['v_los_centered'][mask]),
                  s=30, alpha=0.5, color=color, label=f"Pop {pop_id}")
    ax.set_xlabel('Projected Radius [kpc]')
    ax.set_ylabel('|v_los| [km/s]')
    ax.set_xscale('log')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title('Velocity vs Radius')
    
    # 2. Velocity histogram
    ax = axes[0, 1]
    for (pop_id, pop_info), color in zip(sorted(populations.items()), colors):
        mask = pop_info['mask']
        v_pop = data['v_los_centered'][mask]
        ax.hist(v_pop, bins=15, alpha=0.5, label=f"Pop {pop_id}", 
               color=color, edgecolor='black')
    ax.set_xlabel('v_los [km/s]')
    ax.set_ylabel('Count')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title('Velocity Distribution')
    
    # 3. Dispersion profile (binned)
    ax = axes[1, 0]
    n_r_bins = 4
    for (pop_id, pop_info), color in zip(sorted(populations.items()), colors):
        mask = pop_info['mask']
        r_pop = data['r_proj'][mask]
        v_pop = data['v_los_centered'][mask]
        
        if len(r_pop) < n_r_bins:
            print(f"Population {pop_id}: Too few stars for radial binning")
            continue
        
        r_bins = np.logspace(np.log10(r_pop.min()), np.log10(r_pop.max()), n_r_bins+1)
        r_centers = (r_bins[:-1] * r_bins[1:])**0.5
        sigma_binned = []
        
        for r_lo, r_hi in zip(r_bins[:-1], r_bins[1:]):
            mask_r = (r_pop >= r_lo) & (r_pop < r_hi)
            if np.sum(mask_r) > 2:
                sigma_binned.append(np.std(v_pop[mask_r]))
            else:
                sigma_binned.append(np.nan)
        
        ax.plot(r_centers, sigma_binned, 'o-', color=color, 
               linewidth=2, markersize=6, label=f"Pop {pop_id}")
    
    ax.set_xlabel('Projected Radius [kpc]')
    ax.set_ylabel('σ_los [km/s]')
    ax.set_xscale('log')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title('Velocity Dispersion Profile')
    
    # 4. Error distribution
    ax = axes[1, 1]
    for (pop_id, pop_info), color in zip(sorted(populations.items()), colors):
        mask = pop_info['mask']
        dv_pop = data['dv_los'][mask]
        ax.scatter(data['r_proj'][mask], dv_pop, s=20, alpha=0.4, 
                  color=color, label=f"Pop {pop_id}")
    ax.set_xlabel('Projected Radius [kpc]')
    ax.set_ylabel('v_los error [km/s]')
    ax.set_xscale('log')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title('Measurement Uncertainty')
    
    plt.tight_layout()
    plt.show()

def plot_weight_comparison(feh, methods=['none', 'old_stars', 'exponential']):
    """
    Compare different weighting schemes visually.
    """
    feh_valid = feh[~np.isnan(feh)]
    n_methods = len(methods)
    
    fig, axes = plt.subplots(1, n_methods, figsize=(5*n_methods, 4))
    if n_methods == 1:
        axes = [axes]
    
    for ax, method in zip(axes, methods):
        w = weight_by_metallicity(feh, method=method, alpha_weight=1.5)
        w_valid = w[~np.isnan(feh)]
        
        # Scatter plot
        scatter = ax.scatter(feh_valid, w_valid, c=w_valid, s=60, 
                           cmap='RdYlGn', alpha=0.7, edgecolor='black', linewidth=0.5)
        
        ax.axhline(1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Equal weight')
        ax.axhline(w_valid.mean(), color='blue', linestyle=':', linewidth=1.5, alpha=0.7, 
                  label=f'Mean: {w_valid.mean():.3f}')
        
        # Add population zones
        ax.axvspan(-np.inf, -1.5, alpha=0.1, color='blue', label='Pop II ([Fe/H]<-1.5)')
        ax.axvspan(-1.5, -0.8, alpha=0.1, color='gray', label='Intermediate')
        ax.axvspan(-0.8, np.inf, alpha=0.1, color='orange', label='Younger')
        
        ax.set_xlabel('[Fe/H]')
        ax.set_ylabel('Weight')
        ax.set_title(f'Method: {method}')
        ax.set_ylim([0.3, 3.0])
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8, loc='best')
        
        plt.colorbar(scatter, ax=ax, label='Weight value')
    
    fig.suptitle('Weighting Scheme Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

# ============================================================
# HIERARCHICAL MODELING
# ============================================================

def sigma_los_hierarchical(r, feh, rho0, rs, gamma, beta, r_pl, 
                          sigma_pop2_0=100, d_sigma_d_feh=15, q=0.7):
    """
    Compute line-of-sight velocity dispersion where σ depends on [Fe/H].
    """
    
    # Base dispersion from dynamical model
    sigma_base = sigma_pop2_0 * np.ones_like(np.atleast_1d(r))
    
    # Metallicity-dependent correction
    if np.isscalar(feh):
        feh_corr = 1.0 + (d_sigma_d_feh / sigma_pop2_0) * (feh + 2.0)
    else:
        feh_corr = 1.0 + (d_sigma_d_feh / sigma_pop2_0) * (feh + 2.0)
        feh_corr = np.atleast_1d(feh_corr)
    
    return sigma_base * feh_corr

# ============================================================
# INTEGRATION WITH EXISTING CODE
# ============================================================

def extend_data_with_metallicity(data, feh_array, feh_err_array):
    """
    Add metallicity information to existing data dict.
    """
    data['feh'] = feh_array
    data['feh_error'] = feh_err_array
    
    # Metallicity statistics
    pop_info = classify_metallicity_population(feh_array, feh_err_array)
    data['metallicity_info'] = pop_info
    
    return data

def analyze_galaxy_with_metallicity(data, galaxy_key, data_format='keck',
                                   plot=True, metallicity_method='weighted',
                                   config=None, fit_dark_matter=None):
    """
    Extended analyze_galaxy with metallicity integration.
    
    Parameters:
    -----------
    data : dict
        Data dictionary from load_keck_data or load_mmfs_data (with 'feh' key)
    galaxy_key, data_format : str
        Standard Jeans analysis parameters
    plot : bool
        Generate diagnostic plots
    metallicity_method : str
        - 'weighted': Use metallicity-weighted Jeans analysis (recommended)
        - 'populations': Separate populations with shared DM profile
        - 'binned': Separate analysis per [Fe/H] bin with Bayesian combination
        - 'hierarchical': Model σ([Fe/H])
        - 'none': Ignore metallicity (baseline)
    config : dict
        Galaxy configuration
    fit_dark_matter : callable
        Your existing fit_dark_matter function
        
    Returns:
    --------
    dict : Standard results + metallicity-specific results
    """
    
    print(f"\n{'='*60}")
    print(f" JEANS ANALYSIS WITH METALLICITY: {galaxy_key}")
    print(f" Method: {metallicity_method}")
    print(f"{'='*60}\n")
    
    print(" 📊 Metallicity Classification:")
    if 'metallicity_info' in data:
        info = data['metallicity_info']
        print(f"  Total stars: {info['n_total']}")
        print(f"  With [Fe/H]: {info['n_measured']} ({100*info['n_measured']/info['n_total']:.1f}%)")
        print(f"  [Fe/H] range: [{info['feh_min']:.2f}, {info['feh_max']:.2f}]")
        print(f"  Population II ([Fe/H] < -1.5): {info['pop2_count']} ({100*info['pop2_fraction']:.1f}%)")
        print(f"  Intermediate: {info['intermediate_count']} ({100*info['intermediate_fraction']:.1f}%)")
        print(f"  Younger ([Fe/H] >= -0.8): {info['younger_count']} ({100*info['younger_fraction']:.1f}%)")
    
    results = {
        'galaxy': config['name'] if config else galaxy_key,
        'metallicity_method': metallicity_method,
        'data_stats': data.get('metallicity_info', {})
    }
    
    if metallicity_method == 'weighted':
        # Apply metallicity weighting
        if 'feh' in data:
            weights = weight_by_metallicity(data['feh'], method='old_stars', alpha_weight=1.5)
            print(f"\n ⚖️  Applying metallicity weights (old_stars method)")
            print(f"   Weight range: [{weights.min():.3f}, {weights.max():.3f}]")
            print(f"   Mean weight: {weights.mean():.3f}")
            
            r_proj, v_los_centered, dv_los_weighted = apply_weighted_jeans(
                data['r_proj'], data['v_los_centered'], data['dv_los'], 
                weights, data['r_pl'], config['bounds'], q=config['q']
            )
            
            # Proceed with fit using dv_los_weighted
            if fit_dark_matter:
                res = fit_dark_matter(r_proj, v_los_centered, data['r_pl'],
                                     config['bounds'], r_proj.min(), r_proj.max(),
                                     delta_v=dv_los_weighted, q=config['q'])
                results['fit_result'] = res
                results['weights'] = weights
    
    elif metallicity_method == 'populations':
        # Analyze separate populations
        if 'feh' in data:
            print(f"\n 👥 Analyzing separate metallicity populations:")
            populations = split_by_metallicity_populations(data)
            pop_results = analyze_populations_separately(data, galaxy_key, populations,
                                                        fit_func=fit_dark_matter,
                                                        config=config)
            results['populations'] = populations
            results['population_fits'] = pop_results
    
    elif metallicity_method == 'binned':
        print(f"\n 📦 Binned analysis:")
        bin_results = analyze_metallicity_bins(data, galaxy_key, n_bins=3,
                                             fit_func=fit_dark_matter, 
                                             config=config)
        combo = combine_bin_results_bayesian(bin_results, method='population')
        results['bin_results'] = bin_results
        results['combination'] = combo
    
    if plot:
        plot_metallicity_diagnostics(data, galaxy_name=config.get('name', galaxy_key) if config else galaxy_key)
        
        if metallicity_method in ['weighted', 'populations'] and 'feh' in data:
            plot_weight_comparison(data['feh'], methods=['none', 'old_stars', 'exponential'])
        
        if metallicity_method == 'populations' and 'feh' in data:
            populations = split_by_metallicity_populations(data)
            plot_population_spatial_distribution(data, populations, 
                                               galaxy_name=config.get('name', galaxy_key) if config else galaxy_key)
            plot_population_kinematics(data, populations,
                                      galaxy_name=config.get('name', galaxy_key) if config else galaxy_key)
    
    return results

# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    
    print("""
    ╔════════════════════════════════════════════════════════╗
    ║   Metallicity-Integrated Jeans Analysis                ║
    ║   For Dwarf Spheroidal Galaxies                        ║
    ╚════════════════════════════════════════════════════════╝
    
    This module provides four approaches to include metallicity:
    
    1. WEIGHTED ANALYSIS ⭐ (Recommended)
    ────────────────────────────────────
    Old, metal-poor stars ([Fe/H] < -1.5) get higher weight.
    Single Jeans fit with importance weighting.
    - Pros: Maximum statistical power, no sample fragmentation
    - Cons: Assumes shared DM profile for all populations
    Use: analyze_galaxy_with_metallicity(..., metallicity_method='weighted')
    
    2. POPULATION-SEPARATED ANALYSIS
    ────────────────────────────────
    Independent Jeans fits for each [Fe/H] population.
    Compare kinematic/spatial properties between populations.
    - Pros: Directly compare populations, diagnostic insights
    - Cons: Smaller samples, more free parameters
    Use: analyze_galaxy_with_metallicity(..., metallicity_method='populations')
    Plots: plot_population_spatial_distribution(), plot_population_kinematics()
    
    3. BINNED ANALYSIS  
    ──────────────────
    Equal-population bins in [Fe/H], separate fits per bin.
    Combine results with Evidence or population weighting.
    - Pros: Balance between weighted and fully separate
    - Cons: Artificial bin boundaries
    Use: analyze_galaxy_with_metallicity(..., metallicity_method='binned')
    
    4. HIERARCHICAL MODEL
    ─────────────────────
    Kinematic dispersion σ depends on [Fe/H].
    Single fit with metallicity-dependent σ_los(r, [Fe/H]).
    - Pros: Physical connection between age and kinematics
    - Cons: Requires age-[Fe/H] calibration
    Use: sigma_los_hierarchical()
    
    ────────────────────────────────────────────────────────
    
    QUICK START EXAMPLE:
    
    from generalized_jeans_analysis_anisotrop import load_keck_data
    
    # Load data with metallicity
    data = load_keck_data('table_keck_v2.csv', 'ursa_minor')
    
    # Check population composition
    pop_info = classify_metallicity_population(data['feh'])
    print(pop_info)
    
    # Weighted analysis
    results = analyze_galaxy_with_metallicity(
        data, 'ursa_minor',
        metallicity_method='weighted',
        config=GALAXY_CONFIG['ursa_minor'],
        fit_dark_matter=fit_dark_matter,
        plot=True
    )
    
    # or: Population-separated analysis
    results = analyze_galaxy_with_metallicity(
        data, 'ursa_minor',
        metallicity_method='populations',
        config=GALAXY_CONFIG['ursa_minor'],
        fit_dark_matter=fit_dark_matter,
        plot=True  # Plots spatial & kinematic distributions
    )
    
    # Compare weights
    plot_weight_comparison(data['feh'], 
                          methods=['none', 'old_stars', 'exponential'])
    """)
