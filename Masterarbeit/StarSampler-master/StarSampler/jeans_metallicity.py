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
from Jeans_Analyse_anisotrop import (
    to_physical_space, sigma_los_vectorized, calculate_sigma_los_radial
)

warnings.filterwarnings('ignore')


# ============================================================
# ADAPTIVE POPULATION FINDER
# ============================================================

class PopulationFinder:
    def __init__(self, feh_array, feh_err_array=None):
        self.feh_raw = np.asarray(feh_array)
        valid_mask = ~np.isnan(self.feh_raw)
        self.feh = self.feh_raw[valid_mask]
        if len(self.feh) == 0:
            raise ValueError("No valid [Fe/H] data!")
        self.n_stars = len(self.feh)
    
    def find_populations(self, n_populations=2, method='auto'):
        
        # Methode 1: Quantile (immer verfügbar)
        q_boundaries = np.percentile(self.feh, 
                                   np.linspace(100/(n_populations+1), 
                                              100*n_populations/(n_populations+1), 
                                              n_populations-1))
        
        # Methode 2: Histogram-Lücken (robuster)
        hist, bin_edges = np.histogram(self.feh, bins=min(20, self.n_stars//5))
        # Finde Täler zwischen Peaks
        valley_idx = np.where((hist[1:-1] < hist[:-2]) & (hist[1:-1] < hist[2:]))[0] + 1
        hist_boundaries = bin_edges[valley_idx][:n_populations-1]
        
        if len(hist_boundaries) == 0:
            hist_boundaries = q_boundaries
        
        # Konsensus
        boundaries = np.median([q_boundaries, hist_boundaries], axis=0).tolist()
        return boundaries
    
    def split_by_boundaries(self, boundaries):
        """Create population masks from boundaries"""
        boundaries = sorted(boundaries)
        populations = {}
        all_boundaries = [-np.inf] + boundaries + [np.inf]
        
        for pop_id in range(len(boundaries) + 1):
            lo = all_boundaries[pop_id]
            hi = all_boundaries[pop_id + 1]
            pop_mask = (self.feh >= lo) & (self.feh < hi)
            n_stars = np.sum(pop_mask)
            
            if n_stars == 0:
                continue
            
            feh_pop = self.feh[pop_mask]
            populations[pop_id] = {
                'mask': pop_mask,
                'boundaries': (lo, hi),
                'feh_min': float(np.min(feh_pop)),
                'feh_max': float(np.max(feh_pop)),
                'feh_mean': float(np.mean(feh_pop)),
                'feh_std': float(np.std(feh_pop)),
                'n_stars': int(n_stars),
                'fraction': float(n_stars / len(self.feh)),
                'label': f'Pop {pop_id}: [{lo:.2f}, {hi:.2f})'
            }
        
        return populations

# ============================================================
# METALLICITY UTILITY FUNCTIONS
# ============================================================

def classify_metallicity_population(feh, feh_err=None, mode='adaptive', adaptive=True, n_populations=2, print_stats = True):
    feh_valid = feh[~np.isnan(feh)]
    if len(feh_valid) == 0:
        return {'error': 'No valid [Fe/H] measurements'}

    result = {
        'n_total': len(feh), 'n_measured': len(feh_valid),
        'feh_min': np.min(feh_valid), 'feh_max': np.max(feh_valid),
        'feh_median': np.median(feh_valid), 'feh_mean': np.mean(feh_valid),
        'mode': mode, 'adaptive': adaptive
    }
    
    print(f"   [Fe/H] range: [{result['feh_min']:.2f}, {result['feh_max']:.2f}]")
    print(f"   Median [Fe/H]: {result['feh_median']:.2f}")
    
    # ADAPTIV IMMER VERSUCHEN
    if adaptive:
        print("   → Computing ADAPTIVE boundaries...")
        try:
            finder = PopulationFinder(feh, feh_err)
            adaptive_boundaries = finder.find_populations(n_populations=n_populations)
            populations = finder.split_by_boundaries(adaptive_boundaries)
            result['boundaries'] = {'type': 'adaptive', 'values': adaptive_boundaries}
            result['populations'] = populations
            bound_str = ", ".join(f"{b:.3f}" for b in adaptive_boundaries)
            if print_stats == True:
                print(f"✅ Adaptive boundaries: [{bound_str}]")
                print_population_statistics(populations, prefix="   ")
            
            return result
            
        except Exception as e:
            print(f"   ⚠️ Adaptive failed ({e}) → Skip fixed!")

    print("   → Using basic statistics (no populations)")
    result['boundaries'] = {'type': 'none'}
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

def weight_by_metallicity(feh, method='old_stars', alpha_weight=1.5, adaptive=False, n_populations=2):
    """
    Compute star weights based on [Fe/H] - JETZT AUCH ADAPTIV!
    
    Parameters
    ----------
    feh : array
        [Fe/H] values (may contain NaN)
    method : str
        'old_stars', 'exponential', 'none'
    alpha_weight : float
        Strength (1.2-2.0)
    adaptive : bool  ← NEU!
        True: Verwende PopulationFinder-Grenzen
        False: Feste Grenzen (-1.5/-0.8)
    n_populations : int
        Für adaptive=True (default=2)
    
    Returns
    -------
    weights : array
    boundaries : list  ← NEU!
        Gefundene Grenzen [z.B. -1.85]
    populations : dict
        Populations-Info
    """
    N = len(feh)
    weights = np.ones(N)
    
    if method == 'none':
        return weights, [-1.5], {}
    
    valid_mask = ~np.isnan(feh)
    feh_val = feh[valid_mask]
    
    boundaries = [-1.5, -0.8]  # Default feste Grenzen
    populations = {}
    
    if adaptive and np.sum(valid_mask) >= 10:
        print("⚙️ Computing ADAPTIVE boundaries for weighting...")
        try:
            finder = PopulationFinder(feh)
            boundaries = finder.find_populations(n_populations=n_populations)
            populations = finder.split_by_boundaries(boundaries)
            print(f"   Adaptive boundaries: {boundaries}")
        except:
            print("⚠️ Adaptive failed → Using fixed boundaries")
    
    if method == 'old_stars':
        w_valid = np.ones(len(feh_val))
        
        # ADAPTIV: Nutze gefundene Grenzen
        n_bounds = len(boundaries)
        all_bounds = [-np.inf] + boundaries + [np.inf]
        
        for i in range(len(all_bounds)):
            lo, hi = all_bounds[i], all_bounds[i+1]
            pop_mask = (feh_val >= lo) & (feh_val < hi)
            
            if i == 0:  # ÄLTESTE Population
                w_valid[pop_mask] = alpha_weight ** (1 + i)
            elif i == len(all_bounds) - 2:  # JÜNGSSTE
                w_valid[pop_mask] = 1.0 / alpha_weight ** (1 + i)
            else:  # Intermediate: Linear Interpolation
                w_valid[pop_mask] = np.interp(feh_val[pop_mask], [lo, hi], 
                                            [alpha_weight ** i, 1.0 / alpha_weight ** i])
        
        weights[valid_mask] = w_valid
        
        # NaN: Median-Gewicht
        if np.any(~valid_mask):
            weights[~valid_mask] = np.median(w_valid)
    
    elif method == 'exponential':
        # Exponential immer gleich (unabhängig von Grenzen)
        weights[valid_mask] = np.exp((feh_val + 2.0) / 0.5)
        if np.any(~valid_mask):
            weights[~valid_mask] = np.median(weights[valid_mask])
    
    # Normalisiere: mean(weights) = 1
    weights = weights / np.mean(weights)
    
    print(f"   Weights: [{weights.min():.2f}, {weights.max():.2f}] (mean={weights.mean():.2f})")
    if adaptive:
        print(f"   Populations: {len(populations)}")
    
    return weights, boundaries, populations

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
def split_by_metallicity_populations(data, pop_edges=None, adaptive=False, n_populations=2):
    """
    Split stars into distinct metallicity populations.
    
    Parameters:
    -----------
    data : dict
        Data dictionary with 'feh' key
    pop_edges : list, optional
        Fixed boundaries (old method, ignored if adaptive=True)
    adaptive : bool
        Use adaptive boundary finding (GMM/K-means consensus)
    n_populations : int
        2 or 3 (only if adaptive=True)
    
    Returns:
    --------
    dict : populations {pop_id: {mask, boundaries, feh_mean, ...}}
    """
    
    feh = data.get('feh')
    
    if feh is None:
        print("⚠️ Warning: No 'feh' key in data dictionary")
        return {}
    
    feh = np.asarray(feh)
    feh_valid = ~np.isnan(feh)
    
    if np.sum(feh_valid) == 0:
        print(f"⚠️ Warning: All [Fe/H] values are NaN - no populations to create")
        return {}
    
    # ADAPTIVE METHOD (NEW)
    if adaptive:
        try:
            finder = PopulationFinder(feh, feh_err_array=data.get('feh_error', None))
            boundaries = finder.find_populations(n_populations=n_populations, method='auto')
            
            # Create mask dict for all feh values (not just valid)
            populations = {}
            all_boundaries = [-np.inf] + sorted(boundaries) + [np.inf]
            
            for pop_id in range(len(boundaries) + 1):
                lo = all_boundaries[pop_id]
                hi = all_boundaries[pop_id + 1]
                
                # Apply mask to original (full) feh array
                pop_mask = (feh >= lo) & (feh < hi) & feh_valid
                n_stars = np.sum(pop_mask)
                
                if n_stars == 0:
                    continue
                
                feh_pop = feh[pop_mask]
                
                populations[pop_id] = {
                    'mask': pop_mask,
                    'boundaries': (lo, hi),
                    'feh_min': float(np.nanmin(feh_pop)),
                    'feh_max': float(np.nanmax(feh_pop)),
                    'feh_mean': float(np.nanmean(feh_pop)),
                    'feh_median': float(np.nanmedian(feh_pop)),
                    'n_stars': int(n_stars),
                    'fraction': float(n_stars / np.sum(feh_valid)),
                    'label': f'Pop {pop_id}: [{lo:.2f}, {hi:.2f})'
                }
            
            print(f"✅ Adaptive boundaries: {[f'{b:.3f}' for b in boundaries]}")
            return populations
        
        except Exception as e:
            print(f"⚠️ Adaptive method failed ({e}), falling back to fixed boundaries")
    
    # FIXED METHOD (OLD - DEFAULT)
    if pop_edges is None:
        pop_edges = [
            (-np.inf, -2.0),
            (-2.0, -1.5),
            (-1.5, -0.8),
            (-0.8, np.inf)
        ]
    
    populations = {}
    
    for i, (lo, hi) in enumerate(pop_edges):
        pop_mask = (feh >= lo) & (feh < hi) & feh_valid
        n_stars = np.sum(pop_mask)
        
        if n_stars == 0:
            continue
        
        feh_pop = feh[pop_mask]
        
        populations[i] = {
            'mask': pop_mask,
            'feh_range': (lo, hi),
            'feh_min': float(np.nanmin(feh_pop)),
            'feh_max': float(np.nanmax(feh_pop)),
            'feh_mean': float(np.nanmean(feh_pop)),
            'feh_median': float(np.nanmedian(feh_pop)),
            'n_stars': int(n_stars),
            'fraction': float(n_stars / np.sum(feh_valid)),
            'label': f'[Fe/H] ∈ [{lo:.1f}, {hi:.1f})'
        }
    
    if len(populations) == 0:
        print(f"⚠️ Warning: No populations found in data")
        return {}
    
    return populations


def analyze_populations_separately(data, galaxy_key, populations, fit_func=None, config=None):
    pop_results = {}
    
    for pop_id, pop_info in populations.items():
        mask = pop_info['mask']
        n_stars = pop_info['n_stars']
        
        print(f"   Pop {pop_id} ({pop_info['label']}): {n_stars} stars [{pop_info['feh_min']:.2f}, {pop_info['feh_max']:.2f}]")
        
        if n_stars < 10:
            print(f"   ⚠️ Skip: Too few stars (<10)")
            continue
        
        r_proj_pop = data['r_proj'][mask]
        v_los_pop = data['v_los_centered'][mask]
        dv_los_pop = data['dv_los'][mask]
        
        try:
            res_pop = fit_func(r_proj_pop, v_los_pop, data['r_pl'], config['bounds'],
                             r_proj_pop.min(), r_proj_pop.max(), delta_v=dv_los_pop,
                             q=config['q'], max_runtime=1600, maxiter=30, popsize=5, seed=42)
            
            if res_pop.success:
                pop_results[pop_id] = {
                    'pop_info': pop_info, 'fit_result': res_pop,
                    'r_proj': r_proj_pop, 'v_los': v_los_pop, 'dv_los': dv_los_pop
                }
                print(f"   ✅ Fit successful")
            else:
                print(f"   ⚠️ Fit failed")
                
        except Exception as e:
            print(f"   💥 Fit error: {e}")
            continue
    
    print(f"   → {len(pop_results)}/{len(populations)} successful fits")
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
        # KORRIGIERTE Masken
        fehvalid = feh[~np.isnan(feh)]
        sigmalosstar = np.abs(v_los[~np.isnan(feh)])
        
        # SCATTER (unverändert)
        ax.scatter(fehvalid, sigmalosstar, alpha=0.5, s=30, c=fehvalid, cmap='RdYlBu_r')
        
        # BINNING über FeH-Werte
        n_bins = 8
        bin_edges = np.linspace(fehvalid.min(), fehvalid.max(), n_bins+1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        for i in range(n_bins):
            in_bin = (fehvalid >= bin_edges[i]) & (fehvalid < bin_edges[i+1])
            if np.sum(in_bin) < 3: 
                continue
            sigma_bin = sigmalosstar[in_bin]
            bin_mean = np.mean(sigma_bin)
            bin_std = np.std(sigma_bin, ddof=1)
            bin_n = len(sigma_bin)
            bin_err = bin_std / np.sqrt(bin_n)
            ax.errorbar(bin_centers[i], bin_mean, yerr=bin_err, fmt='ro', markersize=8, capsize=5,label='Binned mean ± SE' if i==0 else "", linewidth=2)

        ax.set_xlim(fehvalid.min()-0.1, fehvalid.max()+0.1)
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


def plot_population_spatial_distribution(data, populations, galaxy_name='Galaxy', 
                                        show_info=True, figsize=None):
    
    # ✅ BUGFIX: Check if populations exist
    if not populations or len(populations) == 0:
        print(f"⚠️ Warning: No populations to plot (empty dict)")
        return
    
    # ✅ BUGFIX: Check if r_proj exists
    if 'r_proj' not in data:
        print("⚠️ Warning: Missing 'r_proj' data in data dictionary")
        return
    
    n_pops = len(populations)
    
    # Auto-size figure based on number of populations
    if figsize is None:
        figsize = (5 * n_pops, 5)
    
    fig, axes = plt.subplots(1, n_pops, figsize=figsize)
    
    # ✅ BUGFIX: axes must always be iterable
    if n_pops == 1:
        axes = [axes]
    
    colors = plt.cm.coolwarm(np.linspace(0, 1, n_pops))
    
    print(f"\n{'='*70}")
    print(f"📊 Spatial Distribution: {galaxy_name} ({n_pops} populations)")
    print(f"{'='*70}\n")
    
    for color_idx, (pop_id, pop_info) in enumerate(sorted(populations.items())):
        ax = axes[color_idx]
        color = colors[color_idx]
        
        mask = pop_info['mask']
        n_pop_stars = pop_info['n_stars']
        feh_mean = pop_info['feh_mean']
        feh_min = pop_info['feh_min']
        feh_max = pop_info['feh_max']
        
        print(f"Population {pop_id}:")
        print(f"  [Fe/H] = {feh_mean:.3f} dex (range: {feh_min:.3f} to {feh_max:.3f})")
        print(f"  N = {n_pop_stars} stars ({100*pop_info['fraction']:.1f}%)")
        
        # ✅ Try to use real coordinates, fallback to synthetic
        use_synthetic = False
        
        if 'ra' in data and 'dec' in data and 'ra_center' in data and 'dec_center' in data:
            try:
                ra0 = data['ra_center']
                dec0 = data['dec_center']
                distance = data.get('distance_kpc', 100)
                
                ra_pop = data['ra'][mask]
                dec_pop = data['dec'][mask]
                
                # Calculate differences in arcmin
                delta_ra = (ra_pop - ra0) * 60 * np.cos(np.radians(dec0))
                delta_dec = (dec_pop - dec0) * 60
                
                # Convert to kpc
                delta_ra_kpc = delta_ra * distance * np.tan(np.radians(1/60))
                delta_dec_kpc = delta_dec * distance * np.tan(np.radians(1/60))
                
                print(f"  ✓ Using real RA/Dec coordinates")
                
            except (TypeError, KeyError, IndexError) as e:
                print(f"  ℹ️ Real coordinates failed, using synthetic")
                use_synthetic = True
        else:
            use_synthetic = True
        
        # Fallback: Synthetic coordinates from r_proj
        if use_synthetic:
            r_pop = data['r_proj'][mask]
            np.random.seed(int(pop_id))
            theta = np.random.uniform(0, 2*np.pi, len(r_pop))
            delta_ra_kpc = r_pop * np.cos(theta)
            delta_dec_kpc = r_pop * np.sin(theta)
            print(f"  ℹ️ Using synthetic coordinates from r_proj")
        
        # ========== SCATTER PLOT ==========
        ax.scatter(delta_ra_kpc, delta_dec_kpc, s=50, alpha=0.6,
                  color=color, edgecolor='black', linewidth=0.5,
                  label=f"{n_pop_stars} stars")
        
        # ========== COORDINATE AXES ==========
        ax.axhline(0, color='gray', lw=0.5, ls='--', alpha=0.5)
        ax.axvline(0, color='gray', lw=0.5, ls='--', alpha=0.5)
        
        # ========== LABELS & FORMATTING ==========
        ax.set_xlabel('Δ RA [kpc]', fontsize=11, fontweight='bold')
        ax.set_ylabel('Δ Dec [kpc]', fontsize=11, fontweight='bold')
        
        # ========== TITLE WITH [Fe/H] INFO ==========
        title_text = f"Pop {pop_id}\n[Fe/H] = {feh_mean:.3f} dex"
        if show_info:
            title_text += f"\n({100*pop_info['fraction']:.0f}%)"
        
        ax.set_title(title_text, fontsize=12, fontweight='bold', 
                    bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))
        
        ax.axis('equal')
        ax.grid(True, alpha=0.2, linestyle=':')
        ax.legend(fontsize=10, loc='upper right')
        
        # ========== STYLING ==========
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
    
    # ========== OVERALL FIGURE INFO ==========
    fig.suptitle(f'{galaxy_name}: Spatial Distribution by Metallicity',
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.show()
    
    print(f"{'='*70}\n")


def plot_population_kinematics(data, populations, galaxy_name, config, full_results):
    
    n_pops = len(populations)
    colors = plt.cm.viridis(np.linspace(0, 1, n_pops))
    combined = full_results.get('combined_results', {})

    # === FIG 1: σ_los(r) PROFILES (wie bisher) ===
    fig1, axes1 = plt.subplots(1, n_pops + 1, figsize=(6*(n_pops+1), 6))
    if n_pops + 1 == 1: axes1 = [axes1]
    
    r_smooth = np.logspace(-1.5, np.log10(data['r_proj'].max()*2), 100)
    
    for i, (pop_id, pop_info) in enumerate(sorted(populations.items())):
        mask = pop_info['mask']
        r_pop = data['r_proj'][mask]
        v_pop = data['v_los_centered'][mask]
        dv_pop = data['dv_los'][mask]
        
        # Binned σ_los
        nbins_pop = max(3, int(np.sqrt(len(r_pop))))
        r_obs, sigma_obs, _, sigma_err, _ = calculate_sigma_los_radial(
            r_pop, v_pop, dv_pop, nbins=nbins_pop
        )
        axes1[i].errorbar(r_obs, sigma_obs, yerr=sigma_err, fmt='o', 
                         color=colors[i], capsize=5, label=f'Pop {pop_id}')
        
        # Fit curve (falls vorhanden)
        if pop_id in full_results.get('pop_results', {}):
            fit_res = full_results['pop_results'][pop_id]['fit_result']
            rho0, rs, gamma, beta = to_physical_space(fit_res.x)
            sigma_fit = sigma_los_vectorized(r_smooth, rho0, rs, gamma, data['r_pl'], beta, config['q'])
            axes1[i].plot(r_smooth, sigma_fit, '-', color=colors[i], lw=3, 
                         label=f'Fit ρ₀={rho0:.1e}')
        
        axes1[i].set_xscale('log')
        axes1[i].set_xlabel('r_proj [kpc]')
        axes1[i].set_ylabel('σ_los [km/s]')
        axes1[i].set_title(f'Pop {pop_id} FeH={pop_info["feh_mean"]:.2f}')
        axes1[i].grid(alpha=0.3)
        axes1[i].legend()
    
    # Combined (rechts)
    r_total_obs, sigma_total_obs, _, sigma_total_err, _ = calculate_sigma_los_radial(
        data['r_proj'], data['v_los_centered'], data['dv_los'], nbins=10
    )
    axes1[-1].errorbar(r_total_obs, sigma_total_obs, yerr=sigma_total_err, fmt='o', 
                      color='darkgreen', capsize=6, label='Total Observed')
    if combined:
        rho0_c, rs_c, gamma_c, beta_c = combined['rho0'], combined['rs'], combined['gamma'], combined['beta']
        sigma_c = sigma_los_vectorized(r_smooth, rho0_c, rs_c, gamma_c, data['r_pl'], beta_c, config['q'])
        axes1[-1].plot(r_smooth, sigma_c, 'k-', lw=4, label=f'Combined ρ₀={rho0_c:.1e}')
    axes1[-1].set_xscale('log')
    axes1[-1].set_xlabel('r_proj [kpc]')
    axes1[-1].set_ylabel('σ_los [km/s]')
    axes1[-1].set_title('COMBINED')
    axes1[-1].grid(alpha=0.3)
    axes1[-1].legend()
    fig1.suptitle(f'{galaxy_name}: σ_los(r) by Population', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # === FIG 2: VELOCITY DISTRIBUTIONS ===
    fig2, ax2 = plt.subplots(1, 1, figsize=(8, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, n_pops))

    for i, (pop_id, pop_info) in enumerate(sorted(populations.items())):
        mask = pop_info['mask']
        vpop = data['v_los_centered'][mask]
        
        # Werte berechnen
        mean_v = np.mean(abs(vpop))
        median_v = np.median(abs(vpop))
        n_pop_stars = len(vpop)
        
        # Histogramm OHNE Linien
        ax2.hist(vpop, bins=30, alpha=0.7, color=colors[i], edgecolor='black', 
                 density=True, 
                 label=f'Pop {pop_id} FeH={pop_info["feh_mean"]:.2f}, N={n_pop_stars}, μ={mean_v:.1f}, med={median_v:.1f}')
        
    ax2.set_xlabel('v_los [km/s]')
    ax2.set_ylabel('Density')
    ax2.set_title('All Populations v_los Distributions (overlay)')
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=9, loc='upper right')  # Werte NUR hier!
    plt.tight_layout()
    plt.show()
    
    # === FIG 3: r vs v_los SCATTER ===
    fig3, ax3 = plt.subplots(1, 1, figsize=(10, 7))
    colors = plt.cm.viridis(np.linspace(0, 1, n_pops))
    
    # REVERSE ORDER: Kleinere Population zuerst (weniger Overplotting)
    pop_list = sorted(populations.items(), key=lambda x: np.sum(x[1]['mask']))
    
    for i, (pop_id, pop_info) in enumerate(pop_list):  # ← SORTED BY N_STARS!
        mask = pop_info['mask']
        n_stars = np.sum(mask)
        r_pop = data['r_proj'][mask]
        v_pop = data['v_los_centered'][mask]
        
        # FIX 1: Jittering für bessere Sichtbarkeit
        jitter = 0.02 * np.max([r_pop.max(), np.abs(v_pop).max()])
        rpop_jit = r_pop + jitter * (np.random.rand(len(r_pop)) - 0.5)
        vpop_jit = v_pop + jitter * (np.random.rand(len(v_pop)) - 0.5)
        
        # FIX 2: Edgecolors + kleinere Alpha + Größere Marker
        ax3.scatter(rpop_jit, vpop_jit, s=25, alpha=0.7, c=colors[i], 
                    edgecolors='black', linewidth=0.5,  # ← SCHWARZE RÄNDER!
                    label=f'Pop {pop_id} (FeH={pop_info.get("fehmean",0):.2f}, N={n_stars})',
                    zorder=10-i)  # ← Z-ORDER: Kleinere Pop oben!
    
    ax3.set_xscale('log')
    ax3.set_xlabel('r_proj [kpc]')
    ax3.set_ylabel('v_los [km/s]')
    ax3.set_title('All Populations: r_proj vs v_los (jittered)')
    ax3.grid(alpha=0.3)
    ax3.legend(loc='upper right', fontsize=9, framealpha=0.9,bbox_to_anchor=(0.98, 0.98))
    plt.tight_layout()
    plt.show()






def print_population_statistics(populations, galaxy_name="Galaxy", prefix=""):
    """Pretty-print population statistics table. NEU: Mit Prefix!"""
    print(f"{prefix}{'='*80}")
    print(f"{prefix}POPULATION STATISTICS: {galaxy_name}")
    print(f"{prefix}{'='*80}")
    print(f"{prefix}{'Pop':<4} {'[Fe/H] mean':<12} {'Range':<18} {'N stars':<8} {'%':<6}")
    print(f"{prefix}{'-'*80}")
    
    for pop_id in sorted(populations.keys()):
        pop = populations[pop_id]
        print(f"{prefix}{pop_id:<4d} {pop['feh_mean']:<12.3f} "
              f"[{pop['feh_min']:<6.3f}, {pop['feh_max']:<6.3f}] "
              f"{pop['n_stars']:<8d} {100*pop['fraction']:<6.1f}%")
    
    print(f"{prefix}{'='*80}")


def plot_weight_comparison(feh, boundaries=None, methods=['none', 'old_stars'], 
                          alpha_weight=1.5, figsize=(12, 5)):
    """
    Plot_weights mit ADAPTIVEN Grenzen (boundaries aus PopulationFinder)!
    
    Parameters
    ----------
    feh : array
        [Fe/H] Werte
    boundaries : list  ← NEU!
        Adaptive Grenzen z.B. [-1.85] aus weight_by_metallicity
    methods : list
        'none', 'old_stars' (mit boundaries)
    """
    feh_valid = feh[~np.isnan(feh)]
    n_methods = len(methods)
    
    fig, axes = plt.subplots(1, n_methods, figsize=figsize)
    if n_methods == 1:
        axes = [axes]
    
    for ax, method in zip(axes, methods):
        if method == 'none':
            w = np.ones_like(feh_valid)
            title = 'Equal Weights'
        else:  # old_stars mit adaptiven Grenzen!
            w, _, _ = weight_by_metallicity(
                feh, method='old_stars', alpha_weight=alpha_weight, 
                adaptive=True if boundaries is None else False  # boundaries vorgegeben
            )
            title = f'Old Stars (α={alpha_weight})'
            if boundaries:
                title += f'\nBoundaries: {boundaries}'
        
        w_valid = w[~np.isnan(feh)]
        
        # Scatter
        scatter = ax.scatter(feh_valid, w_valid, c=w_valid, s=60, cmap='RdYlGn_r', 
                           alpha=0.7, edgecolor='black', lw=0.5)
        
        # Hilfslinien
        ax.axhline(1.0, color='red', ls='--', lw=2, alpha=0.8, label='w=1.0')
        ax.axhline(w_valid.mean(), color='blue', ls=':', lw=2, alpha=0.8, 
                  label=f'Mean={w_valid.mean():.2f}')
        
        # ADAPTIVE Grenzen markieren
        if boundaries:
            for b in boundaries:
                ax.axvline(b, color='orange', ls='-', lw=2, alpha=0.8, 
                          label=f'{b:.2f}')
        
        ax.set_xlabel('[Fe/H]')
        ax.set_ylabel('Weight')
        ax.set_title(title, fontweight='bold')
        ax.set_ylim([0.2, 3.5])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        plt.colorbar(scatter, ax=ax, label='Weight')
    
    fig.suptitle(f'Adaptive Weighting Schemes | N={len(feh_valid)} stars', fontsize=14)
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

def combine_population_results(pop_results, method='evidence'):
    if len(pop_results) == 0:
        raise ValueError("No population results to combine!")
    
    pop_ids = sorted(pop_results.keys())
    n_pops = len(pop_ids)
    
    # Extrahiere Parameter aus erfolgreichen Fits
    rho0_list, rs_list, gamma_list, beta_list, logL_list, n_stars_list = [], [], [], [], [], []
    
    for pop_id in pop_ids:
        fit_result = pop_results[pop_id]['fit_result']
        pop_info = pop_results[pop_id]['pop_info']
        
        rho0, rs, gamma, beta = to_physical_space(fit_result.x)
        rho0_list.append(rho0)
        rs_list.append(rs)
        gamma_list.append(gamma)
        beta_list.append(beta)
        logL_list.append(fit_result.fun)  # Negative log-likelihood
        n_stars_list.append(pop_info['n_stars'])
    
    # Gewichte berechnen
    if method == 'evidence':
        logL_array = np.array(logL_list)
        evidence_weights = np.exp(logL_array - np.max(logL_array))  # Stabilisiert
        weights = evidence_weights / np.sum(evidence_weights)
    elif method == 'population':
        weights = np.array(n_stars_list) / np.sum(n_stars_list)
    else:  # equal
        weights = np.ones(n_pops) / n_pops
    
    # GEWICHTETE MITTELWERTE (FIX!)
    rho0_combined = np.average(rho0_list, weights=weights)
    rs_combined = np.average(rs_list, weights=weights)
    gamma_combined = np.average(gamma_list, weights=weights)
    beta_combined = np.average(beta_list, weights=weights)
    
    # Unsicherheiten (gewichtete Standardabweichung)
    rho0_std = np.sqrt(np.average((np.array(rho0_list) - rho0_combined)**2, weights=weights))
    rs_std = np.sqrt(np.average((np.array(rs_list) - rs_combined)**2, weights=weights))
    gamma_std = np.sqrt(np.average((np.array(gamma_list) - gamma_combined)**2, weights=weights))
    beta_std = np.sqrt(np.average((np.array(beta_list) - beta_combined)**2, weights=weights))
    
    print(f"\n📊 COMBINED RESULTS ({method}):")
    print(f"   ρ₀ = {rho0_combined:.2e} ± {rho0_std:.2e}")
    print(f"   rs  = {rs_combined:.3f} ± {rs_std:.3f}")
    print(f"   γ   = {gamma_combined:.3f} ± {gamma_std:.3f}")
    print(f"   β   = {beta_combined:.3f} ± {beta_std:.3f}")
    
    return {
        'method': method, 'n_populations': n_pops, 'weights': dict(zip(pop_ids, weights)),
        'rho0': rho0_combined, 'rho0_std': rho0_std,
        'rs': rs_combined, 'rs_std': rs_std,
        'gamma': gamma_combined, 'gamma_std': gamma_std,
        'beta': beta_combined, 'beta_std': beta_std,
        'individual_rho0': dict(zip(pop_ids, rho0_list)),
        'individual_rs': dict(zip(pop_ids, rs_list)),
        'individual_gamma': dict(zip(pop_ids, gamma_list)),
        'individual_beta': dict(zip(pop_ids, beta_list))
    }


def print_combined_results_table(pop_results, combined_results, galaxy_name='Galaxy'):
    
    print(f"\n{'='*100}")
    print(f"📊 JEANS ANALYSIS RESULTS BY POPULATION: {galaxy_name}")
    print(f"{'='*100}\n")
    
    # Tabellen-Header
    print(f"{'Pop':<6} {'[Fe/H]':<12} {'Stars':<8} {'log10(ρ₀)':<14} {'rs [kpc]':<12} {'γ':<10} {'β':<10}")
    print(f"{'-'*100}")
    
    # Individual populations
    pop_ids = sorted(pop_results.keys())
    for pop_id in pop_ids:
        pop_info = pop_results[pop_id]['pop_info']
        fit_result = pop_results[pop_id]['fit_result']
        
        rho0, rs, gamma, beta = to_physical_space(fit_result.x)
        
        feh_mean = pop_info['feh_mean']
        n_stars = pop_info['n_stars']
        log10_rho0 = np.log10(rho0)
        
        print(f"{pop_id:<6.0f} {feh_mean:<12.3f} {n_stars:<8.0f} {log10_rho0:<14.3f} {rs:<12.3f} {gamma:<10.3f} {beta:<10.3f}")
    
    # Combined results
    print(f"{'-'*100}")
    print(f"{'COMB':<6} {'-':<12} {'(all)':<8} {np.log10(combined_results['rho0']):<14.3f} {combined_results['rs']:<12.3f} {combined_results['gamma']:<10.3f} {combined_results['beta']:<10.3f}")
    
    print(f"\n{'='*100}\n")
    
    # Statistics
    print(f"📈 COMBINATION STATISTICS:\n")
    print(f" Method: {combined_results['method'].upper()}")
    
    print(f"\n Population Weights:")
    for pop_id, w in combined_results['weights'].items():
        print(f"  Pop {pop_id}: {w:.1%}")
    
    print(f"\n Parameter Ranges (min - max across populations):")
    rho0_list = list(combined_results['individual_rho0'].values())
    rs_list = list(combined_results['individual_rs'].values())
    gamma_list = list(combined_results['individual_gamma'].values())
    beta_list = list(combined_results['individual_beta'].values())
    
    print(f"  log10(ρ₀): {np.log10(min(rho0_list)):.3f} - {np.log10(max(rho0_list)):.3f}")
    print(f"  rs:        {min(rs_list):.3f} - {max(rs_list):.3f} kpc")
    print(f"  γ:         {min(gamma_list):.3f} - {max(gamma_list):.3f}")
    print(f"  β:         {min(beta_list):.3f} - {max(beta_list):.3f}")
    
    # Delta from combined
    print(f"\n Deviations from combined result (%):")
    for pop_id in pop_ids:
        rho0_delta = 100 * (combined_results['individual_rho0'][pop_id] - combined_results['rho0']) / combined_results['rho0']
        rs_delta = 100 * (combined_results['individual_rs'][pop_id] - combined_results['rs']) / combined_results['rs']
        gamma_delta = 100 * (combined_results['individual_gamma'][pop_id] - combined_results['gamma']) / combined_results['gamma']
        beta_delta = 100 * (combined_results['individual_beta'][pop_id] - combined_results['beta']) / combined_results['beta']
        
        print(f"  Pop {pop_id}: Δlog10(ρ₀)={rho0_delta:+.1f}%, Δrs={rs_delta:+.1f}%, Δγ={gamma_delta:+.1f}%, Δβ={beta_delta:+.1f}%")



def analyze_populations_with_combination(data, galaxy_key, config, fit_dark_matter, 
                                          n_populations=2, combination_method='evidence',
                                          plot=True):
    print(f"\n{'='*80}")
    print(f"🔬 POPULATION-BASED JEANS ANALYSIS: {config['name']}")
    print(f"{'='*80}\n")
    
    met_info = classify_metallicity_population(
        data['feh'], data.get('feh_error'), 
        mode='adaptive', print_stats= False
        )
    if plot:
        plot_metallicity_diagnostics(data, config.get('name', galaxy_key))
    
    
    # Find populations
    print(f"\n Find {n_populations} adaptive populations")
    print("-" * 80)
    
    populations = split_by_metallicity_populations(
        data, 
        adaptive=True, 
        n_populations=n_populations
    )
    
    if not populations or len(populations) == 0:
        raise ValueError("Could not identify populations!")
    
    
    
    # SCHRITT 4: Separate Jeans analysis
    print(f"\nSCHRITT 3: Separate Jeans analysis per population")
    print("-" * 80)
    
    pop_results = analyze_populations_separately(
        data, galaxy_key, populations,
        fit_func=fit_dark_matter,
        config=config
    )
    
    if not pop_results or len(pop_results) == 0:
        raise ValueError("No successful fits!")
    
    print(f"✅ Completed fits for {len(pop_results)} populations")
    
    # SCHRITT 5: Combine results
    print(f"\nSCHRITT 4: Combine results ({combination_method} weighting)")
    print("-" * 80)
    
    combined = combine_population_results(pop_results, method=combination_method)
    
    # SCHRITT 6: Print comparison table
    print(f"\nSCHRITT 5: Results comparison")
    print("-" * 80)
    
    print_combined_results_table(pop_results, combined, galaxy_name=config['name'])
    
    # SCHRITT 3: Plot population info
    if plot:
        print("📊 Generating enhanced plots...")
        try:
            plot_population_spatial_distribution(data, populations, galaxy_name=config['name'])
            full_results = {'combined_results': combined,'pop_results': pop_results}
            plot_population_kinematics(data, populations, config['name'], config, full_results)
        except Exception as e:
            print(f"⚠️ Warning: Could not generate plots: {e}")
    
    save_galaxy_report(
        galaxy_name=galaxy_key,
        method=f'population_{combination_method}',
        results_dict=combined,
        metallicity_info=met_info,
        populations=populations,
        pop_results=pop_results,
        combined_results=combined,
        output_dir=f'./jeans_results/{galaxy_key}'
    )
    
    
    
    
    
    
    return {
        'metallicity_info': met_info,
        'populations': populations,
        'pop_results': pop_results,
        'combined_results': combined,
        'galaxy': config['name'],
        'combination_method': combination_method,
    }


#-----------------------
# Dokumentation
#-----------------------
import os
import numpy as np
import pandas as pd
    
def save_galaxy_report(galaxy_name, method, results_dict, metallicity_info=None, populations=None,
                      pop_results=None, combined_results=None, output_dir='.jeansresults',
                      config=None, data=None, plot=True):
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialisiere CSV-Daten als List of Dicts
    csvdata = []
    
    # 1. Basis-Info: Galaxy, Method, Timestamp
    csvdata.append({
        'Galaxy': galaxy_name,
        'Method': method,
        'N_stars_total': data.get('nstars', np.nan) if data else np.nan
    })
    
    # 2. Metallizitäts-Info (robust)
    if metallicity_info:
        safe_get = lambda key, default=np.nan: getattr(metallicity_info, key, default) if hasattr(metallicity_info, key) else default
        csvdata.extend([
            {'Galaxy': galaxy_name, 'Method': method, 'Parameter': 'N_FeH', 'Value': safe_get('nmeasured'), 'Error': np.nan},
            {'Galaxy': galaxy_name, 'Method': method, 'Parameter': 'FeH_min', 'Value': safe_get('fehmin'), 'Error': np.nan},
            {'Galaxy': galaxy_name, 'Method': method, 'Parameter': 'FeH_max', 'Value': safe_get('fehmax'), 'Error': np.nan},
            {'Galaxy': galaxy_name, 'Method': method, 'Parameter': 'FeH_median', 'Value': safe_get('fehmedian'), 'Error': np.nan}
        ])
    
    # 3. Populations-Info (robust, skip invalid)
    if pop_results:
        for pop_id, pop_res in pop_results.items():
            pop_info = pop_res.get('popinfo', {})
            nstars_safe = pop_info.get('nstars', np.nan)
            fehmean_safe = pop_info.get('fehmean', np.nan)
            if pd.isna(nstars_safe) or nstars_safe < 10:
                continue  # Skip zu kleine/invalide Pops
            csvdata.append({
                'Galaxy': galaxy_name,
                'Method': f"{method}_Pop{pop_id}",
                'Parameter': 'N_stars',
                'Value': nstars_safe,
                'Error': np.nan,
                'FeH_mean': fehmean_safe
            })
    
    # 4. Haupt-Jeans-Parameter (mit Std-Dev aus resultsdict)
    param_map = [('rho0', 'rho0'), ('rs', 'rs'), ('gamma', 'gamma'), ('beta', 'beta')]
    for param, key in param_map:
        value = results_dict.get(key, np.nan)
        error = results_dict.get(f'{key}std', np.nan)
        csvdata.append({
            'Galaxy': galaxy_name,
            'Method': method,
            'Parameter': param,
            'Value': value,
            'Error': error
        })
    
    # 5. Combined/Pop-Details falls vorhanden
    if combined_results:
        csvdata.append({
            'Galaxy': galaxy_name,
            'Method': f"{method}_combined",
            'Parameter': 'weights_method',
            'Value': getattr(combined_results, 'method', 'unknown'),
            'Error': np.nan
        })
    
    # Erstelle und speichere DataFrame (robust)
    df = pd.DataFrame(csvdata)
    df['Value'] = pd.to_numeric(df['Value'], errors='coerce').fillna('N/A')
    df['Error'] = pd.to_numeric(df['Error'], errors='coerce').fillna('N/A')
    csvfile = os.path.join(output_dir, f"{galaxy_name}_{method}_.csv")
    df.to_csv(csvfile, index=False)
    print(f"✓ CSV gespeichert: {csvfile}")
    
    # Markdown-Report generieren
    mdcontent = f"# Jeans Analysis: {galaxy_name}\n**Method:** {method} \n\n"
    mdcontent += "### Tabelle\n"
    headers = '| ' + ' | '.join(df.columns) + ' |\n'
    separator = '| ' + ' | '.join(['---'] * len(df.columns)) + ' |\n'
    rows = '\n'.join(['| ' + ' | '.join(df.iloc[i].astype(str)) + ' |' for i in range(len(df))])
    mdcontent += headers + separator + rows + '\n\n'

    if combined_results:
        mdcontent += f"### Weights: {getattr(combined_results, 'weights', 'N/A')}\n"
    
    print(f"Report für {galaxy_name} komplett!")
    return csvfile, mdcontent