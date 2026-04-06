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
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from scipy.interpolate import interp1d
from scipy.integrate import quad
from sklearn.mixture import GaussianMixture
from scipy.optimize import (brentq, differential_evolution, minimize)
import warnings
import time
from Jeans_Analyse_anisotrop import (
    to_physical_space, sigma_los_vectorized, calculate_sigma_los_radial,
    logL_single_star_numba, sigma_los_vectorized, logL_weighted_numba, get_log_bounds)

warnings.filterwarnings('ignore')


# ============================================================
# ADAPTIVE POPULATION FINDER
# ============================================================
class PopulationFinder:
    def __init__(self, feh_array, feherr_array=None):
        self.feh_raw = np.asarray(feh_array)
        valid_mask = ~np.isnan(self.feh_raw)
        self.feh = self.feh_raw[valid_mask]
        if len(self.feh) == 0:
            raise ValueError("No valid FeH data!")
        self.nstars = len(self.feh)

    def find_populations(self, n_populations=2, method='auto'):
        """
        Finde Populationsgrenzen. Reihenfolge der Methoden:
        1. GMM  (primär – robust bei überlappenden Populationen)
        2. Histogram-Täler (Fallback)
        3. Quantile (letzter Fallback)
        """

        # ── Methode 1: GMM ────────────────────────────────────
        gmm_boundaries = self._find_gmm_boundaries(n_populations)

        # ── Methode 2: Histogram-Täler ────────────────────────
        hist, bin_edges = np.histogram(self.feh, bins=min(20, self.nstars // 5))
        valley_idx = np.where(
            (hist[1:-1] < hist[:-2]) & (hist[1:-1] < hist[2:])
        )[0] + 1
        hist_boundaries = bin_edges[valley_idx[:n_populations - 1]]
        if len(hist_boundaries) == 0:
            hist_boundaries = None

        # ── Methode 3: Quantile (immer verfügbar) ─────────────
        q_boundaries = np.percentile(self.feh, np.linspace(100 / n_populations, 100 * n_populations / (n_populations + 1), n_populations - 1)).tolist()

        # ── Konsens ───────────────────────────────────────────
        if gmm_boundaries is not None:
            print(f"   GMM boundaries:       {[f'{b:.3f}' for b in gmm_boundaries]}")
            if hist_boundaries is not None:
                print(f"   Histogram boundaries: {[f'{b:.3f}' for b in hist_boundaries]}")
                max_diff = np.max(np.abs(
                    np.array(gmm_boundaries) - np.array(hist_boundaries[:n_populations - 1])
                ))
                if max_diff < 0.3:
                    print(f"   → GMM + Histogram stimmen überein (Δ={max_diff:.3f}) ✓")
                else:
                    print(f"   → GMM/Histogram weichen ab (Δ={max_diff:.3f}), nutze GMM")
            self.boundaries = gmm_boundaries
            return gmm_boundaries

        # GMM fehlgeschlagen → Histogram oder Quantile
        if hist_boundaries is not None:
            print(f"   GMM fehlgeschlagen, nutze Histogram: {hist_boundaries.tolist()}")
            return hist_boundaries.tolist()

        print(f"   Fallback auf Quantile: {q_boundaries}")
        return q_boundaries

    def _find_gmm_boundaries(self, n_populations):
        """GMM-basierte Grenzfindung."""
        try:
            X = self.feh.reshape(-1, 1)
            best_gmm = None
            best_bic  = np.inf

            for seed in range(5):
                gmm = GaussianMixture(n_components=n_populations, covariance_type='full', reg_covar=1e-4, n_init=3, random_state=seed)
                gmm.fit(X)
                bic = gmm.bic(X)
                if bic < best_bic:
                    best_bic = bic
                    best_gmm = gmm

            sort_idx = np.argsort(best_gmm.means_.flatten())
            means    = best_gmm.means_.flatten()[sort_idx]
            weights  = best_gmm.weights_[sort_idx]
            shared_std = float(np.sqrt(best_gmm.covariances_.flatten()[0]))
            stds = np.full(n_populations, shared_std)
            self.fitted_gmm   = best_gmm
            self.gmm_sort_idx = sort_idx

            print(f"   GMM converged: means={[f'{m:.3f}' for m in means]}, "
                  f"weights={[f'{w:.2f}' for w in weights]}, "
                  f"stds={[f'{s:.3f}' for s in stds]}")

            # Grenzen = analytischer Schnittpunkt je zweier Gaußkurven
            boundaries = []
            for i in range(n_populations - 1):
                boundary = self._gmm_intersection(
                    means[i],   stds[i],   weights[i],
                    means[i+1], stds[i+1], weights[i+1]
                )
                boundaries.append(boundary)

            return boundaries

        except ImportError:
            print("   sklearn nicht verfügbar, überspringe GMM")
            return None
        except Exception as e:
            print(f"   GMM fehlgeschlagen: {e}")
            return None

    def _gmm_intersection(self, mu1, sigma1, w1, mu2, sigma2, w2):
        """Analytischer Schnittpunkt zweier gewichteter Gaußkurven."""

        def diff(x):
            g1 = w1 * np.exp(-0.5 * ((x - mu1) / sigma1)**2) / sigma1
            g2 = w2 * np.exp(-0.5 * ((x - mu2) / sigma2)**2) / sigma2
            return g1 - g2

        try:
            return brentq(diff, mu1, mu2)
        except ValueError:
            # Fallback: gewichteter Mittelpunkt
            return (w2 * mu1 + w1 * mu2) / (w1 + w2)

    def split_by_map_assignment(self):
        """Harte Zuweisung via GMM MAP – jeder Stern zur wahrscheinlichsten Population."""
        if self.fitted_gmm is None:
            raise RuntimeError("Kein GMM gefittet. Zuerst find_populations() aufrufen.")
            
        X = self.feh.reshape(-1, 1)
        # predict() gibt Komponenten-Index zurück (unsortiert)
        raw_labels = self.fitted_gmm.predict(X)

        # Auf sortierte Reihenfolge (metalarm=0, metallreich=1) umbilden
        inv_sort = np.argsort(self.gmm_sort_idx)
        labels = inv_sort[raw_labels]   # label 0 = ärmste Pop, 1 = reichste Pop
        boundaries = getattr(self, 'boundaries', None) or []
        all_boundaries = [-np.inf] + sorted(boundaries) + [np.inf]
        
        n_pops = len(self.gmm_sort_idx)
        populations = {}
        for pop_id in range(n_pops):
            mask = (labels == pop_id)
            n_stars = np.sum(mask)
            if n_stars == 0:
                continue
            feh_pop = self.feh[mask]
            populations[pop_id] = {
                'mask':             mask,
                'boundaries':       (all_boundaries[pop_id], all_boundaries[pop_id + 1]),
                'assignment':       'MAP',
                'feh_mean':         float(np.mean(feh_pop)),
                'feh_std':          float(np.std(feh_pop)),
                'feh_min':          float(np.min(feh_pop)),
                'feh_max':          float(np.max(feh_pop)),
                'n_stars':          int(n_stars),
                'fraction':         float(n_stars / len(self.feh)),
                'fraction_source':  'count',
                'label':            f'Pop {pop_id} [MAP]',
                }
        return populations



    def split_by_boundaries(self, boundaries):
        populations = {}
        all_boundaries = [-np.inf] + sorted(boundaries) + [np.inf]

        for pop_id in range(len(all_boundaries) - 1):
            lo = all_boundaries[pop_id]
            hi = all_boundaries[pop_id + 1]
            pop_mask = (self.feh >= lo) & (self.feh < hi)
            n_stars = np.sum(pop_mask)
            if n_stars == 0:
                continue

            feh_pop = self.feh[pop_mask]
            fraction = float(n_stars / len(self.feh))
            fraction_source = 'count'

            populations[pop_id] = {
                'mask':             pop_mask,
                'boundaries':       (lo, hi),
                'feh_min':           float(np.min(feh_pop)),
                'feh_max':           float(np.max(feh_pop)),
                'feh_mean':          float(np.mean(feh_pop)),
                'feh_std':           float(np.std(feh_pop)),
                'n_stars':           int(n_stars),
                'fraction':         fraction,
                'fraction_source':  fraction_source,
                'label':            f'Pop {pop_id} [{lo:.2f}, {hi:.2f}]',
            }

        return populations

# ============================================================
# METALLICITY UTILITY FUNCTIONS
# ============================================================

def classify_metallicity_population(feh, feh_err=None, adaptive=True, n_populations=2, print_stats = True):
    feh_valid = feh[~np.isnan(feh)]
    if len(feh_valid) == 0:
        return {'error': 'No valid [Fe/H] measurements'}

    result = {
        'n_total': len(feh), 'n_measured': len(feh_valid),
        'feh_min': np.min(feh_valid), 'feh_max': np.max(feh_valid),
        'feh_median': np.median(feh_valid), 'feh_mean': np.mean(feh_valid), 'adaptive': adaptive
    }
    
    print(f"   [Fe/H] range: [{result['feh_min']:.2f}, {result['feh_max']:.2f}]")
    print(f"   Median [Fe/H]: {result['feh_median']:.2f}")
    print(f"   Mean [Fe/H]: {result['feh_mean']:.2f}")
    
    # ADAPTIV IMMER VERSUCHEN
    if adaptive:
        print("   → Computing ADAPTIVE boundaries...")
        try:
            finder = PopulationFinder(feh, feh_err)
            adaptive_boundaries = finder.find_populations(n_populations=n_populations)
            populations = (finder.split_by_map_assignment()
               if finder.fitted_gmm is not None
               else finder.split_by_boundaries(adaptive_boundaries))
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
    Compute star weights based on [Fe/H]
    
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
    boundaries : list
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
            populations = (finder.split_by_map_assignment()
               if finder.fitted_gmm is not None
               else finder.split_by_boundaries(boundaries))
            print(f"   Adaptive boundaries: {boundaries}")
        except:
            print("⚠️ Adaptive failed → Using fixed boundaries")
    
    if method == 'old_stars':
        w_valid = np.ones(len(feh_val))
        
        n_bounds = len(boundaries)
        all_bounds = [-np.inf] + boundaries + [np.inf]
        for i in range(len(all_bounds) - 1):
            lo, hi = all_bounds[i], all_bounds[i+1]
            pop_mask = (feh_val >= lo) & (feh_val < hi)
            if i == 0:
                # älteste Population
                w_valid[pop_mask] = alpha_weight**(n_bounds)
            elif i == len(all_bounds) - 2:
                # jüngste Population
                w_valid[pop_mask] = alpha_weight**0
            else:
                # Zwischenpopulationen
                idx = i - 1  # 0..nbounds-2
                w_valid[pop_mask] = np.interp(feh_val[pop_mask],[lo, hi],[alpha_weight**(n_bounds-idx), alpha_weight**(n_bounds-1-idx)])
        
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
        
        if len(r_proj_bin) > 100:
            factor = (0.5**(-2/3) - 1)**(-0.5)
            r_pl_bin = factor * np.median(r_proj_bin) 
        else:
            r_pl_bin = data['r_pl']
        
        # Perform fit
        try:
            if fit_func is None:
                print(f"    Warning: fit_func not provided, skipping fit")
                continue
            
            res_bin = fit_func(r_proj_bin, v_los_bin, r_pl_bin, 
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
    
    
    if adaptive:
        try:
            finder = PopulationFinder(feh, feherr_array=data.get('feherror', None))
            adaptive_boundaries = finder.find_populations(n_populations=n_populations, method='auto')

            
            populations = (finder.split_by_map_assignment()
               if finder.fitted_gmm is not None
               else finder.split_by_boundaries(adaptive_boundaries))
            
            # Masken auf volles feh-Array (inkl. NaN-Einträge) ausdehnen
            valid_mask = ~np.isnan(feh)
            for pop_id, pop in populations.items():
                full_mask = np.zeros(len(feh), dtype=bool)
                full_mask[valid_mask] = pop['mask']
                pop['mask'] = full_mask
                
            print(f"   Adaptive boundaries: {[f'{b:.3f}' for b in adaptive_boundaries]}")
            return populations
        except Exception as e:
                print(f"   Adaptive method failed: {e}, falling back to fixed boundaries")
    
    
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
        feh_std = float(np.nanstd(feh_pop))
        populations[i] = {
            'mask': pop_mask,
            'feh_range': (lo, hi),
            'feh_min': float(np.nanmin(feh_pop)),
            'feh_max': float(np.nanmax(feh_pop)),
            'feh_mean': float(np.nanmean(feh_pop)),
            'feh_median': float(np.nanmedian(feh_pop)),
            'feh_std': feh_std,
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
        
        #r_pl_pop = data['r_pl']
        if len(r_proj_pop) < 100:
            factor = (0.5**(-2/3) - 1)**(-0.5)
            r_pl_pop = factor * np.median(r_proj_pop)
        else:
            r_pl_pop = data['r_pl']
        
        
        try:
            res_pop = fit_func(r_proj_pop, v_los_pop, r_pl_pop, config['bounds'],
                             r_proj_pop.min(), r_proj_pop.max(), delta_v=dv_los_pop,
                             q=config['q'], max_runtime=1600, maxiter=30, popsize=5, seed=42)
            
            if res_pop.success:
                pop_results[pop_id] = {
                    'pop_info': pop_info, 'fit_result': res_pop,
                    'r_proj': r_proj_pop, 'v_los': v_los_pop, 'dv_los': dv_los_pop,
                    'r_pl_pop': r_pl_pop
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
                        alpha=0.5, s=15, c=feh_valid, cmap='RdYlBu_r')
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
        ax.scatter(fehvalid, sigmalosstar, alpha=0.5, s=15, c=fehvalid, cmap='RdYlBu_r')
        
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
            ax.errorbar(bin_centers[i], bin_mean, yerr=bin_err, fmt='go', markersize=8, capsize=5,label='Binned mean ± SE' if i==0 else "", linewidth=2)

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
        ax.scatter(feh_valid, feh_err_valid, alpha=0.5, s=15, 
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
        ax.scatter(delta_ra_kpc, delta_dec_kpc, s=10, alpha=0.6,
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
    colors = plt.cm.coolwarm(np.linspace(0, 1, n_pops))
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
    #if combined:
    #    rho0_c, rs_c, gamma_c, beta_c = combined['rho0'], combined['rs'], combined['gamma'], combined['beta']
    #    sigma_c = sigma_los_vectorized(r_smooth, rho0_c, rs_c, gamma_c, data['r_pl'], beta_c, config['q'])
    #    axes1[-1].plot(r_smooth, sigma_c, 'k-', lw=4, label=f'Combined ρ₀={rho0_c:.1e}')
    
    if combined:
        weights_dict = combined.get('weights', {})
        total_w = sum(weights_dict.values())
        sigma_sq = np.zeros(len(r_smooth))
    
        for pop_id in sorted(full_results.get('pop_results', {}).keys()):
            fit_res = full_results['pop_results'][pop_id]['fit_result']
            rho0_k, rs_k, gamma_k, beta_k = to_physical_space(fit_res.x)
            w = weights_dict.get(pop_id, 1.0 / len(weights_dict)) / total_w
            sigmak = sigma_los_vectorized(r_smooth, rho0_k, rs_k, gamma_k, data['r_pl'], beta_k, config['q'])
            sigma_sq += w * sigmak**2
    
        sigma_c = np.sqrt(sigma_sq)
        rho0_c = combined['rho0']  # nur für Label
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
    colors = plt.cm.coolwarm(np.linspace(0, 1, n_pops))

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
    colors = plt.cm.coolwarm(np.linspace(0, 1, n_pops))
    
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
        ax3.scatter(rpop_jit, vpop_jit, s=15, alpha=0.7, c=colors[i], 
                    edgecolors='black', linewidth=0.5,  # ← SCHWARZE RÄNDER!
                    label=f'Pop {pop_id} (FeH={pop_info.get("feh_mean",0):.2f}, N={n_stars})',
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

def plot_weight_comparison(feh, boundaries=None, methods=('oldstars'),
                           alpha_weight=1.5, figsize=(10, 5), current_weights=None):

    feh_valid = feh[~np.isnan(feh)]
    n_methods = len(methods)
    fig, axes = plt.subplots(1, n_methods, figsize=figsize)
    if n_methods == 1:
        axes = [axes]
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(feh_valid)))
    sort_idx = np.argsort(feh_valid)

    for ax, method in zip(axes, methods):
        if current_weights is not None:
            w_plot = current_weights[~np.isnan(feh)]
        else:
            w_plot, _, _ = weight_by_metallicity(
                feh_valid, method=method, alpha_weight=alpha_weight, adaptive=False
            )
        title = f'{method} (α={alpha_weight})' if method != 'none' else 'Equal Weights'
        scatter = ax.scatter(feh_valid, w_plot, alpha=0.7, s=20,
                             c=w_plot, cmap='RdYlBu_r',
                             edgecolor='black', linewidth=0.5)
        plt.colorbar(scatter, ax=ax, label='Weight')
        if boundaries:
            all_bounds = [-np.inf] + sorted(boundaries) + [np.inf]
            for b in boundaries:
                ax.axvline(b, color='orange', ls='--', lw=2, alpha=0.9)
                ax.text(b, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 3.3,
                        f'[Fe/H]={b:.2f}',
                        rotation=90, va='top', ha='right',
                        fontsize=9, color='darkorange',
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
            for i in range(len(all_bounds) - 1):
                lo, hi = all_bounds[i], all_bounds[i + 1]
                mask = (feh_valid >= lo) & (feh_valid < hi)
                if np.sum(mask) == 0:
                    continue
                w_mean = np.mean(w_plot[mask])
                w_med  = np.median(w_plot[mask])
                n_pop  = np.sum(mask)
                x_center = np.mean(feh_valid[mask])
                ax.annotate(
                    f'Pop {i}\nN={n_pop}\n⟨w⟩={w_mean:.2f}\nmed={w_med:.2f}',
                    xy=(x_center, w_med),
                    xytext=(x_center, w_med + 0.35),
                    fontsize=8, ha='center',
                    bbox=dict(boxstyle='round', fc='lightyellow', ec='orange', alpha=0.85),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1.2)
                )
        ax.set_xlabel('[Fe/H]')
        ax.set_ylabel('Weight')
        ax.set_title(title, fontweight='bold')
        ax.set_ylim(0.2, 3.5)
        ax.grid(alpha=0.3)
    fig.suptitle(f'Weighting Schemes  |  N={len(feh_valid)} stars', fontsize=13)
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
    print(f"{'Pop':<6} {'[Fe/H]':<12} {'Stars':<8} {'r_pl_pop':<8} {'log10(ρ₀)':<14} {'rs [kpc]':<12} {'γ':<10} {'β':<10}")
    print(f"{'-'*100}")
    
    # Individual populations
    pop_ids = sorted(pop_results.keys())
    for pop_id in pop_ids:
        pop_info = pop_results[pop_id]['pop_info']
        fit_result = pop_results[pop_id]['fit_result']
        
        rho0, rs, gamma, beta = to_physical_space(fit_result.x)
        
        feh_mean = pop_info['feh_mean']
        n_stars = pop_info['n_stars']
        r_pl_pop = pop_results[pop_id]['r_pl_pop']
        log10_rho0 = np.log10(rho0)
        
        print(f"{pop_id:<6.0f} {feh_mean:<12.3f} {n_stars:<8.0f} {r_pl_pop:<12.3f} {log10_rho0:<14.3f} {rs:<12.3f} {gamma:<10.3f} {beta:<10.3f}")
    
    # Combined results
    print(f"{'-'*100}")
    print(f"{'COMB':<6} {'-':<12} {'(all)':<8} {'':<12} {np.log10(combined_results['rho0']):<14.3f} {combined_results['rs']:<12.3f} {combined_results['gamma']:<10.3f} {combined_results['beta']:<10.3f}")
    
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
    
    met_info = classify_metallicity_population(data['feh'], data.get('feh_error'), print_stats= False)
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
        output_dir='./jeans_results'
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
 
def save_galaxy_report(galaxy_name, method, results_dict=None, metallicity_info=None, 
                      populations=None, pop_results=None, combined_results=None,
                      output_dir='.jeansresults', config=None, data=None):
    """Report mit Populations + FeH-Trenngrenzen, vollen Stats & Parametern."""
    os.makedirs(output_dir, exist_ok=True)
    csv_prefix = f"{output_dir}/{galaxy_name}"
    
    # Populations-Tabelle mit Trennlinien (Boundaries)
    pop_data = []
    r_pl_global = config.get('plummer_radius_kpc', np.nan) if config else np.nan
    
    if pop_results and populations:
        for pop_id, pop_res in sorted(pop_results.items()):
            pop_info = pop_res.get('pop_info', {})
            fit_res = pop_res.get('fit_result')
            r_pl_pop = pop_res.get('r_pl_pop', r_pl_global)
            
            # FeH-Stats ERWEITERT
            feh_median = pop_info.get('feh_median', np.nan)
            feh_mean = pop_info.get('feh_mean', np.nan)
            feh_std = pop_info.get('feh_std', np.nan)
            print(f"   feh_std = {feh_std:.2e}")
            feh_min, feh_max = pop_info.get('feh_min', np.nan), pop_info.get('feh_max', np.nan)
            
            # Trennlinie (Boundaries) aus populations
            boundary_low = populations[pop_id].get('boundaries', [np.nan, np.nan])[0]
            boundary_high = populations[pop_id].get('boundaries', [np.nan, np.nan])[1]
            feh_boundary = f"{boundary_low:.3f} - {boundary_high:.3f}"
            
            # Jeans-Parameter
            if fit_res and hasattr(fit_res, 'x'):
                rho0, rs, gamma, beta = to_physical_space(fit_res.x)
            else:
                rho0, rs, gamma, beta = np.nan, np.nan, np.nan, np.nan
            
            pop_data.append({
                'Population': f"Pop {pop_id}",
                'FeH_Boundary': feh_boundary,
                'FeH_min-max': f"{feh_min:.3f}-{feh_max:.3f}",
                'FeH_median': f"{feh_median:.3f}",
                'FeH_mean': f"{feh_mean:.3f}",
                'FeH_std': f"{feh_std:.3f}",
                'N_stars': pop_info.get('n_stars', 0),
                'r_pl [kpc]': r_pl_pop,
                'rho0 [Msun/kpc³]': f"{rho0:.2e}",
                'rs [kpc]': f"{rs:.3f}",
                'gamma': f"{gamma:.3f}",
                'beta': f"{beta:.3f}"
            })
    
    # Combined
    if combined_results:
        pop_data.append({
            'Population': 'COMBINED',
            'FeH_Boundary': 'Weighted',
            'FeH_min-max': '',
            'FeH_median': '',
            'FeH_mean': '',
            'FeH_std': '',
            'N_stars': '',
            'r_pl [kpc]': r_pl_global,
            'rho0 [Msun/kpc³]': f"{combined_results.get('rho0', np.nan):.2e}",
            'rs [kpc]': f"{combined_results.get('rs', np.nan):.3f}",
            'gamma': f"{combined_results.get('gamma', np.nan):.3f}",
            'beta': f"{combined_results.get('beta', np.nan):.3f}"
        })
    
    pops_df = pd.DataFrame(pop_data)
    pops_df.to_csv(f"{csv_prefix}.csv", index=False)
    
    print(f"✓ Populations-Report mit FeH-Trenngrenzen: {csv_prefix}.csv")
    
    
    
# ============================================================
# Revisionierte Methoden
# ============================================================
 

def fit_dark_matter_weighted(r_proj, v_los_centered, r_pl, bounds,
                              r_min, r_max, delta_v, weights,
                              q=0.7, maxiter=30, popsize=5, seed=42):
    w  = np.asarray(weights, dtype=np.float64)
    w  = w / w.mean()
    dv = np.asarray(delta_v, dtype=np.float64)
    if dv.ndim == 0 or len(dv) == 1:
        dv = np.full(len(r_proj), float(dv))

    log_bounds = get_log_bounds(bounds)

    def neg_logL(x):
        try:
            rho0, rs, gamma, beta = to_physical_space(x)
            if not (np.isfinite(rho0) and np.isfinite(rs)
                    and np.isfinite(gamma) and np.isfinite(beta)):
                return 1e10
            if rho0 <= 0 or rs <= 0:
                return 1e10
            sigma_vals = sigma_los_vectorized(
                r_proj, rho0, rs, gamma, r_pl, beta, q, a=32)
            if not np.all(np.isfinite(sigma_vals)):
                return 1e10
            ll = logL_weighted_numba(v_los_centered, sigma_vals, dv, w)
            return -ll if np.isfinite(ll) else 1e10
        except Exception:
            return 1e10
        
    result = differential_evolution(
        neg_logL, bounds=log_bounds,
        maxiter=maxiter, popsize=popsize,
        seed=seed, tol=0.1
    )
    res_local = minimize(neg_logL, result.x, bounds=log_bounds,
                         method='L-BFGS-B',
                         options={'maxiter': 20000, 'ftol': 1e-4,
                                  'gtol': 1e-4, 'maxfun': 100000})
    if res_local.fun < result.fun:
        return res_local
    return result

def fit_dark_matter_shared_halo(pop0_data, pop1_data, config,
                                 max_runtime=1600, maxiter=30,
                                 popsize=5, seed=42):
    """
    Gemeinsamer Jeans-Fit für 2 Populationen mit geteiltem DM-Halo.
    
    Fit-Parameter: (rho0, rs, gamma, beta0, beta1)
    - rho0, rs, gamma: gemeinsamer Halo (identisch für beide Pops)
    - beta0, beta1:    separate Anisotropien pro Population
    
    pop0_data, pop1_data: dicts mit keys r_proj, v_los, dv_los, r_pl
    """

    # Bounds: (rho0, rs, gamma, beta0, beta1)
    # beta-Bounds aus config['bounds'][3] für beide Populationen
    log_bounds_base = get_log_bounds(config['bounds'])  # → 4 Einträge

    bounds_shared = log_bounds_base[:3] + [   # log10(rho0), log10(rs), gamma
        log_bounds_base[3],                   # beta0  (gleiche Grenzen wie beta)
        log_bounds_base[3],                   # beta1  (gleiche Grenzen wie beta)
        ]
    
    start_time = time.time()

    def neg_logL_shared(x):
        try:
            # x = [log10_rho0, log10_rs, gamma, beta0, beta1]
            rho0  = 10**x[0]
            rs    = 10**x[1]
            gamma = x[2]
            beta0 = x[3]
            beta1 = x[4]

            if not all(np.isfinite(v) for v in [rho0, rs, gamma, beta0, beta1]):
                return 1e10
            if rho0 <= 0 or rs <= 0:
                return 1e10

            # Population 0
            sig0 = sigma_los_vectorized(
                pop0_data['r_proj'], rho0, rs, gamma,
                pop0_data['r_pl'], beta0, config['q'], a=32)
            if not np.all(np.isfinite(sig0)):
                return 1e10
            logL0 = logL_single_star_numba(
                pop0_data['r_proj'], pop0_data['v_los'],
                pop0_data['r_pl'],   sig0,
                pop0_data['dv_los'], use_weight=False)

            # Population 1
            sig1 = sigma_los_vectorized(
                pop1_data['r_proj'], rho0, rs, gamma,
                pop1_data['r_pl'], beta1, config['q'], a=32)
            if not np.all(np.isfinite(sig1)):
                return 1e10
            logL1 = logL_single_star_numba(
                pop1_data['r_proj'], pop1_data['v_los'],
                pop1_data['r_pl'],   sig1,
                pop1_data['dv_los'], use_weight=False)

            ll = logL0 + logL1
            return -ll if np.isfinite(ll) else 1e10
        except Exception:
            return 1e10

    def callback(xk, convergence):
        return (time.time() - start_time) > max_runtime

    result = differential_evolution(
        neg_logL_shared,
        bounds=bounds_shared,   # ← bereits log-transformiert
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        callback=callback,
        tol=0.1                 # ← wie Original fit_dark_matter
    )

    # L-BFGS-B Polishing
    res_local = minimize(
        neg_logL_shared, result.x,
        bounds=bounds_shared,
        method='L-BFGS-B',
        options={'maxiter': 20000, 'ftol': 1e-4, 'gtol': 1e-4}
    )
    if res_local.fun < result.fun:
        result = res_local

    if result.success:
        rho0  = 10**result.x[0]
        rs    = 10**result.x[1]
        gamma = result.x[2]
        beta0 = result.x[3]
        beta1 = result.x[4]
        return {
            'success':      True,
            'rho0':         rho0,
            'rs':           rs,
            'gamma':        gamma,
            'beta0':        beta0,
            'beta1':        beta1,
            'beta':         (beta0 + beta1) / 2,  # für einheitlichen Output
            'loglikelihood': -result.fun,
            'raw_result':   result,
        }
    return {'success': False}
    
    
    
    