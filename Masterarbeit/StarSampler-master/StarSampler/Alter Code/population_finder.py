# -*- coding: utf-8 -*-
"""
Automatic Metallicity Population Finder

Finds optimal boundaries for splitting dSph stars into 2 or 3 populations
based on [Fe/H] data using multiple statistical methods.

Methods:
---------
1. Gaussian Mixture Model (GMM) - Probabilistic, adaptive
2. K-means clustering - Fast, deterministic
3. Gap Statistic - Finds natural breaks in distribution
4. Bimodality Coefficient - Tests for multiple modes
5. Kernel Density Estimation (KDE) + peaks - Data-driven

Author: Analysis Code
Date: 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, shapiro, normaltest
import warnings
warnings.filterwarnings('ignore')


class PopulationFinder:
    """
    Automatically find optimal metallicity population boundaries.
    
    Usage:
    ------
    finder = PopulationFinder(feh_array)
    
    # Try all methods, return best 2-population split
    boundaries_2pop = finder.find_populations(n_populations=2, method='auto')
    
    # Detailed investigation with all methods
    results = finder.investigate_all_methods(n_populations=2, plot=True)
    
    # Get population masks
    masks = finder.split_by_boundaries(boundaries_2pop)
    """
    
    def __init__(self, feh_array, feh_err_array=None):
        """
        Initialize with metallicity data.
        
        Parameters:
        -----------
        feh_array : array
            [Fe/H] values (may contain NaN)
        feh_err_array : array, optional
            [Fe/H] uncertainties
        """
        self.feh_raw = np.asarray(feh_array)
        self.feh_err = np.asarray(feh_err_array) if feh_err_array is not None else None
        
        # Clean data
        valid_mask = ~np.isnan(self.feh_raw)
        self.feh = self.feh_raw[valid_mask]
        self.feh_err_clean = self.feh_err[valid_mask] if self.feh_err is not None else None
        
        if len(self.feh) == 0:
            raise ValueError("No valid [Fe/H] data!")
        
        self.n_stars = len(self.feh)
        print(f"✅ PopulationFinder initialized with {self.n_stars} valid stars")
        print(f"   [Fe/H] range: [{self.feh.min():.3f}, {self.feh.max():.3f}] dex")
        print(f"   σ([Fe/H]) = {self.feh.std():.3f} dex")
    
    # ========== METHOD 1: GAUSSIAN MIXTURE MODEL ==========
    
    def find_populations_gmm(self, n_populations=2):
        """
        Use Gaussian Mixture Model (GMM) to find populations.
        
        Returns:
        --------
        dict with:
          - boundaries: list of cut points
          - centers: mean [Fe/H] of each population
          - std: standard deviation of each population
          - weights: fraction of each population
          - bic: Bayesian Information Criterion (lower = better)
          - n_populations: actual number of populations found
        """
        try:
            from sklearn.mixture import GaussianMixture
        except ImportError:
            print("⚠️ scikit-learn not available for GMM, skipping")
            return None
        
        feh_reshaped = self.feh.reshape(-1, 1)
        
        # Fit GMM
        gmm = GaussianMixture(n_components=n_populations, random_state=42, n_init=10)
        gmm.fit(feh_reshaped)
        
        # Extract parameters
        means = np.sort(gmm.means_.flatten())
        weights = np.sort(gmm.weights_)
        stds = np.sqrt(gmm.covariances_.flatten())
        
        # Create boundaries as midpoints between means
        boundaries = []
        for i in range(len(means) - 1):
            boundary = (means[i] + means[i+1]) / 2
            boundaries.append(boundary)
        
        result = {
            'method': 'Gaussian Mixture Model (GMM)',
            'boundaries': boundaries,
            'centers': means,
            'std': stds[np.argsort(means)],
            'weights': weights[np.argsort(means)],
            'bic': gmm.bic(feh_reshaped),
            'n_populations': n_populations,
            'boundaries_str': f"[{', '.join([f'{b:.3f}' for b in boundaries])}]"
        }
        
        return result
    
    # ========== METHOD 2: K-MEANS CLUSTERING ==========
    
    def find_populations_kmeans(self, n_populations=2):
        """
        Use K-means clustering to find populations.
        
        Returns:
        --------
        dict with boundaries, centers, and cluster info
        """
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            print("⚠️ scikit-learn not available for K-means, skipping")
            return None
        
        feh_reshaped = self.feh.reshape(-1, 1)
        
        # Fit K-means
        kmeans = KMeans(n_clusters=n_populations, random_state=42, n_init=10)
        labels = kmeans.fit_predict(feh_reshaped)
        
        # Extract centers
        centers = np.sort(kmeans.cluster_centers_.flatten())
        
        # Create boundaries as midpoints
        boundaries = []
        for i in range(len(centers) - 1):
            boundary = (centers[i] + centers[i+1]) / 2
            boundaries.append(boundary)
        
        # Calculate intra-cluster distances
        inertia = kmeans.inertia_
        
        result = {
            'method': 'K-means Clustering',
            'boundaries': boundaries,
            'centers': centers,
            'inertia': inertia,
            'n_populations': n_populations,
            'boundaries_str': f"[{', '.join([f'{b:.3f}' for b in boundaries])}]"
        }
        
        return result
    
    # ========== METHOD 3: GAP STATISTIC ==========
    
    def find_populations_gap_statistic(self, n_populations=2, n_refs=10):
        """
        Use Gap Statistic to find natural breaks in distribution.
        
        Gap = E[log(W_k)] - log(W_k)
        where W_k is within-cluster sum of squares
        
        Returns:
        --------
        dict with boundaries based on largest gap
        """
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            print("⚠️ scikit-learn not available for Gap Statistic, skipping")
            return None
        
        feh_reshaped = self.feh.reshape(-1, 1)
        
        # Test different k values (1 to n_populations)
        gaps = []
        Wks = []
        
        for k in range(1, n_populations + 1):
            # Fit K-means
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(feh_reshaped)
            Wk = kmeans.inertia_
            Wks.append(Wk)
            
            # Generate reference uniform distribution
            ref_Wks = []
            for _ in range(n_refs):
                ref_data = np.random.uniform(self.feh.min(), self.feh.max(), 
                                             self.n_stars).reshape(-1, 1)
                ref_kmeans = KMeans(n_clusters=k, random_state=42, n_init=5)
                ref_kmeans.fit(ref_data)
                ref_Wks.append(ref_kmeans.inertia_)
            
            gap = np.mean(np.log(ref_Wks)) - np.log(Wk)
            gaps.append(gap)
        
        # Find largest gap
        k_opt = np.argmax(gaps) + 1
        
        # If optimal k is smaller than requested, use it; otherwise use requested
        actual_k = min(k_opt, n_populations)
        
        # Refit with optimal k
        kmeans_final = KMeans(n_clusters=actual_k, random_state=42, n_init=10)
        kmeans_final.fit(feh_reshaped)
        centers = np.sort(kmeans_final.cluster_centers_.flatten())
        
        boundaries = []
        for i in range(len(centers) - 1):
            boundary = (centers[i] + centers[i+1]) / 2
            boundaries.append(boundary)
        
        result = {
            'method': 'Gap Statistic',
            'boundaries': boundaries,
            'centers': centers,
            'gaps': gaps,
            'k_optimal': actual_k,
            'n_populations': actual_k,
            'boundaries_str': f"[{', '.join([f'{b:.3f}' for b in boundaries])}]"
        }
        
        return result
    
    # ========== METHOD 4: KDE + PEAKS ==========
    
    def find_populations_kde_peaks(self, n_populations=2, bandwidth='scott'):
        """
        Use Kernel Density Estimation + peak detection.
        
        Finds peaks in KDE distribution and uses valleys as boundaries.
        
        Returns:
        --------
        dict with boundaries at valley points
        """
        # Fit KDE
        kde = gaussian_kde(self.feh, bw_method=bandwidth)
        
        # Evaluate on fine grid
        feh_grid = np.linspace(self.feh.min(), self.feh.max(), 500)
        density = kde(feh_grid)
        
        # Find peaks
        peaks, _ = find_peaks(density, height=0)
        valleys, _ = find_peaks(-density, height=0)  # Negative for valleys
        
        # Use valleys as boundaries (or midpoints if not enough valleys)
        if len(valleys) >= n_populations - 1:
            # Use actual valleys
            valley_densities = density[valleys]
            sorted_valley_indices = np.argsort(valley_densities)[:n_populations-1]
            boundaries = sorted(feh_grid[valleys[sorted_valley_indices]])
        else:
            # Fallback: divide into equal-width bins
            boundaries = np.linspace(self.feh.min(), self.feh.max(), n_populations + 1)[1:-1]
        
        result = {
            'method': 'KDE + Peak Detection',
            'boundaries': list(boundaries),
            'n_peaks': len(peaks),
            'n_valleys': len(valleys),
            'n_populations': n_populations,
            'boundaries_str': f"[{', '.join([f'{b:.3f}' for b in boundaries])}]",
            'kde_grid': feh_grid,
            'kde_density': density
        }
        
        return result
    
    # ========== METHOD 5: BIMODALITY COEFFICIENT ==========
    
    def find_populations_bimodality_test(self, n_populations=2):
        """
        Test for bimodality using Hartigan's Dip Test & Bimodality Coefficient.
        
        Returns:
        --------
        dict with test results and suggested boundaries
        """
        # Bimodality Coefficient (BC)
        n = len(self.feh)
        g = stats.skew(self.feh)
        k = stats.kurtosis(self.feh, fisher=True)  # Excess kurtosis
        
        BC = (g**2 + 1) / (k + 3 * ((n-1)**2) / ((n-2)*(n-3)))
        
        # Critical value for BC (unimodal threshold ≈ 0.555)
        BC_critical = 0.555
        is_bimodal = BC > BC_critical
        
        # Attempt simple split at median
        median = np.median(self.feh)
        boundaries = [median] if n_populations == 2 else [np.percentile(self.feh, 33), np.percentile(self.feh, 67)]
        
        result = {
            'method': 'Bimodality Coefficient Test',
            'BC': BC,
            'BC_critical': BC_critical,
            'is_bimodal': is_bimodal,
            'boundaries': boundaries,
            'n_populations': n_populations,
            'boundaries_str': f"[{', '.join([f'{b:.3f}' for b in boundaries])}]",
            'interpretation': "Likely bimodal" if is_bimodal else "Likely unimodal"
        }
        
        return result
    
    # ========== MAIN INTERFACE ==========
    
    def investigate_all_methods(self, n_populations=2, plot=True):
        """
        Try all methods and compare results.
        
        Returns:
        --------
        dict with results from all methods
        """
        print(f"\n{'='*70}")
        print(f"🔬 INVESTIGATING {n_populations}-POPULATION SPLIT")
        print(f"{'='*70}\n")
        
        results = {}
        
        # Method 1: GMM
        print("1️⃣  Gaussian Mixture Model (GMM)...")
        gmm_result = self.find_populations_gmm(n_populations)
        if gmm_result:
            results['gmm'] = gmm_result
            print(f"   ✓ Boundaries: {gmm_result['boundaries_str']}")
            print(f"   ✓ Centers: {[f'{c:.3f}' for c in gmm_result['centers']]}")
            print(f"   ✓ Populations: {np.round(100*gmm_result['weights'], 1)}%")
        
        # Method 2: K-means
        print("\n2️⃣  K-means Clustering...")
        kmeans_result = self.find_populations_kmeans(n_populations)
        if kmeans_result:
            results['kmeans'] = kmeans_result
            print(f"   ✓ Boundaries: {kmeans_result['boundaries_str']}")
            print(f"   ✓ Centers: {[f'{c:.3f}' for c in kmeans_result['centers']]}")
        
        # Method 3: Gap Statistic
        print("\n3️⃣  Gap Statistic...")
        gap_result = self.find_populations_gap_statistic(n_populations, n_refs=10)
        if gap_result:
            results['gap'] = gap_result
            print(f"   ✓ Boundaries: {gap_result['boundaries_str']}")
            print(f"   ✓ Optimal k: {gap_result['k_optimal']}")
        
        # Method 4: KDE + Peaks
        print("\n4️⃣  KDE + Peak Detection...")
        kde_result = self.find_populations_kde_peaks(n_populations, bandwidth='scott')
        if kde_result:
            results['kde'] = kde_result
            print(f"   ✓ Boundaries: {kde_result['boundaries_str']}")
            print(f"   ✓ Peaks found: {kde_result['n_peaks']}, Valleys: {kde_result['n_valleys']}")
        
        # Method 5: Bimodality Test
        print("\n5️⃣  Bimodality Coefficient Test...")
        bc_result = self.find_populations_bimodality_test(n_populations)
        if bc_result:
            results['bc'] = bc_result
            print(f"   ✓ BC = {bc_result['BC']:.4f} (critical: {bc_result['BC_critical']:.4f})")
            print(f"   ✓ {bc_result['interpretation']}")
            print(f"   ✓ Suggested boundaries: {bc_result['boundaries_str']}")
        
        # Plotting
        if plot:
            self._plot_comparison(results, n_populations)
        
        print(f"\n{'='*70}")
        print("📊 SUMMARY OF BOUNDARIES:\n")
        for method, res in results.items():
            if 'boundaries_str' in res:
                print(f"   {method:8s}: {res['boundaries_str']}")
        print(f"{'='*70}\n")
        
        return results
    
    def find_populations(self, n_populations=2, method='auto'):
        """
        Find population boundaries using specified method.
        
        Parameters:
        -----------
        n_populations : int
            2 or 3
        method : str
            'gmm' / 'kmeans' / 'gap' / 'kde' / 'bc' / 'auto' (best of all)
        
        Returns:
        --------
        list of boundaries
        """
        if n_populations not in [2, 3]:
            raise ValueError("n_populations must be 2 or 3")
        
        methods_map = {
            'gmm': self.find_populations_gmm,
            'kmeans': self.find_populations_kmeans,
            'gap': self.find_populations_gap_statistic,
            'kde': self.find_populations_kde_peaks,
            'bc': self.find_populations_bimodality_test,
        }
        
        if method == 'auto':
            # Try all, return consensus
            results = self.investigate_all_methods(n_populations, plot=False)
            
            # Extract boundaries from each successful method
            all_boundaries = []
            for method_name, res in results.items():
                if 'boundaries' in res and res['boundaries']:
                    all_boundaries.append(res['boundaries'])
            
            if not all_boundaries:
                raise ValueError("All methods failed!")
            
            # Average boundaries across methods
            n_boundaries = len(all_boundaries[0])
            consensus_boundaries = []
            for i in range(n_boundaries):
                boundary_values = [b[i] for b in all_boundaries if i < len(b)]
                consensus_boundaries.append(np.median(boundary_values))
            
            return sorted(consensus_boundaries)
        
        else:
            if method not in methods_map:
                raise ValueError(f"Unknown method: {method}")
            
            result = methods_map[method](n_populations)
            if result is None:
                raise ValueError(f"Method {method} failed!")
            
            return result['boundaries']
    
    def split_by_boundaries(self, boundaries):
        """
        Create population masks based on boundaries.
        
        Parameters:
        -----------
        boundaries : list
            Boundary values between populations
        
        Returns:
        --------
        dict of population masks and info
        """
        boundaries = sorted(boundaries)
        n_pops = len(boundaries) + 1
        
        populations = {}
        
        # Add -inf and +inf as outer boundaries
        all_boundaries = [-np.inf] + boundaries + [np.inf]
        
        for pop_id in range(n_pops):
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
                'feh_median': float(np.median(feh_pop)),
                'feh_std': float(np.std(feh_pop)),
                'n_stars': int(n_stars),
                'fraction': float(n_stars / len(self.feh)),
                'label': f'Pop {pop_id}: [{lo:.2f}, {hi:.2f})'
            }
        
        return populations
    
    def _plot_comparison(self, results, n_populations):
        """
        Visualize all methods on same figure.
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Metallicity Population Boundaries: {n_populations}-Population Comparison',
                     fontsize=14, fontweight='bold')
        axes = axes.flatten()
        
        # Plot 1: Histogram with all boundaries
        ax = axes[0]
        ax.hist(self.feh, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        for (method, res), color in zip(results.items(), colors):
            if 'boundaries' in res and res['boundaries']:
                for b in res['boundaries']:
                    ax.axvline(b, linestyle='--', linewidth=2, alpha=0.7, color=color, label=method)
        
        ax.set_xlabel('[Fe/H] [dex]')
        ax.set_ylabel('N stars')
        ax.set_title('All Boundaries')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        
        # Plot 2-6: Individual method results
        method_list = list(results.keys())
        for idx, method in enumerate(method_list[:5]):
            ax = axes[idx + 1]
            res = results[method]
            
            # Histogram
            ax.hist(self.feh, bins=30, alpha=0.6, color='steelblue', edgecolor='black')
            
            # Boundaries
            if 'boundaries' in res and res['boundaries']:
                for b in res['boundaries']:
                    ax.axvline(b, linestyle='--', linewidth=2.5, color='red', alpha=0.8)
            
            # KDE if available
            if method == 'kde' and 'kde_grid' in res:
                ax2 = ax.twinx()
                ax2.plot(res['kde_grid'], res['kde_density'], 'g-', linewidth=2, alpha=0.7, label='KDE')
                ax2.set_ylabel('Density', color='g')
                ax2.tick_params(axis='y', labelcolor='g')
            
            ax.set_xlabel('[Fe/H] [dex]')
            ax.set_ylabel('N stars')
            ax.set_title(f'{method.upper()}: {res.get("boundaries_str", "N/A")}')
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    
    print("""
╔════════════════════════════════════════════════════╗
║   Automatic Metallicity Population Finder         ║
╚════════════════════════════════════════════════════╝

EXAMPLE: Finding optimal 2-population boundaries

""")
    
    # Create synthetic example (bimodal distribution)
    np.random.seed(42)
    feh_pop1 = np.random.normal(-1.3, 0.25, 80)    # Older, metal-poor
    feh_pop2 = np.random.normal(-0.8, 0.20, 120)   # Younger, metal-rich
    feh_synthetic = np.concatenate([feh_pop1, feh_pop2])
    
    print(f"Synthetic data: {len(feh_synthetic)} stars")
    print(f"  True Pop 1: {len(feh_pop1)} stars @ [Fe/H] = {np.mean(feh_pop1):.2f} ± {np.std(feh_pop1):.2f}")
    print(f"  True Pop 2: {len(feh_pop2)} stars @ [Fe/H] = {np.mean(feh_pop2):.2f} ± {np.std(feh_pop2):.2f}\n")
    
    # Initialize finder
    finder = PopulationFinder(feh_synthetic)
    
    # Investigate all methods
    print("="*70)
    print("INVESTIGATING 2-POPULATION SPLIT:")
    print("="*70)
    results = finder.investigate_all_methods(n_populations=2, plot=True)
    
    # Find boundaries using consensus
    boundaries_2pop = finder.find_populations(n_populations=2, method='auto')
    print(f"\n✅ CONSENSUS BOUNDARIES (2 populations):\n   {boundaries_2pop}\n")
    
    # Split data
    populations = finder.split_by_boundaries(boundaries_2pop)
    print("Population breakdown:")
    for pop_id, pop_info in populations.items():
        print(f"\n{pop_info['label']}")
        print(f"  [Fe/H]: {pop_info['feh_mean']:.3f} ± {pop_info['feh_std']:.3f} dex")
        print(f"  N = {pop_info['n_stars']} stars ({100*pop_info['fraction']:.1f}%)")
    
    # Compare with 3-population split
    print("\n" + "="*70)
    print("INVESTIGATING 3-POPULATION SPLIT:")
    print("="*70)
    results_3pop = finder.investigate_all_methods(n_populations=3, plot=True)
