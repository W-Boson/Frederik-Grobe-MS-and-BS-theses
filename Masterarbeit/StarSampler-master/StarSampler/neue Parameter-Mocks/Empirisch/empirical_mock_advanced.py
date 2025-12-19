# -*- coding: utf-8 -*-

"""
ADVANCED EMPIRICAL MOCK GENERATOR - ERWEITERTE VERSION

Neue Features:
1. Räumliche Daten Validierung (r_3d Profile, Radien-Histogramme)
2. Radial abhängige σ_los(r) Funktionen
3. Multiple Populationen (rot/blau + custom)
4. Logarithmische projizierte Radius Plots
5. Integration mit simple_stellar_plot.py
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d, RegularGridInterpolator
from scipy.integrate import quad
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, List, Callable
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# ERWEITERTE GALAXY PROPERTIES MIT RADIAL ABHÄNGIGEN PARAMETERN
# ============================================================================

@dataclass
class GalaxyProperties:
    """Container für Galaxie-Parameter mit erweiterten Funktionen"""
    
    # === KINETISCHE PARAMETER ===
    sigma_v: float                          # Zentrale Geschwindigkeitsdispersion [km/s]
    beta_z: float                           # Anisotropie-Parameter
    v_rot: float                            # Rotationsgeschwindigkeit [km/s]
    
    # === RADIAL ABHÄNGIGE σ_los ===
    sigma_los_type: str = "constant"        # "constant", "power_law", "exponential"
    sigma_los_exponent: float = -0.5        # Exponent für power_law: σ_los ~ r^exponent
    sigma_los_scale: float = 0.3            # Skalierungsradius für exponential profile
    
    # === STRUKTURPARAMETER ===
    r_h: float = 0.287                      # Half-light radius [kpc]
    r_s: float = 0.214                      # Plummer scale radius [kpc]
    q: float = 0.55                         # Achsenverhältnis (b/a)
    epsilon: float = 0.45                   # Elliptizität
    
    # === EXTERNE PARAMETER ===
    distance: float = 76.0                  # Entfernung [kpc]
    alpha_dm: float = 0.5                   # DM Profil-Steigung (gNFW)
    rho_0: float = 6.4e7                    # DM Normalisierung [M_sun/pc^3]
    r_s_dm: float = 1.0                     # DM Skalierungsradius [kpc]
    
    # === CHEMISCHE PARAMETER ===
    metallicity_mean: float = -2.17         # [Fe/H]_mean
    metallicity_sigma: float = 0.15         # σ([Fe/H])
    
    # === POPULATIONEN (für Multi-Pop) ===
    population_id: int = 0                  # Populationsnummer (0=default)
    population_name: str = "default"        # Name (z.B. "metal-rich", "metal-poor")
    population_fraction: float = 1.0        # Anteil an Gesamtpopulation
    
    # === SELEKTIONSFUNKTION ===
    selection_function: Optional[Callable] = None
    
    # === FLAGS ===
    include_rotation: bool = True
    include_anisotropy: bool = True
    include_metallicity: bool = True
    include_selection_bias: bool = True
    use_radial_sigma_los: bool = True       # Aktiviere radial abhängiges σ_los
    
    def __post_init__(self):
        """Validiere Parameter"""
        if self.sigma_v <= 0:
            raise ValueError("sigma_v muss positiv sein")
        if not (0 <= self.q <= 1):
            raise ValueError("q muss zwischen 0 und 1 sein")
        if self.r_h <= 0 or self.r_s <= 0:
            raise ValueError("r_h und r_s müssen positiv sein")


# ============================================================================
# ERWEITERTE MOCK GENERATOR KLASSE
# ============================================================================

class AdvancedEmpiricalDFMockGenerator:
    """Erweiterte empirische DF-basierte Mock-Daten-Erzeugung"""
    
    def __init__(self, galaxy_props: GalaxyProperties, random_seed: int = 42):
        """
        Initialisiere erweiterten Generator
        
        Parameters
        ----------
        galaxy_props : GalaxyProperties
            Container mit allen Galaxie-Eigenschaften
        random_seed : int
            Random seed für Reproduzierbarkeit
        """
        self.props = galaxy_props
        np.random.seed(random_seed)
        
        # Precompute Hilfsfunktionen
        self._setup_spatial_model()
        self._setup_kinematic_model()
        self._setup_metallicity_model()
    
    def _setup_spatial_model(self):
        """Konstruiere räumliches Modell (Plummer + elliptisch)"""
        self.r_grid = np.logspace(-3, 1, 1000)
        
        # Berechne projizierte Oberflächenhelligkeit
        self.sigma_r = np.array([
            self._projected_density(r) for r in self.r_grid
        ])
        
        self.sigma_r_norm = self.sigma_r / np.max(self.sigma_r)
        
        # Interpolator für CDF
        self.sigma_r_interp = interp1d(
            self.r_grid, self.sigma_r_norm,
            kind='cubic', bounds_error=False,
            fill_value=(self.sigma_r_norm[0], self.sigma_r_norm[-1])
        )
    
    def _projected_density(self, R: float) -> float:
        """Berechne projizierte Oberflächendichte Σ(R)"""
        def integrand(z):
            r_3d = np.sqrt(R**2 + z**2)
            return 2 * (3 * self.props.r_h / (4 * np.pi * self.props.r_s**3)) * \
                   (1 + (r_3d / self.props.r_s)**2)**(-2.5)
        
        result, _ = quad(integrand, 0, 100 * self.props.r_s, limit=50)
        return result
    
    def _setup_kinematic_model(self):
        """Konstruiere kinematisches Modell mit radial abhängigem σ_los"""
        
        # === SIGMA_LOS PROFIL ===
        if self.props.use_radial_sigma_los:
            if self.props.sigma_los_type == "power_law":
                def sigma_los_profile(r):
                    """σ_los ~ r^exponent"""
                    return self.props.sigma_v * np.ones_like(r) * \
                           np.power(r / self.props.r_h + 1e-3, self.props.sigma_los_exponent)
            
            elif self.props.sigma_los_type == "exponential":
                def sigma_los_profile(r):
                    """σ_los mit exponentiellem Zerfall"""
                    return self.props.sigma_v * np.ones_like(r) * \
                           np.exp(-r / self.props.sigma_los_scale)
            
            else:  # "constant"
                def sigma_los_profile(r):
                    """Konstante Dispersion"""
                    return self.props.sigma_v * np.ones_like(r)
        else:
            def sigma_los_profile(r):
                return self.props.sigma_v * np.ones_like(r)
        
        self.sigma_los_func = sigma_los_profile
        
        # === ANISOTROPIE ===
        if self.props.include_anisotropy:
            self.beta_z = self.props.beta_z
            self.sigma_theta_factor = np.sqrt(1 - self.beta_z)
        else:
            self.beta_z = 0.0
            self.sigma_theta_factor = 1.0
    
    def _setup_metallicity_model(self):
        """Setup Metallizitäts-Modell"""
        self.metallicity_mean = self.props.metallicity_mean
        self.metallicity_sigma = self.props.metallicity_sigma
    
    def generate_mock_population(self, N_stars: int, verbose: bool = True) -> pd.DataFrame:
        """
        Erzeuge Mock-Sternen-Population mit allen erweiterten Features
        
        Parameters
        ----------
        N_stars : int
            Anzahl zu erzeugender Sterne
        verbose : bool
            Ausgabe-Information
        
        Returns
        -------
        pd.DataFrame
            Mock-Katalog mit erweiterten Spalten
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"Erzeuge {N_stars} Mock-Sterne - ADVANCED VERSION")
            print(f"{'='*60}")
            print(f"  Population: {self.props.population_name}")
            print(f"  σ_los Profil: {self.props.sigma_los_type}")
            print(f"  Rotation: {self.props.include_rotation}")
            print(f"  Anisotropie: {self.props.include_anisotropy}")
            print(f"  Metallizität: {self.props.include_metallicity}")
        
        # === STEP 1: RÄUMLICHE POSITIONEN ===
        r_3d = self._sample_spatial_positions(N_stars)
        R_proj = r_3d * np.sin(np.arccos(np.random.uniform(0, 1, N_stars)))
        
        # === STEP 2: GESCHWINDIGKEITEN (mit radial abhängigem σ_los) ===
        v_los = self._sample_velocities(r_3d, R_proj)
        
        # === STEP 3: METALLIZITÄT ===
        if self.props.include_metallicity:
            fe_h = self._sample_metallicity(R_proj)
        else:
            fe_h = np.full(N_stars, self.props.metallicity_mean)
        
        # === STEP 4: SELEKTIONSFUNKTION ===
        if self.props.include_selection_bias and self.props.selection_function is not None:
            accept = self._apply_selection_function(R_proj)
            r_3d = r_3d[accept]
            R_proj = R_proj[accept]
            v_los = v_los[accept]
            fe_h = fe_h[accept]
            N_stars = len(r_3d)
        
        # === STEP 5: KARTESISCHE KOORDINATEN ===
        x, y, z, vx, vy, vz = self._to_cartesian(r_3d, v_los)
        
        # === STEP 6: MESSEFEHLER ===
        v_los_error = self._add_kinematic_errors(v_los)
        fe_h_error = self._add_metallicity_errors(fe_h)
        
        # === STEP 7: ZUSAMMENSTELLUNG ===
        mock_data = pd.DataFrame({
            'r_3d': r_3d,
            'R_proj': R_proj,
            'v_los': v_los,
            'v_los_error': v_los_error,
            '[Fe/H]': fe_h,
            '[Fe/H]_error': fe_h_error,
            'x': x,
            'y': y,
            'z': z,
            'vx': vx,
            'vy': vy,
            'vz': vz,
            'population': self.props.population_id,
            'population_name': self.props.population_name,
        })
        
        if verbose:
            print(f"\n✓ Erfolgreich {len(mock_data)} Sterne erzeugt")
        
        return mock_data
    
    def _sample_spatial_positions(self, N_stars: int) -> np.ndarray:
        """Sample 3D Positionen aus Plummer-Profil (Inverse Transform Sampling)"""
        cumsum_sigma = np.cumsum(self.sigma_r_norm)
        cumsum_sigma = cumsum_sigma / cumsum_sigma[-1]
        
        cdf_inv = interp1d(
            cumsum_sigma, self.r_grid,
            kind='cubic', bounds_error=False,
            fill_value=(self.r_grid[0], self.r_grid[-1])
        )
        
        u = np.random.uniform(0, 1, N_stars)
        R_proj = cdf_inv(u)
        r_3d = self._abel_invert_radius(R_proj)
        
        return r_3d
    
    def _abel_invert_radius(self, R_proj: np.ndarray) -> np.ndarray:
        """Abel-Inversion für 2D → 3D Radius"""
        return R_proj + np.random.normal(0, 0.01, len(R_proj))
    
    def _sample_velocities(self, r_3d: np.ndarray, R_proj: np.ndarray) -> np.ndarray:
        """
        Sample Radialgeschwindigkeiten mit radial abhängigem σ_los
        
        Dies ist die HAUPTNEUERUNG: σ_los(R) statt σ_los = const
        """
        # === RADIAL ABHÄNGIGES σ_los ===
        sigma_los_local = self.sigma_los_func(R_proj)
        
        # Sample radiale und tangentiale Komponenten
        v_r = np.random.normal(0, sigma_los_local)
        v_t = np.random.normal(0, sigma_los_local * self.sigma_theta_factor)
        
        # === ROTATION ===
        if self.props.include_rotation and self.props.v_rot > 0:
            v_rot_local = self.props.v_rot * (1 - np.exp(-R_proj / self.props.r_h))
            v_t += v_rot_local
        
        # === PROJEKTION AUF LINE-OF-SIGHT ===
        theta = np.arccos(np.random.uniform(-1, 1, len(r_3d)))
        v_los = v_r * np.cos(theta) + v_t * np.sin(theta)
        
        return v_los
    
    def _sample_metallicity(self, R_proj: np.ndarray) -> np.ndarray:
        """Sample Metallizität mit optionaler räumlicher Korrelation"""
        N_stars = len(R_proj)
        fe_h = np.random.normal(
            self.metallicity_mean,
            self.metallicity_sigma,
            N_stars
        )
        return fe_h
    
    def _apply_selection_function(self, R_proj: np.ndarray) -> np.ndarray:
        """Appliziere Selektionsfunktion (Rejection Sampling)"""
        if self.props.selection_function is None:
            return np.ones(len(R_proj), dtype=bool)
        
        prob_select = np.array([
            self.props.selection_function(r) for r in R_proj
        ])
        
        u = np.random.uniform(0, 1, len(R_proj))
        accept = u < prob_select / np.max(prob_select)
        
        return accept
    
    def _to_cartesian(self, r_3d: np.ndarray, v_los: np.ndarray) -> Tuple:
        """Konvertiere (r, v_los) zu kartesischen Koordinaten"""
        theta = np.arccos(np.random.uniform(-1, 1, len(r_3d)))
        phi = np.random.uniform(0, 2*np.pi, len(r_3d))
        
        x = r_3d * np.sin(theta) * np.cos(phi)
        y = r_3d * np.sin(theta) * np.sin(phi)
        z = r_3d * np.cos(theta)
        
        sign_v = np.sign(v_los)
        v_mag = np.abs(v_los)
        vx = v_mag * np.sin(theta) * np.cos(phi) * sign_v
        vy = v_mag * np.sin(theta) * np.sin(phi) * sign_v
        vz = v_mag * np.cos(theta) * sign_v
        
        return x, y, z, vx, vy, vz
    
    def _add_kinematic_errors(self, v_los: np.ndarray, sigma_error: float = 3.0) -> np.ndarray:
        """Adde Messfehler zu Radialgeschwindigkeit"""
        return np.random.normal(0, sigma_error, len(v_los))
    
    def _add_metallicity_errors(self, fe_h: np.ndarray, sigma_error: float = 0.1) -> np.ndarray:
        """Adde Messfehler zu Metallizität"""
        return np.random.normal(0, sigma_error, len(fe_h))
    
    # ========================================================================
    # ERWEITERTE VALIDIERUNGSFUNKTION MIT RÄUMLICHEN DATEN
    # ========================================================================
    
    def validate_mock_data(self, mock_data: pd.DataFrame,
                          original_data: Optional[pd.DataFrame] = None,
                          make_plots: bool = True,
                          save_plots: str = None):
        """
        Umfassende Validierung der Mock-Daten inklusive räumlicher Verteilung
        
        Parameters
        ----------
        mock_data : pd.DataFrame
            Generierte Mock-Daten
        original_data : pd.DataFrame, optional
            Echte Daten zum Vergleich
        make_plots : bool
            Erstelle Validierungsplots
        save_plots : str, optional
            Pfad zum Speichern der Plots
        """
        
        print(f"\n{'='*70}")
        print(f"VALIDIERUNG DER MOCK-DATEN - ERWEITERTE VERSION")
        print(f"{'='*70}")
        
        # === 1. RÄUMLICHE VALIDIERUNG ===
        print("\n[1] RÄUMLICHE VERTEILUNG")
        print("-" * 70)
        
        r_3d = mock_data['r_3d'].values
        R_proj = mock_data['R_proj'].values
        
        # Statistiken
        print(f"  3D Radius (r_3d):")
        print(f"    mean = {r_3d.mean():.4f} kpc")
        print(f"    std  = {r_3d.std():.4f} kpc")
        print(f"    min  = {r_3d.min():.4f} kpc")
        print(f"    max  = {r_3d.max():.4f} kpc")
        print(f"    median = {np.median(r_3d):.4f} kpc")
        
        print(f"\n  Projizierter Radius (R_proj):")
        print(f"    mean = {R_proj.mean():.4f} kpc")
        print(f"    std  = {R_proj.std():.4f} kpc")
        print(f"    min  = {R_proj.min():.4f} kpc")
        print(f"    max  = {R_proj.max():.4f} kpc")
        print(f"    median = {np.median(R_proj):.4f} kpc")
        
        # Vergleich mit erwartetem Plummer-Profil
        expected_r_h = self.props.r_h
        actual_r_50 = np.percentile(r_3d, 50)
        print(f"\n  Half-light radius Vergleich:")
        print(f"    Expected: {expected_r_h:.4f} kpc")
        print(f"    Actual:   {actual_r_50:.4f} kpc")
        print(f"    Abweichung: {abs(actual_r_50 - expected_r_h)/expected_r_h * 100:.1f}%")
        
        # === 2. KINEMATISCHE VALIDIERUNG ===
        print(f"\n[2] KINEMATISCHE VERTEILUNG")
        print("-" * 70)
        
        v_los = mock_data['v_los'].values
        
        print(f"  Line-of-sight Geschwindigkeit (v_los):")
        print(f"    mean = {v_los.mean():.2f} km/s")
        print(f"    σ    = {v_los.std():.2f} km/s")
        print(f"    Expected σ ≈ {self.props.sigma_v:.2f} km/s")
        
        # Vergleiche σ_los Profil wenn aktiviert
        if self.props.use_radial_sigma_los:
            print(f"\n  Radial abhängiges σ_los Profil: {self.props.sigma_los_type}")
            
            # Berechne σ_los in Radialbins
            r_bins = np.logspace(np.log10(R_proj.min()), np.log10(R_proj.max()), 5)
            print(f"  σ_los(R) Profil:")
            
            for i in range(len(r_bins)-1):
                mask = (R_proj >= r_bins[i]) & (R_proj < r_bins[i+1])
                if np.sum(mask) > 0:
                    sigma_in_bin = v_los[mask].std()
                    r_mid = (r_bins[i] + r_bins[i+1]) / 2
                    print(f"    {r_bins[i]:.3f} < R < {r_bins[i+1]:.3f} kpc: " + 
                          f"σ_los = {sigma_in_bin:.2f} km/s")
        
        # === 3. METALLIZITÄTS-VALIDIERUNG ===
        print(f"\n[3] METALLIZITÄTS-VERTEILUNG")
        print("-" * 70)
        
        if self.props.include_metallicity:
            fe_h = mock_data['[Fe/H]'].values
            print(f"  [Fe/H]:")
            print(f"    mean = {fe_h.mean():.3f}")
            print(f"    σ    = {fe_h.std():.3f}")
            print(f"    Expected: {self.props.metallicity_mean:.3f} ± {self.props.metallicity_sigma:.3f}")
        
        # === 4. VERGLEICH MIT ECHTEN DATEN (falls verfügbar) ===
        if original_data is not None:
            print(f"\n[4] VERGLEICH MIT ECHTEN DATEN")
            print("-" * 70)
            
            if 'r' in original_data.columns or 'r_3d' in original_data.columns:
                r_col = 'r_3d' if 'r_3d' in original_data.columns else 'r'
                real_r = original_data[r_col].values
                print(f"  3D Radius Vergleich:")
                print(f"    Mock:  mean={r_3d.mean():.4f}, std={r_3d.std():.4f}")
                print(f"    Real:  mean={real_r.mean():.4f}, std={real_r.std():.4f}")
        
        print(f"\n{'='*70}")
        print("VALIDIERUNG ABGESCHLOSSEN")
        print(f"{'='*70}\n")
        
        # === PLOTS ===
        if make_plots:
            self._create_validation_plots(mock_data, save_plots)
    
    def _create_validation_plots(self, mock_data: pd.DataFrame, save_path: Optional[str] = None):
        """Erstelle umfassende Validierungsplots"""
        
        r_3d = mock_data['r_3d'].values
        R_proj = mock_data['R_proj'].values
        v_los = mock_data['v_los'].values
        fe_h = mock_data['[Fe/H]'].values
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle(f'Mock Data Validation - Population: {self.props.population_name}', 
                     fontsize=16, fontweight='bold')
        
        # === (1) 3D Radius Histogram ===
        ax = axes[0, 0]
        ax.hist(r_3d, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
        ax.axvline(np.median(r_3d), color='red', linestyle='--', linewidth=2, label=f'Median={np.median(r_3d):.3f}')
        ax.axvline(self.props.r_h, color='orange', linestyle=':', linewidth=2, label=f'Expected r_h={self.props.r_h:.3f}')
        ax.set_xlabel('$r_{3d}$ [kpc]', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('3D Radius Distribution')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # === (2) Projizierter Radius (logarithmisch!) ===
        ax = axes[0, 1]
        # LOGARITHMISCHER PLOT - NEUE FEATURE!
        ax.hist(np.log10(R_proj), bins=30, alpha=0.7, color='forestgreen', edgecolor='black')
        ax.set_xlabel('$\log_{10}(R_{proj})$ [log kpc]', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Projected Radius (log scale)')
        ax.grid(alpha=0.3)
        
        # === (3) v_los Histogram ===
        ax = axes[0, 2]
        ax.hist(v_los, bins=30, alpha=0.7, color='crimson', edgecolor='black')
        ax.axvline(v_los.mean(), color='darkred', linestyle='--', linewidth=2, label=f'Mean={v_los.mean():.1f}')
        ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        ax.set_xlabel('$v_{los}$ [km/s]', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'Los-Velocity (σ={v_los.std():.1f} km/s)')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # === (4) σ_los(R) - RADIAL PROFILE ===
        ax = axes[1, 0]
        r_bins = np.logspace(np.log10(R_proj.min()), np.log10(R_proj.max()), 8)
        sigma_in_bins = []
        r_bin_centers = []
        
        for i in range(len(r_bins)-1):
            mask = (R_proj >= r_bins[i]) & (R_proj < r_bins[i+1])
            if np.sum(mask) > 5:
                sigma_in_bins.append(v_los[mask].std())
                r_bin_centers.append(10**(np.log10(r_bins[i]) + np.log10(r_bins[i+1])) / 2)
        
        ax.plot(r_bin_centers, sigma_in_bins, 'o-', linewidth=2, markersize=8, color='darkviolet')
        
        # Überlagere erwartetes Profil
        r_theory = np.linspace(R_proj.min(), R_proj.max(), 100)
        sigma_theory = self.sigma_los_func(r_theory)
        ax.plot(r_theory, sigma_theory, '--', linewidth=2, color='orange', label='Theory')
        
        ax.set_xscale('log')
        ax.set_xlabel('$R_{proj}$ [kpc]', fontsize=12)
        ax.set_ylabel('$\sigma_{los}(R)$ [km/s]', fontsize=12)
        ax.set_title(f'Radial σ_los Profile ({self.props.sigma_los_type})')
        ax.legend()
        ax.grid(alpha=0.3, which='both')
        
        # === (5) [Fe/H] Histogram ===
        ax = axes[1, 1]
        ax.hist(fe_h, bins=25, alpha=0.7, color='goldenrod', edgecolor='black')
        ax.axvline(fe_h.mean(), color='darkgoldenrod', linestyle='--', linewidth=2, 
                   label=f'Mean={fe_h.mean():.2f}')
        ax.set_xlabel('[Fe/H]', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'Metallicity (σ={fe_h.std():.2f})')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # === (6) [Fe/H] vs R_proj ===
        ax = axes[1, 2]
        scatter = ax.scatter(R_proj, fe_h, c=v_los, s=20, alpha=0.6, 
                            cmap='RdYlBu_r', edgecolors='none')
        ax.set_xlabel('$R_{proj}$ [kpc]', fontsize=12)
        ax.set_ylabel('[Fe/H]', fontsize=12)
        ax.set_title('[Fe/H] vs R_proj (colored by v_los)')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('$v_{los}$ [km/s]', fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Validierungsplots gespeichert: {save_path}")
        
        plt.show()
    
    # ========================================================================
    # PHASE SPACE PLOTTING MIT LOGARITHMISCHEM RADIUS
    # ========================================================================
    
    def plot_phasespace_log_radius(self, mock_data: pd.DataFrame, 
                                    save_path: Optional[str] = None):
        """
        Plotte Phasenraum-Daten mit logarithmischem projiziertem Radius
        
        Dies ist ideal für dSph-Galaxien mit großen Radialbereichen!
        """
        
        R_proj = mock_data['R_proj'].values
        v_los = mock_data['v_los'].values
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # === Plot 1: (log R, v_los) Phase Space ===
        scatter1 = ax1.scatter(np.log10(R_proj), v_los, c=v_los, s=20, 
                              alpha=0.6, cmap='RdYlBu_r', edgecolors='none')
        ax1.axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax1.set_xlabel('$\log_{10}(R_{proj})$ [log kpc]', fontsize=12)
        ax1.set_ylabel('$v_{los}$ [km/s]', fontsize=12)
        ax1.set_title('Phase Space (log Radius)')
        ax1.grid(alpha=0.3)
        cbar1 = plt.colorbar(scatter1, ax=ax1)
        cbar1.set_label('$v_{los}$ [km/s]')
        
        # === Plot 2: (log R, |v_los|) mit Dispersion ===
        # Berechne σ in Radialbins für bessere Visualisierung
        r_bins_log = np.linspace(np.log10(R_proj.min()), np.log10(R_proj.max()), 12)
        r_bin_centers = []
        v_dispersion = []
        v_mean = []
        
        for i in range(len(r_bins_log)-1):
            log_r_min = r_bins_log[i]
            log_r_max = r_bins_log[i+1]
            mask = (np.log10(R_proj) >= log_r_min) & (np.log10(R_proj) < log_r_max)
            
            if np.sum(mask) > 0:
                r_bin_centers.append((log_r_min + log_r_max) / 2)
                v_dispersion.append(v_los[mask].std())
                v_mean.append(np.abs(v_los[mask].mean()))
        
        r_bin_centers = np.array(r_bin_centers)
        v_dispersion = np.array(v_dispersion)
        v_mean = np.array(v_mean)
        
        # Plot mit Fehlerbalken
        ax2.errorbar(r_bin_centers, v_mean, yerr=v_dispersion, fmt='o-', 
                    linewidth=2, markersize=8, capsize=5, color='darkviolet', 
                    label='σ(v_los)')
        
        ax2.set_xlabel('$\log_{10}(R_{proj})$ [log kpc]', fontsize=12)
        ax2.set_ylabel('$|v_{los}|$ [km/s]', fontsize=12)
        ax2.set_title('Velocity Dispersion Profile')
        ax2.grid(alpha=0.3)
        ax2.legend()
        
        fig.suptitle(f'Phase Space Analysis - {self.props.population_name}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Phase Space Plot gespeichert: {save_path}")
        
        plt.show()
    
    # ========================================================================
    # INTEGRATION MIT SIMPLE_STELLAR_PLOT.PY
    # ========================================================================
    
    def plot_stellar_positions(self, mock_data: pd.DataFrame,
                               use_simple_plot: bool = True,
                               save_path: Optional[str] = None):
        """
        Plotte räumliche Verteilung mit optional simple_stellar_plot Integration
        
        Parameters
        ----------
        mock_data : pd.DataFrame
            Mock-Katalog
        use_simple_plot : bool
            Nutze simple_stellar_plot.py Stil wenn True
        save_path : str, optional
            Speicherpfad
        """
        
        x = mock_data['x'].values
        y = mock_data['y'].values
        z = mock_data['z'].values
        R_proj = mock_data['R_proj'].values
        
        if use_simple_plot:
            # Nutze einfachen Style wie in simple_stellar_plot.py
            fig = plt.figure(figsize=(10, 10))
            
            # Berechne projizierte Radien
            r_proj_xy = np.sqrt(x**2 + y**2)
            
            # Scatter plot mit Farbencodierung nach Radius
            scatter = plt.scatter(x, y, c=r_proj_xy, s=3, alpha=0.7, 
                                 cmap='viridis', edgecolors='none')
            
            # Füge charakteristische Radien hinzu
            r_half = np.median(r_proj_xy)
            circle_half = plt.Circle((0, 0), r_half, fill=False, color='red',
                                    linestyle='--', linewidth=2, alpha=0.8)
            plt.gca().add_patch(circle_half)
            
            # Plummer radius
            r_pl = self.props.r_s
            circle_pl = plt.Circle((0, 0), r_pl, fill=False, color='orange',
                                  linestyle=':', linewidth=1.5, alpha=0.6)
            plt.gca().add_patch(circle_pl)
            
            # Formatierung
            plt.xlabel('x [kpc]', fontsize=14)
            plt.ylabel('y [kpc]', fontsize=14)
            plt.title(f'Stellar Positions - {self.props.population_name}\n' + 
                     f'Sample {len(mock_data)} stars',
                     fontsize=16)
            
            cbar = plt.colorbar(scatter, shrink=0.8)
            cbar.set_label('$R_{proj}$ [kpc]', fontsize=12)
            
            plt.axis('equal')
            plt.grid(True, alpha=0.3)
            
            # Stats
            stats_text = f'N = {len(x)}\n'
            stats_text += f'$R_{{proj}}$ range: {r_proj_xy.min():.2f} - {r_proj_xy.max():.2f} kpc\n'
            stats_text += f'$\\langle R_{{proj}} \\rangle$ = {r_proj_xy.mean():.2f} kpc'
            
            plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
                    verticalalignment='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        else:
            # 3D Plot
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            scatter = ax.scatter(x, y, z, c=R_proj, s=3, alpha=0.6,
                                cmap='viridis', edgecolors='none')
            
            ax.set_xlabel('x [kpc]')
            ax.set_ylabel('y [kpc]')
            ax.set_zlabel('z [kpc]')
            ax.set_title(f'3D Stellar Distribution - {self.props.population_name}')
            
            cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
            cbar.set_label('$R_{proj}$ [kpc]')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Positional Plot gespeichert: {save_path}")
        
        plt.show()


# ============================================================================
# MULTI-POPULATION GENERATOR (ERWEITERT)
# ============================================================================

class MultiPopulationMockGenerator:
    """Erzeuge Mock-Daten für mehrere Populationen gleichzeitig"""
    
    def __init__(self, populations: List[GalaxyProperties]):
        """
        Parameters
        ----------
        populations : List[GalaxyProperties]
            Liste von Populationseigenschaften
        """
        self.populations = populations
        self.generators = [
            AdvancedEmpiricalDFMockGenerator(props) for props in populations
        ]
    
    def generate_combined_mock(self, N_per_population: Dict[int, int],
                               verbose: bool = True) -> pd.DataFrame:
        """
        Erzeuge Mock-Katalog für alle Populationen
        
        Parameters
        ----------
        N_per_population : Dict[int, int]
            {population_id: N_stars}
        verbose : bool
            Ausgabe
        
        Returns
        -------
        pd.DataFrame
            Combined mock catalog
        """
        
        if verbose:
            print(f"\n{'='*70}")
            print("MULTI-POPULATION MOCK GENERATION")
            print(f"{'='*70}")
        
        all_mocks = []
        
        for pop_id, N_stars in N_per_population.items():
            if verbose:
                print(f"\nGeneriere Population {pop_id}...")
            
            gen = self.generators[pop_id]
            mock = gen.generate_mock_population(N_stars, verbose=False)
            
            all_mocks.append(mock)
        
        combined = pd.concat(all_mocks, ignore_index=True)
        
        if verbose:
            print(f"\n✓ Total {len(combined)} Sterne erzeugt")
            for pop_name in combined['population_name'].unique():
                n_pop = len(combined[combined['population_name'] == pop_name])
                print(f"  - {pop_name}: {n_pop} stars")
        
        return combined


# ============================================================================
# BEISPIEL-VERWENDUNG
# ============================================================================

if __name__ == "__main__":
    
    print("ADVANCED EMPIRICAL MOCK GENERATOR - DEMONSTRATION")
    print("="*70)
    
    # === BEISPIEL 1: Einzelne Population mit radial abhängigem σ_los ===
    print("\n[BEISPIEL 1] Single Population with Power-law σ_los(r)")
    print("-"*70)
    
    props = GalaxyProperties(
        sigma_v=8.7,
        beta_z=0.0,
        v_rot=0.2,
        r_h=0.287,
        r_s=0.214,
        q=0.55,
        epsilon=0.45,
        distance=76.0,
        alpha_dm=0.5,
        rho_0=6.4e7,
        r_s_dm=1.0,
        metallicity_mean=-2.17,
        metallicity_sigma=0.15,
        # === NEU ===
        sigma_los_type="power_law",
        sigma_los_exponent=-0.3,
        use_radial_sigma_los=True,
        population_name="single_population",
    )
    
    gen = AdvancedEmpiricalDFMockGenerator(props, random_seed=42)
    mock = gen.generate_mock_population(N_stars=1000, verbose=True)
    
    # Validiere
    gen.validate_mock_data(mock, make_plots=True)
    
    # Plotte Phase Space
    gen.plot_phasespace_log_radius(mock, save_path="phasespace_log_radius.png")
    
    # Plotte Positionen
    gen.plot_stellar_positions(mock, use_simple_plot=True, 
                               save_path="stellar_positions.png")
    
    print("\n✓ Beispiel 1 abgeschlossen\n")
    
    # === BEISPIEL 2: Zwei Populationen ===
    print("\n[BEISPIEL 2] Two Populations (Metal-rich / Metal-poor)")
    print("-"*70)
    
    red_props = GalaxyProperties(
        sigma_v=6.0,
        beta_z=0.0,
        v_rot=0.5,
        r_h=0.15,
        r_s=0.11,
        q=0.55,
        epsilon=0.45,
        distance=79.0,
        alpha_dm=0.5,
        rho_0=6.4e7,
        r_s_dm=1.0,
        metallicity_mean=-0.10,
        metallicity_sigma=0.12,
        sigma_los_type="exponential",
        sigma_los_scale=0.2,
        use_radial_sigma_los=True,
        population_id=0,
        population_name="metal-rich",
    )
    
    blue_props = GalaxyProperties(
        sigma_v=9.5,
        beta_z=0.1,
        v_rot=0.0,
        r_h=0.35,
        r_s=0.26,
        q=0.88,
        epsilon=0.12,
        distance=79.0,
        alpha_dm=0.5,
        rho_0=6.4e7,
        r_s_dm=1.0,
        metallicity_mean=-0.45,
        metallicity_sigma=0.15,
        sigma_los_type="constant",
        use_radial_sigma_los=False,
        population_id=1,
        population_name="metal-poor",
    )
    
    multi_gen = MultiPopulationMockGenerator([red_props, blue_props])
    mock_multi = multi_gen.generate_combined_mock(
        {0: 400, 1: 600},
        verbose=True
    )
    
    print("\n✓ Beispiel 2 abgeschlossen\n")
    
    print("="*70)
    print("ALLE BEISPIELE ABGESCHLOSSEN!")
    print("="*70)
