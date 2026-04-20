"""
EXTENDED: EmpiricalDFMockGenerator mit TWO-POPULATION Support

Modelliert zwei getrennte kinematische Populationen mit unterschiedlichen:
- Räumlichen Strukturen (r_h, q)
- Kinematischen Eigenschaften (sigma_r, beta)
- Metallizitätsverteilungen ([Fe/H], σ)

Carina-Beispiel (Walker 2009/2011):
- Metal-rich: zentral, kalt, metallreich
- Metal-poor: ausgedehnt, heiß, metallarm
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')


class PopulationProperties:
    """
    Eigenschaften einer einzelnen stellaren Population
    """
    def __init__(self,
                 name: str = "Population",
                 r_h: float = 0.268,
                 sigma_r: float = 6.6,
                 q: float = 0.67,
                 pa_deg: float = 65,
                 metallicity_mean: float = -2.0,
                 metallicity_sigma: float = 0.35,
                 beta: float = 0.0,
                 fraction: float = 1.0,
                 include_rotation: bool = False,
                 v_rot: float = 0.0,
                 include_metallicity: bool = True,
                 include_anisotropy: bool = True):
        
        self.name = name
        self.r_h = r_h
        self.sigma_r = sigma_r
        self.q = q
        self.pa_rad = np.radians(pa_deg)
        self.pa_deg = pa_deg
        
        # === r_pl aus r_h ===
        factor = (0.5**(-2/3) - 1)**(-0.5)
        self.r_pl = factor * r_h
        
        # Kinematik
        self.beta = beta
        self.include_rotation = include_rotation
        self.v_rot = v_rot
        
        # Metallizität
        self.metallicity_mean = metallicity_mean
        self.metallicity_sigma = metallicity_sigma
        self.include_metallicity = include_metallicity
        
        # Anisotropie
        self.include_anisotropy = include_anisotropy
        
        # Anteil (0 bis 1)
        self.fraction = fraction
        
        print(f"✓ Population '{name}' initialisiert:")
        print(f"  r_pl = {self.r_pl:.6f} kpc (aus r_h = {r_h})")
        print(f"  σ_r = {sigma_r:.1f} km/s, β = {beta:.2f}")
        print(f"  [Fe/H] = {metallicity_mean:.2f} ± {metallicity_sigma:.2f}")
        print(f"  Anteil: {fraction*100:.0f}%\n")


class EmpiricalDFMockGeneratorWithPopulations:
    """
    Mock-Generator für zwei getrennte kinematische Populationen
    
    Beispiel (Carina):
    ==================
    pop_mr = PopulationProperties(
        name="Metal-rich",
        r_h=0.15, sigma_r=5.2, q=0.40, pa_deg=65,
        metallicity_mean=-1.8, metallicity_sigma=0.2,
        fraction=0.35
    )
    
    pop_mp = PopulationProperties(
        name="Metal-poor",
        r_h=0.35, sigma_r=8.5, q=0.30, pa_deg=65,
        metallicity_mean=-2.2, metallicity_sigma=0.3,
        beta=-0.2, fraction=0.65
    )
    
    generator = EmpiricalDFMockGeneratorWithPopulations(pop_mr, pop_mp, random_seed=42)
    mock = generator.generate_mock_population(N_stars=5000, verbose=True)
    """
    
    def __init__(self, pop1: PopulationProperties, pop2: PopulationProperties, 
                 random_seed: int = 42):
        
        self.pop1 = pop1
        self.pop2 = pop2
        np.random.seed(random_seed)
        
        print("="*70)
        print(f"📊 Two-Population Mock-Generator")
        print("="*70)
        print(f"\nPopulation 1: {pop1.name} ({pop1.fraction*100:.0f}%)")
        print(f"Population 2: {pop2.name} ({pop2.fraction*100:.0f}%)\n")
        
        # Setup für beide Populationen
        self._setup_population_models()
        
    def _setup_population_models(self):
        """Setze räumliche und kinematische Modelle für beide Populationen auf"""
        
        for i, pop in enumerate([self.pop1, self.pop2], start=1):
            # === Räumliches Modell (Plummer) ===
            r_grid = np.logspace(-3, np.log10(10*pop.r_pl), 1000)
            r_norm = r_grid / pop.r_pl
            cdf_values = (r_norm**3) / (3.0 * (1 + r_norm**2)**(3/2))
            cdf_norm = cdf_values / cdf_values[-1]
            
            cdf_inv = interp1d(
                cdf_norm, r_grid,
                kind='linear',
                bounds_error=False,
                fill_value=(r_grid[0], r_grid[-1])
            )
            
            setattr(pop, 'r_grid', r_grid)
            setattr(pop, 'cdf_norm', cdf_norm)
            setattr(pop, 'cdf_inv_3d', cdf_inv)
            
            # === Kinematisches Modell ===
            def sigma_r_profile(r, pop=pop):
                return pop.sigma_r * np.ones_like(r)
            
            setattr(pop, 'sigma_r_func', sigma_r_profile)
            
            # Anisotropie
            if pop.include_anisotropy:
                factor = (1 - pop.beta) * 2
                sigma_t_func = lambda r, factor=factor, pop=pop: np.sqrt(factor) * pop.sigma_r_func(r)
            else:
                pop.beta = 0.0
                sigma_t_func = lambda r, pop=pop: np.sqrt(2) * pop.sigma_r_func(r)
            
            setattr(pop, 'sigma_t_func', sigma_t_func)
    
    def _plummer_density(self, r, pop: PopulationProperties):
        """Plummer-Dichte für Population"""
        r_norm = r / pop.r_pl
        return (1 + r_norm**2)**(-5/2)
    
    def _sample_spatial_positions(self, N_stars: int, pop: PopulationProperties) -> Tuple:
        """Sample räumliche Positionen aus Plummer-Dichte"""
        
        # === Sample sphärische Radien ===
        u = np.random.uniform(0, 1, N_stars)
        r = pop.cdf_inv_3d(u)
        
        # === Random Winkel ===
        theta = np.arccos(np.random.uniform(-1, 1, N_stars))
        phi = np.random.uniform(0, 2*np.pi, N_stars)
        
        # === Konvertiere zu kartesisch ===
        x_sph = r * np.sin(theta) * np.cos(phi)
        y_sph = r * np.sin(theta) * np.sin(phi)
        z_sph = r * np.cos(theta)
        
        # === Anwende Achsenverhältnis q (STAUCHUNG in y) ===
        x = x_sph
        y = y_sph * pop.q  # Stauchung
        z = z_sph
        
        return r, x, y, z
    
    def _sample_velocities_full(self, r: np.ndarray, R_proj: np.ndarray, 
                               x: np.ndarray, y: np.ndarray, z: np.ndarray,
                               pop: PopulationProperties) -> Tuple:
        """Sample Geschwindigkeitskomponenten (3D Cartesian + LOS)"""
        
        sigma_r = pop.sigma_r_func(r)
        sigma_t = pop.sigma_t_func(r)
        
        # === Sample radiale und tangentiale Komponenten ===
        v_radial = np.random.normal(0, sigma_r)
        v_tangential_1 = np.random.normal(0, sigma_t, size=len(r))
        v_tangential_2 = np.random.normal(0, sigma_t, size=len(r))
        
        # === Konvertiere zu kartesisch (mit Rotation um y-Achse) ===
        vx = v_radial * (x / r)
        vy = v_radial * (y / r)
        vz = v_radial * (z / r)
        
        vx += v_tangential_1 * (np.cos(pop.pa_rad))
        vy += v_tangential_1 * (np.sin(pop.pa_rad))
        vx += v_tangential_2 * (np.sin(pop.pa_rad))
        vy -= v_tangential_2 * (np.cos(pop.pa_rad))
        
        # === Rotations-Komponente (um y-Achse) ===
        if pop.include_rotation and pop.v_rot > 0:
            v_rot_component = pop.v_rot * (x / R_proj)
            vy += v_rot_component
        
        # === Line-of-Sight (z-Komponente, vereinfacht) ===
        v_los = vz
        
        return v_los, vx, vy, vz
    
    def _sample_metallicity(self, R_proj: np.ndarray, pop: PopulationProperties) -> np.ndarray:
        """Sample Metallizität"""
        if pop.include_metallicity:
            return np.random.normal(pop.metallicity_mean, pop.metallicity_sigma, size=len(R_proj))
        else:
            return np.full(len(R_proj), pop.metallicity_mean)
    
    def _add_kinematic_errors(self, v_los: np.ndarray, error_sigma: float = 2.0) -> np.ndarray:
        """Füge Messfehler zu Geschwindigkeiten hinzu"""
        return np.random.normal(0, error_sigma, size=len(v_los))
    
    def _add_metallicity_errors(self, fe_h: np.ndarray, error_sigma: float = 0.15) -> np.ndarray:
        """Füge Messfehler zu Metallizität hinzu"""
        return np.random.normal(0, error_sigma, size=len(fe_h))
    
    def generate_mock_population(self, N_stars: int, verbose: bool = True) -> pd.DataFrame:
        """
        Generiere Mock-Population aus beiden Populationen
        
        Parameters
        ----------
        N_stars : int
            Gesamtzahl der Mock-Sterne
        verbose : bool
            Detaillierte Ausgabe während Generierung
            
        Returns
        -------
        mock_data : pd.DataFrame
            Mock-Population mit räumlich, kinematisch, chemisch Eigenschaften
        """
        
        if verbose:
            print(f"\n🌟 Generiere insgesamt {N_stars} Mock-Sterne...\n")
        
        all_data = []
        
        for pop in [self.pop1, self.pop2]:
            # Berechne Anzahl Sterne für diese Population
            N_pop = int(N_stars * pop.fraction)
            
            if verbose:
                print(f"  ► {pop.name}: {N_pop} Sterne ({pop.fraction*100:.0f}%)")
            
            # === RÄUMLICH ===
            r, x, y, z = self._sample_spatial_positions(N_pop, pop)
            R_proj = np.sqrt(x**2 + y**2)
            
            # === KINEMATIK ===
            v_los, vx, vy, vz = self._sample_velocities_full(r, R_proj, x, y, z, pop)
            
            # === METALLIZITÄT ===
            fe_h = self._sample_metallicity(R_proj, pop)
            
            # === MESSFEHLER ===
            v_los_error = self._add_kinematic_errors(v_los)
            fe_h_error = self._add_metallicity_errors(fe_h)
            
            # === Erstelle DataFrame für diese Population ===
            pop_data = pd.DataFrame({
                'population': np.full(N_pop, pop.name),
                'r': r,
                'x': x,
                'y': y,
                'z': z,
                'R_proj': R_proj,
                'v_los': v_los,
                'v_los_error': v_los_error,
                'vx': vx,
                'vy': vy,
                'vz': vz,
                '[Fe/H]': fe_h,
                '[Fe/H]_error': fe_h_error,
            })
            
            all_data.append(pop_data)
            
            if verbose:
                print(f"     r_proj: {R_proj.mean():.3f} ± {R_proj.std():.3f} kpc")
                print(f"     σ_los: {v_los.std():.1f} km/s (erwartet ~{pop.sigma_r:.1f})")
                print(f"     [Fe/H]: {fe_h.mean():.2f} ± {fe_h.std():.2f}\n")
        
        # === Kombiniere beide Populationen ===
        mock_data = pd.concat(all_data, ignore_index=True)
        
        # === STATISTIK ===
        if verbose:
            print("="*70)
            print("✅ Mock-Population erfolgreich generiert!")
            print("="*70)
            print(f"\n📊 GESAMTSTATISTIK ({len(mock_data)} Sterne):\n")
            
            # Räumlich
            print(f"  Räumlich:")
            print(f"    R_proj: mean={mock_data['R_proj'].mean():.3f}, "
                  f"median={mock_data['R_proj'].median():.3f} kpc")
            print(f"    q (σ_y/σ_x): {mock_data['y'].std()/mock_data['x'].std():.3f}")
            
            # Kinematik
            print(f"\n  Kinematik:")
            print(f"    σ_los (gesamt): {mock_data['v_los'].std():.1f} km/s")
            for pop in [self.pop1, self.pop2]:
                pop_subset = mock_data[mock_data['population'] == pop.name]
                print(f"    σ_los ({pop.name}): {pop_subset['v_los'].std():.1f} km/s "
                      f"(erwartet ~{pop.sigma_r:.1f})")
            
            # Metallizität
            print(f"\n  Metallizität:")
            print(f"    [Fe/H] (gesamt): mean={mock_data['[Fe/H]'].mean():.2f}, "
                  f"σ={mock_data['[Fe/H]'].std():.2f}")
            for pop in [self.pop1, self.pop2]:
                pop_subset = mock_data[mock_data['population'] == pop.name]
                print(f"    [Fe/H] ({pop.name}): {pop_subset['[Fe/H]'].mean():.2f} ± "
                      f"{pop_subset['[Fe/H]'].std():.2f}")
            
            # Korrelation
            corr = np.corrcoef(mock_data['[Fe/H]'], mock_data['v_los'])[0, 1]
            print(f"\n  Chemodynamik:")
            print(f"    Correlation [Fe/H] vs v_los: {corr:.3f}")
            print(f"    (Erwartet: negativ für Carina!)\n")
        
        return mock_data
    
    def validate_mock_data(self, mock_data: pd.DataFrame, verbose: bool = True) -> dict:
        """
        Validiere Mock-Daten gegen Input-Parameter
        
        Returns
        -------
        validation : dict
            Dictionary mit Validierungsergebnissen
        """
        
        validation = {}
        
        for pop in [self.pop1, self.pop2]:
            pop_subset = mock_data[mock_data['population'] == pop.name]
            
            validation[pop.name] = {
                'N_stars': len(pop_subset),
                'fraction_actual': len(pop_subset) / len(mock_data),
                'fraction_expected': pop.fraction,
                'r_h_actual': pop_subset['R_proj'].quantile(0.5),
                'r_h_expected': pop.r_h,
                'sigma_los_actual': pop_subset['v_los'].std(),
                'sigma_los_expected': pop.sigma_r,
                'q_actual': pop_subset['y'].std() / pop_subset['x'].std(),
                'q_expected': pop.q,
                'fe_h_mean_actual': pop_subset['[Fe/H]'].mean(),
                'fe_h_mean_expected': pop.metallicity_mean,
            }
        
        if verbose:
            print("\n🔍 VALIDIERUNG GEGEN INPUT-PARAMETER:\n")
            for pop_name, val in validation.items():
                print(f"{pop_name}:")
                print(f"  Anteil: {val['fraction_actual']*100:.1f}% (erwartet: {val['fraction_expected']*100:.0f}%)")
                print(f"  r_h: {val['r_h_actual']:.3f} kpc (erwartet: {val['r_h_expected']:.3f})")
                print(f"  σ_los: {val['sigma_los_actual']:.1f} km/s (erwartet: {val['sigma_los_expected']:.1f})")
                print(f"  q: {val['q_actual']:.2f} (erwartet: {val['q_expected']:.2f})")
                print(f"  [Fe/H]: {val['fe_h_mean_actual']:.2f} (erwartet: {val['fe_h_mean_expected']:.2f})\n")
        
        return validation


# ============================================================================
# BEISPIEL: CARINA ZWEI-KOMPONENTEN MODELL
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("🌌 CARINA: Two-Population Mock-Generator (Walker 2009/2011)")
    print("="*70 + "\n")
    
    # ===== POPULATION 1: METAL-RICH (zentral, kalt) =====
    pop_mr = PopulationProperties(
        name="Metal-rich",
        r_h=0.15,
        sigma_r=5.2,
        q=0.40,
        pa_deg=65,
        metallicity_mean=-1.8,
        metallicity_sigma=0.2,
        fraction=0.35  # ~35% der Sterne
    )
    
    # ===== POPULATION 2: METAL-POOR (ausgedehnt, heiß) =====
    pop_mp = PopulationProperties(
        name="Metal-poor",
        r_h=0.35,
        sigma_r=8.5,
        q=0.30,
        pa_deg=65,
        metallicity_mean=-2.2,
        metallicity_sigma=0.3,
        beta=-0.2,  # Tangential-anisotrop
        fraction=0.65  # ~65% der Sterne
    )
    
    # ===== GENERATOR =====
    generator = EmpiricalDFMockGeneratorWithPopulations(pop_mr, pop_mp, random_seed=42)
    
    # ===== GENERIERE MOCK =====
    mock = generator.generate_mock_population(N_stars=5000, verbose=True)
    
    # ===== VALIDIERE =====
    validation = generator.validate_mock_data(mock, verbose=True)
    
    # ===== SPEICHERE =====
    mock.to_csv('carina_two_pop_mock.csv', index=False)
    print("✅ Mock gespeichert als 'carina_two_pop_mock.csv'")
