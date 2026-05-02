"""
REFACTORED: EmpiricalDFMockGenerator 
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Tuple, Optional
import warnings
from scipy.stats import binned_statistic

warnings.filterwarnings('ignore')


class GalaxyProperties:
    """
    Galaxis-Eigenschaften
    """
    def __init__(self,
                 r_p: float = 0.5,
                 sigma_r: float = 10,
                 q: float = 1,
                 pa_deg: float = 0.0,
                 inclination_deg: float = 90.0,
                 metallicity_mean: float = 0,
                 metallicity_sigma: float = 0.5,
                 beta: float = 0.0,
                 include_rotation: bool = False,
                 v_rot: float = 0.0,
                 include_metallicity: bool = True,
                 include_anisotropy: bool = True,
                 multi_pop: bool = False,
                 ra_center=0,
                 dec_center=0,
                 distance_kpc=100):
        
        self.sigma_r = sigma_r  # Radiale Geschwindigkeitsdispersion sigma_r [km/s]
        self.q0 = q  # projiziertes Achsenverhältnis (b/a)
        self.pa_rad = np.radians(pa_deg)
        self.pa_deg = pa_deg
        self.inclination_deg = inclination_deg
        self.inclination_rad = np.radians(inclination_deg)
        val = (q**2 - np.cos(self.inclination_rad)**2) / np.sin(self.inclination_rad)**2
        if val <= 0:
            raise ValueError(
                f"Inkonsistente Parameter: q0={q:.3f} und i={inclination_deg:.1f}° "
                f"ergeben q_3D²={val:.4f} ≤ 0. "
                f"Bedingung: q0 > |cos(i)| = {abs(np.cos(self.inclination_rad)):.3f}"
            )
        self.q = np.sqrt(val)
        
        self.ra_center=ra_center
        self.dec_center=dec_center
        self.distance_kpc=distance_kpc
        
        # === r_pl aus r_h ===
        #self.r_h = r_h  # Half-light radius [kpc]
        #factor = (0.5**(-2/3) - 1)**(0.5)
        #self.r_pl = factor * r_h
        #print(f"✓ Plummer-Radius berechnet: r_pl = {self.r_pl:.6f} kpc")
        
        self.r_pl = r_p
        
        # Kinematik
        self.beta = beta  # Anisotropie
        self.include_rotation = include_rotation
        self.v_rot = v_rot  # Rotationsgeschwindigkeit (konstant, radiusunabhängig) [km/s]
        
        # Metallizität
        self.metallicity_mean = metallicity_mean
        self.metallicity_sigma = metallicity_sigma
        self.include_metallicity = include_metallicity
        self.multi_pop = multi_pop
        
        # Anisotropie
        self.include_anisotropy = include_anisotropy


class EmpiricalDFMockGenerator:
    
    def __init__(self, galaxy_props: GalaxyProperties, random_seed: int = 42):
        """
        Initialisiere Mock-Generator
        
        Parameters
        ----------
        galaxy_props : GalaxyProperties
            Galaxis-Eigenschaften
        random_seed : int
            Random seed für Reproduzierbarkeit
        """
        self.props = galaxy_props
        np.random.seed(random_seed)
        
        self._setup_spatial_model()
        self._setup_kinematic_model()
        self._setup_metallicity_model()
        
        print("="*60 + "\n")
    
    def _plummer_density(self, r):
        """
        Plummer-Dichte 
        ν(r) ∝ (1 + r²/r_pl²)^(-5/2)
        """
        r_norm = r / self.props.r_pl
        return (1 + r_norm**2)**(-5/2)
    
    def _cumulative_mass(self, r):
        r_norm = r / self.props.r_pl
        return (r_norm**3) / (3.0 * (1 + r_norm**2)**(3/2))
    

    def _setup_spatial_model(self):
        
        # Radius-Gitter für CDF
        self.r_grid = np.logspace(-3, np.log10(10*self.props.r_pl), 1000)  # [kpc]
        
        cdf_values = self._cumulative_mass(self.r_grid)
        
        # Normalisiere auf [0, 1]
        self.cdf_norm = cdf_values / cdf_values[-1]
        
        
        # Inverse CDF für Sampling via Inverse Transform Sampling
        self.cdf_inv_3d = interp1d(
            self.cdf_norm, self.r_grid,
            kind='linear',
            bounds_error=False,
            fill_value=(self.r_grid[0], self.r_grid[-1])
        )
        
        # Speichere Achsenverhältnis
        self.q = self.props.q 
    
    def _setup_kinematic_model(self):
        """
        Kinematisches Modell
        """
        # Geschwindigkeitsdispersion (konstant, kann erweitert werden)
        def sigma_r_profile(r):
            return self.props.sigma_r * np.ones_like(r)
        
        self.sigma_r_func = sigma_r_profile
        
        # Anisotropie
        if self.props.include_anisotropy:
            factor = (1 - self.props.beta) * 2
            self.sigma_t_func = lambda r: np.sqrt(factor) * self.sigma_r_func(r)
        else:
            self.props.beta = 0.0
            self.sigma_t_func = lambda r: np.sqrt(2) * self.sigma_r_func(r)
    
    
    def _setup_metallicity_model(self):
        """
        Metallizität
        """
        print("🔧 Metallizitäts-Modell aufgesetzt...")
        
        self.metallicity_mean = self.props.metallicity_mean
        self.metallicity_sigma = self.props.metallicity_sigma
        
        if self.props.include_metallicity:
            print(f"  ✓ [Fe/H] = {self.metallicity_mean:.2f} ± {self.metallicity_sigma:.2f}")
        else:
            print(f"  ✓ [Fe/H] = konstant = {self.metallicity_mean:.2f}")
    
    def generate_mock_population(self,N_stars: int, verbose: bool = True) -> pd.DataFrame:
        if verbose:
            print(f"\n Generiere {N_stars} Mock-Sterne\n")
        r, x, y, z, x_sph, y_sph, z_sph = self.sample_spatial_positions(N_stars)
        R_proj = np.sqrt(x**2 + y**2)
        
        if verbose:
            print(f"  ✓ Positionen gesampelt (aus Plummer-CDF)")
            print(f"    r (sphärisch): mean={r.mean():.3f}, median={np.median(r):.3f} kpc")
            print(f"    R_proj: mean={R_proj.mean():.3f}, median={np.median(R_proj):.3f} kpc")
            print(f"    Achsenverhältnis (σ_y/σ_x): {y.std()/x.std():.3f} (erwartet ≈ {self.q:.3f})")
        
        # === SCHRITT 2: GESCHWINDIGKEITEN ===
        v_los, vx, vy, vz = self.sample_velocities_full(r, R_proj, x, y, z, x_sph, y_sph, z_sph)
        
        if verbose:
            print(f"  ✓ Geschwindigkeiten gesampelt (mit konstanter Rotation um y-Achse)")
            print(f"    v_los: σ={v_los.std():.1f} km/s (erwartet ~{self.props.sigma_r:.1f})")
            print(f"    |v_3d|: mean={np.sqrt(vx**2 + vy**2 + vz**2).mean():.1f} km/s")
            if self.props.include_rotation and self.props.v_rot > 0:
                print(f"    v_rot: {self.props.v_rot:.1f} km/s (konstant)")
        
        # === SCHRITT 3: METALLIZITÄT ===
        if self.props.include_metallicity:
            fe_h = self._sample_metallicity(R_proj)
        else:
            fe_h = np.full(N_stars, self.props.metallicity_mean)
        
        if verbose:
            print(f"  ✓ Metallizität gesampelt")
            print(f"    [Fe/H]: mean={fe_h.mean():.2f}, σ={fe_h.std():.2f}")
        
        # === SCHRITT 4: MESSEFEHLER ===
        v_los_error = self._add_kinematic_errors(v_los)
        fe_h_error = self._add_metallicity_errors(fe_h)
        
        # === SCHRITT 5: DATAFRAME ===
        mock_data = pd.DataFrame({
            # Räumlich
            'r': r,                       # Sphärischer 3D Radius (aus Plummer!)
            'x': x,                       # kartesisch (mit q-Stauchung in y)
            'y': y,                       # kartesisch (gestaucht mit q)
            'z': z,
            'R_proj': R_proj,             # Projizierte Radius (xy-Ebene)
            
            # Kinematik
            'v_los': v_los,               # Line-of-Sight Geschwindigkeit
            'v_los_error': v_los_error,
            'vx': vx,
            'vy': vy,
            'vz': vz,
            
            # Chemie
            '[Fe/H]': fe_h,
            '[Fe/H]_error': fe_h_error,
        })
        
        if verbose:
            print(f"\n✅ Mock erfolgreich generiert!")
            print(f"   {len(mock_data)} Sterne in DataFrame\n")
        
        return mock_data
    
    def sample_spatial_positions(self, N_stars: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        # === Sample sphärische Radien aus Plummer-CDF ===
        u = np.random.uniform(0, 1, N_stars)
        r = self.cdf_inv_3d(u)
        
        # === Random Winkel (sphärisch) ===
        theta = np.arccos(np.random.uniform(-1, 1, N_stars))
        phi = np.random.uniform(0, 2*np.pi, N_stars)
        
        # === Konvertiere zu kartesisch (sphärisch) ===
        x_sph = r * np.sin(theta) * np.cos(phi)
        y_sph = r * np.sin(theta) * np.sin(phi)
        z_sph = r * np.cos(theta)
        
        # --- 3. Stauchung entlang intrinsischer Kurzachse ---
        z_sph_copy = z_sph
        z_sph = z_sph * self.q   

        # --- 4. Rotation in Beobachterrahmen: Kippen um x-Achse mit Inklination i ---
        #   i = 90°  (edge-on)
        #   i =  0°  (face-on)
        sin_i = np.sin(self.props.inclination_rad)
        cos_i = np.cos(self.props.inclination_rad)

        x_obs =  x_sph
        z_obs =  y_sph * sin_i + z_sph * cos_i
        y_obs =  y_sph * cos_i - z_sph * sin_i

        # --- 5. Position-Angle-Rotation in der Himmelsebene ---
        cos_pa = np.cos(self.props.pa_rad)
        sin_pa = np.sin(self.props.pa_rad)
        x = x_obs * cos_pa - y_obs * sin_pa
        y = x_obs * sin_pa + y_obs * cos_pa
        z = z_obs   # Sichtlinie, unverändert

        # r_sph: sphärischer 3D-Radius (für Kinematik-Profil)
        r_sph = np.sqrt(x_sph**2 + y_sph**2 + (z_sph / self.q)**2)

        return r_sph, x, y, z, x_sph, y_sph, z_sph_copy 
    
    def sample_velocities_full(self, r, R_proj, x, y, z, x_sph, y_sph, z_sph):
            
        sigma_r_local = self.sigma_r_func(r)
        sigma_t_local = self.sigma_t_func(r)
    
        # r_hat aus Körperrahmen (zsph ungestaucht → korrekt sphärisch)
        norm = r + 1e-12
        r_hat_x = x_sph / norm
        r_hat_y = y_sph / norm
        r_hat_z = z_sph / norm
    
        # Tangentialvektoren
        kx, ky, kz = 0.0, 0.0, 1.0
        t1x = ky * r_hat_z - kz * r_hat_y
        t1y = kz * r_hat_x - kx * r_hat_z
        t1z = kx * r_hat_y - ky * r_hat_x
        t1norm = np.sqrt(t1x**2 + t1y**2 + t1z**2)
        mask = t1norm < 1e-10
        t1x[mask], t1y[mask], t1z[mask] = 1.0, 0.0, 0.0
        t1norm[mask] = 1.0
        t1x /= t1norm; t1y /= t1norm; t1z /= t1norm
        t2x = r_hat_y * t1z - r_hat_z * t1y
        t2y = r_hat_z * t1x - r_hat_x * t1z
        t2z = r_hat_x * t1y - r_hat_y * t1x
    
        # Zufällige Geschwindigkeitskomponenten
        vr  = np.random.normal(0, sigma_r_local, len(r))
        vt1 = np.random.normal(0, sigma_t_local, len(r))
        vt2 = np.random.normal(0, sigma_t_local, len(r))
    
        v_disp_x = vr * r_hat_x + vt1 * t1x + vt2 * t2x
        v_disp_y = vr * r_hat_y + vt1 * t1y + vt2 * t2y
        v_disp_z = vr * r_hat_z + vt1 * t1z + vt2 * t2z
    
        # Rotation (im Körperrahmen)
        v_rot = 0.0
        if self.props.include_rotation and self.props.v_rot != 0:
            v_rot = self.props.v_rot
            phi_rot = np.arctan2(y_sph, x_sph)
            v_disp_x += -v_rot * np.sin(phi_rot)
            v_disp_y +=  v_rot * np.cos(phi_rot)
    
        # Inklinationsrotation (identisch zu samplespatialpositions)
        sin_i = np.sin(self.props.inclination_rad)
        cos_i = np.cos(self.props.inclination_rad)
        vxobs =  v_disp_x
        vyobs =  v_disp_y * sin_i + v_disp_z * cos_i
        vzobs = -v_disp_y * cos_i + v_disp_z * sin_i   # Sichtlinie
    
        # Position Angle
        cos_pa = np.cos(self.props.pa_rad)
        sin_pa = np.sin(self.props.pa_rad)
        vx =  vxobs * cos_pa - vyobs * sin_pa
        vy =  vxobs * sin_pa + vyobs * cos_pa
        vz =  vzobs
    
        vlos = vz
        return vlos, vx, vy, vz
    

    def _sample_metallicity(self, R_proj: np.ndarray) -> np.ndarray:
        """Sample Metallizität [Fe/H]"""
        return np.random.normal(self.metallicity_mean,self.metallicity_sigma,len(R_proj))
    
    def _add_kinematic_errors(self, v_los: np.ndarray) -> np.ndarray:
        """Addiere Messfehler auf v_los"""
        return np.random.normal(0, 3.0, len(v_los))
    
    def _add_metallicity_errors(self, fe_h: np.ndarray) -> np.ndarray:
        """Addiere Messfehler auf [Fe/H]"""
        return np.random.normal(0, 0.1, len(fe_h))
    
    def validate_mock_data(self, mock_data: pd.DataFrame):
        """Validiere und zeige Zusammenfassung der Mock-Daten"""
        print("\n" + "="*60)
        print("VALIDIERUNG MOCK-DATEN")
        print("="*60)
        
        print("\n📊 RÄUMLICHE STRUKTUR:")
        print(f"  r (sphärisch, aus Plummer-Formel):")
        print(f"    Mean: {mock_data['r'].mean():.3f} kpc")
        print(f"    Std: {mock_data['r'].std():.3f} kpc")
        
        print(f"\n  Achsenverhältnis (nach Stauchung mit q):")
        ratio_y_x = mock_data['y'].std() / mock_data['x'].std()
        print(f"    σ_y / σ_x = {ratio_y_x:.3f} (erwartet ≈ {self.q:.3f})")
        
        print(f"\n  Projizierter Radius:")
        print(f"    Mean: {mock_data['R_proj'].mean():.3f} kpc")
        print(f"    Std: {mock_data['R_proj'].std():.3f} kpc")
        
        print(f"\n⚡ KINEMATIK:")
        print(f"  v_los:")
        print(f"    Mean: {mock_data['v_los'].mean():.1f} km/s")
        print(f"    Std (σ_los): {mock_data['v_los'].std():.1f} km/s")
        print(f"    (erwartet: σ_v ≈ {self.props.sigma_r:.1f} km/s)")
        
        print(f"\n  3D Geschwindigkeitsfeld:")
        v_3d = np.sqrt(mock_data['vx']**2 + mock_data['vy']**2 + mock_data['vz']**2)
        print(f"    |v|: mean={v_3d.mean():.1f}, median={v_3d.median():.1f} km/s")
        print(f"    σ_vx: {mock_data['vx'].std():.1f} km/s")
        print(f"    σ_vy: {mock_data['vy'].std():.1f} km/s")
        print(f"    σ_vz: {mock_data['vz'].std():.1f} km/s")
        
        print(f"\n🧪 CHEMIE:")
        print(f"  [Fe/H]:")
        print(f"    Mean: {mock_data['[Fe/H]'].mean():.2f}")
        print(f"    Std: {mock_data['[Fe/H]'].std():.2f}")
        
        print("\n" + "="*60 + "\n")

    
    def export_mock_to_keck_format(self, mock_df, output_filename: str = None, verbose: bool = True):
        """
        Exportiere Mock-Daten im Keck/DEIMOS Format
        """
        
        ra_center = self.props.ra_center
        dec_center = self.props.dec_center
        distance_kpc = self.props.distance_kpc
        
        # === Default Filename ===
        if output_filename is None:
            output_filename = "mock_galaxy_keck_format.csv"
        
        # === Konvertiere kartesische Koordinaten zu Ra/Dec ===
        arcsec_per_kpc = 206265 / distance_kpc  # 206265 arcsec/rad
        arcmin_per_kpc = arcsec_per_kpc / 60    # arcmin/kpc
        
        delta_ra_arcmin = mock_df['x'].values * arcmin_per_kpc / np.cos(np.radians(dec_center))
        delta_dec_arcmin = mock_df['y'].values * arcmin_per_kpc
        
        # Konvertiere zu Grad für RA/Dec-Spalten
        delta_ra_deg = delta_ra_arcmin / 60.0
        delta_dec_deg = delta_dec_arcmin / 60.0
        
        ra = ra_center + delta_ra_deg
        dec = dec_center + delta_dec_deg
        
        # === Erstelle CSV-DataFrame im Keck-Format ===
        mock_keck = pd.DataFrame({
            'id': np.arange(1, len(mock_df) + 1),
            'source_id': -1,
            'megacam_id': -1,
            'ra': ra,
            'dec': dec,
            'mask': 'mock',
            'mjd': 55000.0,
            'vlos': mock_df['v_los'].values,
            'vlos_error': mock_df['v_los_error'].values,
            'vlos_unique': mock_df['v_los'].values,
            'vlos_error_unique': mock_df['v_los_error'].values,
            'feh': mock_df['[Fe/H]'].values,
            'feh_error': mock_df['[Fe/H]_error'].values,
            'feh_unique': mock_df['[Fe/H]'].values,
            'feh_error_unique': mock_df['[Fe/H]_error'].values,
            'mem_dsph': ' 1.00',
            'mem_mr': -1,
            'comments': '',
        })
        
        mock_keck.to_csv(output_filename, index=False)
        
        if verbose:
            print(f"\n✅ Mock-Daten exportiert!")
            print(f"📁 Datei: {output_filename}")
            print(f"   Sterne: {len(mock_keck)}")
            print(f"\n🌍 Koordinaten:")
            print(f"   RA  (Zentrum): {ra_center:.4f}° → Range: {ra.min():.4f} - {ra.max():.4f}°")
            print(f"   Dec (Zentrum): {dec_center:.4f}° → Range: {dec.min():.4f} - {dec.max():.4f}°")
            print(f"   Entfernung: {distance_kpc:.1f} kpc")
            print(f"\n📊 Kinematik:")
            print(f"   v_los: mean={mock_df['v_los'].mean():.1f}, σ={mock_df['v_los'].std():.1f} km/s")
            print(f"   [Fe/H]: mean={mock_df['[Fe/H]'].mean():.2f}, σ={mock_df['[Fe/H]'].std():.2f}")
        
        return mock_keck
    
    
    
# ============================================================================
# TWO-POPULATION EXTENSION
# ============================================================================

class PopulationProperties:
    """Eigenschaften einer stellaren Population"""
    def __init__(self,
                 name: str = "Population",
                 r_p: float = 0.268,
                 sigma_r: float = 6.6,
                 q: float = 0.67,
                 pa_deg: float = 65,
                 inclination_deg: float = 90.0,
                 metallicity_mean: float = -2.0,
                 metallicity_sigma: float = 0.35,
                 beta: float = 0.0,
                 fraction: float = 1.0,
                 include_rotation: bool = True,
                 v_rot: float = 0.0,
                 include_metallicity: bool = True,
                 include_anisotropy: bool = True,
                 ra_center=0,
                 dec_center=0,
                 distance_kpc=100):
        
        self.sigma_r = sigma_r  # Radiale Geschwindigkeitsdispersion sigma_r [km/s]
        self.q0 = q  # projiziertes Achsenverhältnis (b/a)
        self.pa_rad = np.radians(pa_deg)
        self.pa_deg = pa_deg
        
        self.ra_center=ra_center
        self.dec_center=dec_center
        self.distance_kpc=distance_kpc
        
        self.name = name
        self.sigma_r = sigma_r
        self.q0 = q
        self.pa_rad = np.radians(pa_deg)
        self.pa_deg = pa_deg
        self.inclination_deg = inclination_deg
        self.inclination_rad = np.radians(inclination_deg)
        val = (q**2 - np.cos(self.inclination_rad)**2) / np.sin(self.inclination_rad)**2
        if val <= 0:
            raise ValueError(
                f"Inkonsistente Parameter: q0={q:.3f} und i={inclination_deg:.1f}° "
                f"ergeben q_3D²={val:.4f} ≤ 0. "
                f"Bedingung: q0 > |cos(i)| = {abs(np.cos(self.inclination_rad)):.3f}"
            )
        self.q = np.sqrt(val)
        self.r_pl = r_p
        self.beta = beta
        self.include_rotation = include_rotation
        self.v_rot = v_rot
        self.metallicity_mean = metallicity_mean
        self.metallicity_sigma = metallicity_sigma
        self.include_metallicity = include_metallicity
        self.include_anisotropy = include_anisotropy
        self.fraction = fraction
        
        print(f"✓ Population '{name}' initialisiert: r_pl={r_p:.3f}, σ={sigma_r:.1f}, fraction={fraction*100:.0f}%")


class EmpiricalDFMockGeneratorWithPopulations:
    """Two-Population Mock-Generator"""
    
    def __init__(self, pop1: PopulationProperties, pop2: PopulationProperties, 
                 random_seed: int = 42):
        
        self.pop1 = pop1
        self.pop2 = pop2
        np.random.seed(random_seed)
        
        print("\n" + "="*70)
        print(f"📊 Two-Population Generator: {pop1.name} + {pop2.name}")
        print("="*70 + "\n")
        
        self._setup_population_models()
        
    def _setup_population_models(self):
        """Setup räumliche und kinematische Modelle"""
        
        for pop in [self.pop1, self.pop2]:
            # Plummer CDF
            r_grid = np.logspace(-3, np.log10(10*pop.r_pl), 1000)
            r_norm = r_grid / pop.r_pl
            cdf_values = (r_norm**3) / (3.0 * (1 + r_norm**2)**(3/2))
            cdf_norm = cdf_values / cdf_values[-1]
            
            # Inverse CDF für Sampling via Inverse Transform Sampling
            # ✅ KORREKTUR: fill_value mit Skalaren (nicht Array!)
            cdf_inv = interp1d(
                cdf_norm, r_grid, 
                kind='linear',
                bounds_error=False,
                fill_value=(r_grid[0], r_grid[-1])  # ✅ Skalare Werte!
            )
            
            setattr(pop, 'r_grid', r_grid)
            setattr(pop, 'cdf_norm', cdf_norm)
            setattr(pop, 'cdf_inv_3d', cdf_inv)
            
            # Kinematik
            def sigma_r_profile(r, pop=pop):
                return pop.sigma_r * np.ones_like(r)
            
            setattr(pop, 'sigma_r_func', sigma_r_profile)
            
            if pop.include_anisotropy:
                factor = (1 - pop.beta) * 2
                sigma_t_func = lambda r, factor=factor, pop=pop: np.sqrt(factor) * pop.sigma_r_func(r)
            else:
                pop.beta = 0.0
                sigma_t_func = lambda r, pop=pop: np.sqrt(2) * pop.sigma_r_func(r)
            
            setattr(pop, 'sigma_t_func', sigma_t_func)
    
    def sample_spatial_positions(self, N_stars: int, pop) -> tuple:

        # === Sample sphärische Radien aus Plummer-CDF ===
        u = np.random.uniform(0, 1, N_stars)
        r = pop.cdf_inv_3d(u)
        
        # === Random Winkel (sphärisch) ===
        theta = np.arccos(np.random.uniform(-1, 1, N_stars))
        phi = np.random.uniform(0, 2*np.pi, N_stars)
        
        # === Konvertiere zu kartesisch (sphärisch) ===
        x_sph = r * np.sin(theta) * np.cos(phi)
        y_sph = r * np.sin(theta) * np.sin(phi)
        z_sph = r * np.cos(theta)
        
        # --- 3. Stauchung entlang intrinsischer Kurzachse ---
        z_sph_copy = z_sph
        z_sph = z_sph * pop.q   

        # --- 4. Rotation in Beobachterrahmen: Kippen um x-Achse mit Inklination i ---
        #   i = 90°  (edge-on)
        #   i =  0°  (face-on)
        sin_i = np.sin(pop.inclination_rad)
        cos_i = np.cos(pop.inclination_rad)

        x_obs =  x_sph
        z_obs =  y_sph * sin_i + z_sph * cos_i   # projiziert auf Himmel (Minor-Achse)
        y_obs =  y_sph * cos_i - z_sph * sin_i   # Sichtlinie (line-of-sight)

        # --- 5. Position-Angle-Rotation in der Himmelsebene ---
        cos_pa = np.cos(pop.pa_rad)
        sin_pa = np.sin(pop.pa_rad)
        x = x_obs * cos_pa - y_obs * sin_pa
        y = x_obs * sin_pa + y_obs * cos_pa
        z = z_obs   # Sichtlinie, unverändert

        # r_sph: sphärischer 3D-Radius (für Kinematik-Profil)
        r_sph = np.sqrt(x_sph**2 + y_sph**2 + (z_sph / pop.q)**2)  # rückgerechneter sphär. r

        return r_sph, x, y, z, x_sph, y_sph, z_sph_copy 

    
    def sample_velocities_full(self, r, R_proj, x, y, z, x_sph, y_sph, z_sph, pop):
        
        sigma_r_local = pop.sigma_r_func(r)
        sigma_t_local = pop.sigma_t_func(r)
    
        # r_hat aus Körperrahmen (zsph ungestaucht → korrekt sphärisch)
        norm = r + 1e-12
        r_hat_x = x_sph / norm
        r_hat_y = y_sph / norm
        r_hat_z = z_sph / norm
    
        # Tangentialvektoren
        kx, ky, kz = 0.0, 0.0, 1.0
        t1x = ky * r_hat_z - kz * r_hat_y
        t1y = kz * r_hat_x - kx * r_hat_z
        t1z = kx * r_hat_y - ky * r_hat_x
        t1norm = np.sqrt(t1x**2 + t1y**2 + t1z**2)
        mask = t1norm < 1e-10
        t1x[mask], t1y[mask], t1z[mask] = 1.0, 0.0, 0.0
        t1norm[mask] = 1.0
        t1x /= t1norm; t1y /= t1norm; t1z /= t1norm
        t2x = r_hat_y * t1z - r_hat_z * t1y
        t2y = r_hat_z * t1x - r_hat_x * t1z
        t2z = r_hat_x * t1y - r_hat_y * t1x
    
        # Zufällige Geschwindigkeitskomponenten
        vr  = np.random.normal(0, sigma_r_local, len(r))
        vt1 = np.random.normal(0, sigma_t_local, len(r))
        vt2 = np.random.normal(0, sigma_t_local, len(r))
    
        v_disp_x = vr * r_hat_x + vt1 * t1x + vt2 * t2x
        v_disp_y = vr * r_hat_y + vt1 * t1y + vt2 * t2y
        v_disp_z = vr * r_hat_z + vt1 * t1z + vt2 * t2z
    
        # Rotation (im Körperrahmen)
        v_rot = 0.0
        if pop.include_rotation and pop.v_rot != 0:
            v_rot = pop.v_rot
            phi_rot = np.arctan2(y_sph, x_sph)
            v_disp_x += -v_rot * np.sin(phi_rot)
            v_disp_y +=  v_rot * np.cos(phi_rot)
    
        # Inklinationsrotation (identisch zu samplespatialpositions)
        sin_i = np.sin(pop.inclination_rad)
        cos_i = np.cos(pop.inclination_rad)
        vxobs =  v_disp_x
        vyobs =  v_disp_y * sin_i + v_disp_z * cos_i
        vzobs = -v_disp_y * cos_i + v_disp_z * sin_i   # Sichtlinie
    
        # Position Angle
        cos_pa = np.cos(pop.pa_rad)
        sin_pa = np.sin(pop.pa_rad)
        vx =  vxobs * cos_pa - vyobs * sin_pa
        vy =  vxobs * sin_pa + vyobs * cos_pa
        vz =  vzobs
    
        vlos = vz
        return vlos, vx, vy, vz

    
    
    def _sample_metallicity(self, R_proj, pop):
        """Sample Metallizität"""
        if pop.include_metallicity:
            return np.random.normal(pop.metallicity_mean, pop.metallicity_sigma, size=len(R_proj))
        else:
            return np.full(len(R_proj), pop.metallicity_mean)
    
    def _add_kinematic_errors(self, v_los, error_sigma=2.0):
        return np.random.normal(0, error_sigma, size=len(v_los))
    
    def _add_metallicity_errors(self, fe_h, error_sigma=0.15):
        return np.random.normal(0, error_sigma, size=len(fe_h))
    
    def generate_mock_population(self, N_stars: int, verbose: bool = True):
        """Generiere Mock aus beiden Populationen"""
        
        if verbose:
            print(f"🌟 Generiere {N_stars} Sterne...\n")
        
        all_data = []
        
        for pop in [self.pop1, self.pop2]:
            N_pop = int(N_stars * pop.fraction)
            
            if verbose:
                print(f"  ► {pop.name}: {N_pop} Sterne")
            
            r, x, y, z, x_sph, y_sph, z_sph = self.sample_spatial_positions(N_pop, pop)
            R_proj = np.sqrt(x**2 + y**2)
            v_los, vx, vy, vz = self.sample_velocities_full(r, R_proj, x, y, z, x_sph, y_sph, z_sph, pop)
            fe_h = self._sample_metallicity(R_proj, pop)
            v_los_error = self._add_kinematic_errors(v_los)
            fe_h_error = self._add_metallicity_errors(fe_h)
            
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
                print(f"     σ_los={v_los.std():.1f} km/s, [Fe/H]={fe_h.mean():.2f}\n")
        
        mock_data = pd.concat(all_data, ignore_index=True)
        
        if verbose:
            print("✅ Mock erfolgreich generiert!\n")
        
        return mock_data
    
    def export_mock_to_keck_format(self, mock_df, output_filename: str = None, verbose: bool = True):
        """
        Exportiere Mock-Daten im Keck/DEIMOS Format
        """
        
        ra_center = self.pop1.ra_center
        dec_center = self.pop1.dec_center
        distance_kpc = self.pop1.distance_kpc
        
        # === Default Filename ===
        if output_filename is None:
            output_filename = "mock_galaxy_keck_format.csv"
        
        # === Konvertiere kartesische Koordinaten zu Ra/Dec ===
        arcsec_per_kpc = 206265 / distance_kpc  # 206265 arcsec/rad
        arcmin_per_kpc = arcsec_per_kpc / 60    # arcmin/kpc
        
        delta_ra_arcmin = mock_df['x'].values * arcmin_per_kpc / np.cos(np.radians(dec_center))
        delta_dec_arcmin = mock_df['y'].values * arcmin_per_kpc
        
        # Konvertiere zu Grad für RA/Dec-Spalten
        delta_ra_deg = delta_ra_arcmin / 60.0
        delta_dec_deg = delta_dec_arcmin / 60.0
        
        ra = ra_center + delta_ra_deg
        dec = dec_center + delta_dec_deg
        
        # === Erstelle CSV-DataFrame im Keck-Format ===
        mock_keck = pd.DataFrame({
            'id': np.arange(1, len(mock_df) + 1),
            'source_id': -1,
            'megacam_id': -1,
            'ra': ra,
            'dec': dec,
            'mask': 'mock',
            'mjd': 55000.0,
            'vlos': mock_df['v_los'].values,
            'vlos_error': mock_df['v_los_error'].values,
            'vlos_unique': mock_df['v_los'].values,
            'vlos_error_unique': mock_df['v_los_error'].values,
            'feh': mock_df['[Fe/H]'].values,
            'feh_error': mock_df['[Fe/H]_error'].values,
            'feh_unique': mock_df['[Fe/H]'].values,
            'feh_error_unique': mock_df['[Fe/H]_error'].values,
            'mem_dsph': ' 1.00',
            'mem_mr': -1,
            'comments': '',
        })
        
        mock_keck.to_csv(output_filename, index=False)
        
        if verbose:
            print(f"\n✅ Mock-Daten exportiert!")
            print(f"📁 Datei: {output_filename}")
            print(f"   Sterne: {len(mock_keck)}")
            print(f"\n🌍 Koordinaten:")
            print(f"   RA  (Zentrum): {ra_center:.4f}° → Range: {ra.min():.4f} - {ra.max():.4f}°")
            print(f"   Dec (Zentrum): {dec_center:.4f}° → Range: {dec.min():.4f} - {dec.max():.4f}°")
            print(f"   Entfernung: {distance_kpc:.1f} kpc")
            print(f"\n📊 Kinematik:")
            print(f"   v_los: mean={mock_df['v_los'].mean():.1f}, σ={mock_df['v_los'].std():.1f} km/s")
            print(f"   [Fe/H]: mean={mock_df['[Fe/H]'].mean():.2f}, σ={mock_df['[Fe/H]'].std():.2f}")
        
        return mock_keck
    

    
    
    

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    
    # === SETUP MIT KONSTANTER ROTATION UM GESTAUCHTE ACHSE ===
    #Ursa Minor (Munoz 2018)
    #props = GalaxyProperties(
    #    r_p=0.407,           # Half-light radius [kpc]
    #    sigma_r=9.5,         # Geschwindigkeitsdispersion [km/s]
    #    q=0.45,              # Achsenverhältnis
    #    pa_deg=40,
    #    metallicity_mean=-2.13,
    #    metallicity_sigma=0.34,
    #    beta=-0.3,           # Anisotropie
    #    include_rotation=True,      
    #    v_rot=2.5,           # Konstante Rotationsgeschwindigkeit [km/s]
    #    include_metallicity=True,
    #    include_anisotropy=True,
    #    multi_pop=True,   
    #    ra_center=227.24,
    #    dec_center=67.22,
    #    distance_kpc=76.0
    #)
    
    #Ursa Minor (Pace 2020)
    props1 = GalaxyProperties(
        r_p=0.407,           # Half-light radius [kpc]
        sigma_r=8.7,         # Geschwindigkeitsdispersion [km/s]
        q=0.45,              # Achsenverhältnis
        pa_deg=40,
        inclination_deg=79.2,
        metallicity_mean=-2.13,
        metallicity_sigma=0.35,
        beta=-0.3,           # Anisotropie
        include_rotation=True,      
        v_rot=0.03,           # Konstante Rotationsgeschwindigkeit [km/s]
        include_metallicity=True,
        include_anisotropy=True,
        multi_pop=True,   
        ra_center=227.24,
        dec_center=67.22,
        distance_kpc=76.0
    )
    
    #Carina
    props1 = GalaxyProperties(
    r_p = 0.308,           
    sigma_r = 6.6,        
    q = 0.64,             
    pa_deg = 30,   
    inclination_deg=70.7,       
    metallicity_mean = -1.72,      
    metallicity_sigma = 0.33,
    beta = 0.1,
    include_rotation = True,
    v_rot = -9.56,
    include_metallicity = True,
    include_anisotropy = True,
    multi_pop=True,
    ra_center=100.41,
    dec_center=-50.96,
    distance_kpc=105.0
)
    
    #Fornax
    props1 = GalaxyProperties(
        r_p = 0.838,           
        sigma_r=11.7,       
        q=0.71,            
        pa_deg=45,
        inclination_deg=72.3,
        metallicity_mean=-1.04,
        metallicity_sigma=0.33,
        beta=0.0,        
        include_rotation=True,      
        v_rot=-2.77,            
        include_metallicity=True,
        include_anisotropy=True,
        multi_pop=True,   
        ra_center=39.96,
        dec_center=-34.50,
        distance_kpc=147.0
    )
    
    #Sculptor
    props1 = GalaxyProperties(
        r_p=0.280,           
        sigma_r=9.2,        
        q=0.67,            
        pa_deg=-2,
        inclination_deg=72.6,
        metallicity_mean=-1.68,
        metallicity_sigma=0.46,
        beta=0.4,         
        include_rotation=True,      
        v_rot=-3.00,                  
        include_metallicity=True,
        include_anisotropy=True,
        multi_pop=True,   
        ra_center=15.02,
        dec_center=-33.72,
        distance_kpc=86.0
    )
    
    #Sextans
    props1 = GalaxyProperties(
        r_p=0.413,           
        sigma_r=7.9,         
        q=0.70,              
        pa_deg=33,
        inclination_deg=70.9,
        metallicity_mean=-1.94,
        metallicity_sigma=0.47,
        beta=-0.3,         
        include_rotation=True,      
        v_rot=-0.61,                 
        include_metallicity=True,
        include_anisotropy=True,
        multi_pop=False,   
        ra_center=153.26,
        dec_center=-1.61,
        distance_kpc=86.0
    )
    
    #Draco
    props = GalaxyProperties(
        r_p=0.214,           
        sigma_r=9.1,         
        q=0.71,              
        pa_deg=87,
        inclination_deg=63.0,
        metallicity_mean=-1.98,
        metallicity_sigma=0.42,
        beta=-0.4,         
        include_rotation=True,      
        v_rot=0.95,                 
        include_metallicity=True,
        include_anisotropy=True,
        multi_pop=False,   
        ra_center=260.07,
        dec_center=57.92,
        distance_kpc=76.0
    )
    
    
    # === GENERATOR ===
    generator = EmpiricalDFMockGenerator(props, random_seed=42)
    
    # === MOCK GENERIEREN ===
    mock = generator.generate_mock_population(N_stars=5000, verbose=True)
    
    # === VALIDIERUNG ===
    generator.validate_mock_data(mock)

    # === LITERATURWERTE (UMi) ===
    umi_literature = {
        'r_pl': 0.402,           # Half-light radius [kpc]
        'sigma_v': 9.5,         # Geschwindigkeitsdispersion [km/s]
        'q': 0.45,              # Achsenverhältnis
        'beta_z': -0.3,          # Anisotropie
    }
    
    print("\n" + "="*60)
    print("VERGLEICH MIT LITERATURWERTEN (UMi)")
    print("="*60)
    
    print("\n📋 EINGABEPARAMETER vs. LITERATUR:")
    print(f"  r_pl:")
    print(f"    Input: {props.r_pl:.3f} kpc")
    print(f"    Literatur: {umi_literature['r_pl']:.3f} kpc ✓")
    
    print(f"\n  σ_v:")
    print(f"    Input: {props.sigma_r:.1f} km/s")
    print(f"    Literatur: {umi_literature['sigma_v']:.1f} km/s ✓")
    
    print(f"\n  q:")
    print(f"    Input: {props.q:.2f}")
    print(f"    Literatur: {umi_literature['q']:.2f} ✓")
    
    print(f"\n  β_z:")
    print(f"    Input: {props.beta:.2f}")
    print(f"    Literatur: {umi_literature['beta_z']:.2f} ✓")
    
    # === GENERIERTE vs. ERWARTETE WERTE ===
    print("\n" + "="*60)
    print("GENERIERTE vs. ERWARTETE WERTE")
    print("="*60)
    
    r_h_from_mock = np.median(mock['R_proj'])
    sigma_los_from_mock = mock['v_los'].std()
    cos_pa = np.cos(props.pa_rad)
    sin_pa = np.sin(props.pa_rad)
    x_orig = mock['x'] * cos_pa + mock['y'] * sin_pa
    y_orig = -mock['x'] * sin_pa + mock['y'] * cos_pa

    q_from_mock = y_orig.std() / x_orig.std()
    
    print(f"\n  r_h (Half-light radius):")
    print(f"    Erwartet: {props.r_pl:.3f} kpc")
    print(f"    Generiert: {r_h_from_mock:.3f} kpc")
    print(f"    Abweichung: {abs(r_h_from_mock - props.r_pl)/props.r_pl*100:.1f}%")
    
    print(f"\n  σ_los (Line-of-Sight Dispersion):")
    print(f"    Erwartet: {props.sigma_r:.1f} km/s")
    print(f"    Generiert: {sigma_los_from_mock:.1f} km/s")
    print(f"    Abweichung: {abs(sigma_los_from_mock - props.sigma_r)/props.sigma_r*100:.1f}%")
    
    print(f"\n  q (Achsenverhältnis):")
    print(f"    Erwartet: {props.q:.2f}")
    print(f"    Generiert: {q_from_mock:.2f}")
    print(f"    Abweichung: {abs(q_from_mock - props.q)/props.q*100:.1f}%")
    
    print("\n" + "="*60 + "\n")
    
    # === PLOTS ===
    print("📊 Erstelle Visualisierungen...")
    
    # Import simple_stellar_plot
    import sys
    sys.path.insert(0, '.')
    from simple_stellar_plot import plot_stellar_positions_2d
    import matplotlib.pyplot as plt
    
    # Plot 1: Räumliche Verteilung
    positions = np.array([mock['x'].values, mock['y'].values, mock['z'].values])
    plot_stellar_plot_2d = plot_stellar_positions_2d(
        positions=positions,
        sample_size=len(mock),
        r_pl=generator.props.r_pl,
        save_path='mock_stellar_positions.png'
    )
    
    # Plot 2: Kinematische Verteilungen
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # v_los Histogramm
    axes[0, 0].hist(mock['v_los'], bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].axvline(mock['v_los'].mean(), color='red', linestyle='--', linewidth=2, label=f'μ={mock["v_los"].mean():.1f}')
    axes[0, 0].axvline(0, color='green', linestyle=':', linewidth=2, label='v_los=0')
    axes[0, 0].set_xlabel('v_los [km/s]')
    axes[0, 0].set_ylabel('Counts')
    axes[0, 0].set_title(f'Line-of-Sight Velocity (σ={mock["v_los"].std():.1f} km/s)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # vx Histogramm
    axes[0, 1].hist(mock['vx'], bins=30, alpha=0.7, color='cyan', edgecolor='black')
    axes[0, 1].set_xlabel('vx [km/s]')
    axes[0, 1].set_ylabel('Counts')
    axes[0, 1].set_title(f'X-Velocity (σ={mock["vx"].std():.1f} km/s)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # vy Histogramm
    axes[0, 2].hist(mock['vy'], bins=30, alpha=0.7, color='magenta', edgecolor='black')
    axes[0, 2].set_xlabel('vy [km/s]')
    axes[0, 2].set_ylabel('Counts')
    axes[0, 2].set_title(f'Y-Velocity (σ={mock["vy"].std():.1f} km/s)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # vz Histogramm
    axes[1, 0].hist(mock['vz'], bins=30, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 0].set_xlabel('vz [km/s]')
    axes[1, 0].set_ylabel('Counts')
    axes[1, 0].set_title(f'Z-Velocity (σ={mock["vz"].std():.1f} km/s)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Metallizität
    axes[1, 1].hist(mock['[Fe/H]'], bins=30, alpha=0.7, color='red', edgecolor='black')
    axes[1, 1].axvline(mock['[Fe/H]'].mean(), color='darkred', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('[Fe/H]')
    axes[1, 1].set_ylabel('Counts')
    axes[1, 1].set_title(f'Metallicity (μ={mock["[Fe/H]"].mean():.2f}, σ={mock["[Fe/H]"].std():.2f})')
    axes[1, 1].grid(True, alpha=0.3)
    
    # R_proj vs v_los
    scatter = axes[1, 2].scatter(mock['R_proj'], mock['v_los'], alpha=0.5, s=10, c=mock['[Fe/H]'], cmap='viridis')
    axes[1, 2].axhline(0, color='red', linestyle='--', alpha=0.5)
    axes[1, 2].set_xlabel('R_proj [kpc]')
    axes[1, 2].set_ylabel('v_los [km/s]')
    axes[1, 2].set_title('Radius vs Line-of-Sight Velocity')
    cbar = plt.colorbar(scatter, ax=axes[1, 2])
    cbar.set_label('[Fe/H]')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mock_kinematics.png', dpi=300, bbox_inches='tight')
    print("  ✓ Kinematik-Plot gespeichert: mock_kinematics.png")
    plt.show()
    
    # === EXPORT ===
    mock_keck = generator.export_mock_to_keck_format(mock, output_filename="mock_keck_format_.csv")
    
    print("\n✅ Alle Plots und Analysen abgeschlossen!")



    if props.multi_pop == True:

    #Ursa Minor
        # Metal-rich
        pop_mr1 = PopulationProperties(
            name="Metal-rich",
            r_p=0.444,
            sigma_r=4.9,
            q=0.25,
            pa_deg=40,
            inclination_deg=79.2,
            metallicity_mean=-2.05,
            metallicity_sigma=0.26,
            beta=-0.3,
            fraction=0.35,
            v_rot=0.03,
            ra_center=227.24,
            dec_center=67.22,
            distance_kpc=76.0
            )
        # Metal-poor
        pop_mp1 = PopulationProperties(
            name="Metal-poor",
            r_p=0.457,
            sigma_r=11.5,
            q=0.67,
            pa_deg=40,
            inclination_deg=79.2,
            metallicity_mean=-2.29,
            metallicity_sigma=0.36,
            beta=-0.3,
            fraction=0.65,
            v_rot=0.03
            )
        
    #Carina
        # Metal-rich (jung)
        pop_mr1 = PopulationProperties(
            name="Metal-rich",
            r_p=0.287,
            sigma_r=7.6,
            q=0.79,
            pa_deg=30,
            inclination_deg=70.7,
            metallicity_mean=-1.75,
            metallicity_sigma=0.21,
            beta=-0.3,
            fraction=0.57,
            v_rot=0.03,
            ra_center=100.41,
            dec_center=-50.96,
            distance_kpc=105.0
            )
        # Metal-poor (alt)
        pop_mp1 = PopulationProperties(
            name="Metal-poor",
            r_p=0.425,
            sigma_r=10.4,
            q=0.71,
            pa_deg=30,
            inclination_deg=70.7,
            metallicity_mean=-2.15,
            metallicity_sigma=0.28,
            beta=-0.3,
            fraction=0.43,
            v_rot=0.03
            )
        
    #Fornax (Amorisco 2012)
        # Metal-rich (jung)
        pop_mr1 = PopulationProperties(
            name="Metal-rich",
            r_p=0.556,
            sigma_r=10.0,
            q=0.71,
            pa_deg=45,
            inclination_deg=72.3,
            metallicity_mean=-0.86,
            metallicity_sigma=0.23,
            beta=-0.0,
            fraction=0.60,
            v_rot=-2.77,
            ra_center=39.96,
            dec_center=-34.50,
            distance_kpc=147.0
            )
        # Metal-poor (alt)
        pop_mp1 = PopulationProperties(
            name="Metal-poor",
            r_p=0.860,
            sigma_r=14.4,
            q=0.71,
            pa_deg=45,
            inclination_deg=72.3,
            metallicity_mean=-1.32,
            metallicity_sigma=0.29,
            beta=-0.0,
            fraction=0.40,
            v_rot=-2.77
            )
        
    #Sculptor Amorisco 2012b , Battaglia 2008
        # Metal-rich (jung)
        pop_mr = PopulationProperties(
            name="Metal-rich",
            r_p=0.217,
            sigma_r=5.5,
            q=0.67,
            pa_deg=-2,
            inclination_deg=72.6,
            metallicity_mean=-1.4,
            metallicity_sigma=0.6,
            beta=0.4,
            fraction=0.30,
            v_rot=-3.00,
            ra_center=15.02,
            dec_center=-33.72,
            distance_kpc=86.0
            )
        # Metal-poor (alt)
        pop_mp = PopulationProperties(
            name="Metal-poor",
            r_p=0.341,
            sigma_r=10.6,
            q=0.67,
            pa_deg=-2,
            inclination_deg=72.6,
            metallicity_mean=-2.0,
            metallicity_sigma=0.6,
            beta=0.4,
            fraction=0.70,
            v_rot=-3.00
            )
        

        gen_two = EmpiricalDFMockGeneratorWithPopulations(pop_mr, pop_mp, random_seed=42)
        mock_two = gen_two.generate_mock_population(N_stars=5000, verbose=False)

        print(f"Two-Pop Mock: {len(mock_two)} Sterne")
        print(f"Populationen: {mock_two['population'].unique()}\n")
        
        # Trenne
        mr = mock_two[mock_two['population'] == 'Metal-rich']
        mp = mock_two[mock_two['population'] == 'Metal-poor']
        
        print(f"Metal-rich ({len(mr)} Sterne):")
        print(f"  σ_los = {mr['v_los'].std():.1f} km/s (erwartet 5.2)")
        print(f"  [Fe/H] = {mr['[Fe/H]'].mean():.2f} ± {mr['[Fe/H]'].std():.2f}")
        print(f"  R_proj = {mr['R_proj'].mean():.3f} kpc\n")
        
        print(f"Metal-poor ({len(mp)} Sterne):")
        print(f"  σ_los = {mp['v_los'].std():.1f} km/s (erwartet 8.5)")
        print(f"  [Fe/H] = {mp['[Fe/H]'].mean():.2f} ± {mp['[Fe/H]'].std():.2f}")
        print(f"  R_proj = {mp['R_proj'].mean():.3f} kpc\n")
        
        # Korrelation
        corr = np.corrcoef(mock_two['[Fe/H]'], mock_two['v_los'])[0, 1]
        print(f"Correlation [Fe/H]-σ_los: {corr:.3f} (negativ = gut!)\n")
        
        
        metal_rich = mock_two[mock_two['population'] == 'Metal-rich']
        metal_poor = mock_two[mock_two['population'] == 'Metal-poor']
        
        
        
        positions = np.array([mock_two['x'].values, mock_two['y'].values, mock_two['z'].values])
        plot_stellar_plot_2d = plot_stellar_positions_2d(
            positions=positions,
            sample_size=len(mock),
            r_pl=generator.props.r_pl,
            save_path='mock_2_stellar_positions.png'
        )
        
        
        
        # ============================================================================
        # PLOT 1: Radiale Profile
        # ============================================================================
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        
        # Surface density
        ax = axes[0, 0]
        for data, label, color in [(metal_rich, 'Metal-rich', 'blue'), 
                                   (metal_poor, 'Metal-poor', 'red'),
                                   (mock_two, 'Combined', 'black')]:
            r_bins = np.linspace(0, data['R_proj'].max(), 15)
            counts, bin_edges = np.histogram(data['R_proj'], bins=r_bins)
            r_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            bin_areas = np.pi * (bin_edges[1:]**2 - bin_edges[:-1]**2)
            density = counts / bin_areas
            ax.plot(r_centers, density, 'o-', label=label, color=color, linewidth=2)
        ax.set_xlabel('R_proj [kpc]')
        ax.set_ylabel('Surface Density [stars/kpc²]')
        ax.set_title('Surface Density Profile')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Velocity dispersion
        ax = axes[0, 1]
        for data, label, color in [(metal_rich, 'Metal-rich', 'blue'), 
                                   (metal_poor, 'Metal-poor', 'red'),
                                   (mock_two, 'Combined', 'black')]:
            r_bins = np.linspace(0, data['R_proj'].max(), 12)
            sigma, _, _ = binned_statistic(data['R_proj'], data['v_los'], 
                                   statistic='std', bins=r_bins)
            r_centers = (r_bins[:-1] + r_bins[1:]) / 2
            ax.plot(r_centers, sigma, 'o-', label=label, color=color, linewidth=2)
        ax.set_xlabel('R_proj [kpc]')
        ax.set_ylabel('σ_los [km/s]')
        ax.set_title('Velocity Dispersion')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Mean velocity
        ax = axes[0, 2]
        for data, label, color in [(metal_rich, 'Metal-rich', 'blue'), 
                                   (metal_poor, 'Metal-poor', 'red'),
                                   (mock_two, 'Combined', 'black')]:
            r_bins = np.linspace(0, data['R_proj'].max(), 12)
            v_mean, _, _ = binned_statistic(data['R_proj'], data['v_los'], 
                                            statistic='mean', bins=r_bins)
            r_centers = (r_bins[:-1] + r_bins[1:]) / 2
            ax.plot(r_centers, v_mean, 'o-', label=label, color=color, linewidth=2)
        ax.axhline(0, color='gray', linestyle=':')
        ax.set_xlabel('R_proj [kpc]')
        ax.set_ylabel('Mean v_los [km/s]')
        ax.set_title('Mean Velocity')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Metallicity
        ax = axes[1, 0]
        for data, label, color in [(metal_rich, 'Metal-rich', 'blue'), 
                                   (metal_poor, 'Metal-poor', 'red'),
                                   (mock_two, 'Combined', 'black')]:
            r_bins = np.linspace(0, data['R_proj'].max(), 12)
            feh_mean, _, _ = binned_statistic(data['R_proj'], data['[Fe/H]'], 
                                              statistic='mean', bins=r_bins)
            r_centers = (r_bins[:-1] + r_bins[1:]) / 2
            ax.plot(r_centers, feh_mean, 'o-', label=label, color=color, linewidth=2)
        ax.set_xlabel('R_proj [kpc]')
        ax.set_ylabel('[Fe/H]')
        ax.set_title('Mean Metallicity')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Half-light radii
        ax = axes[1, 1]
        r_h_mr = np.percentile(metal_rich['R_proj'], 50)
        r_h_mp = np.percentile(metal_poor['R_proj'], 50)
        r_h_all = np.percentile(mock_two['R_proj'], 50)
        ax.bar(['Metal-rich', 'Metal-poor', 'Combined'], 
               [r_h_mr, r_h_mp, r_h_all], 
               color=['blue', 'red', 'black'], alpha=0.7, edgecolor='black')
        ax.set_ylabel('Half-light Radius [kpc]')
        ax.set_title('r_h Comparison')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Anisotropy
        ax = axes[1, 2]
        for data, label, color in [(metal_rich, 'Metal-rich', 'blue'), 
                                   (metal_poor, 'Metal-poor', 'red'),
                                   (mock_two, 'Combined', 'black')]:
            r_bins = np.linspace(0, data['R_proj'].max(), 12)
            sigma_r, _, _ = binned_statistic(data['R_proj'], data['v_los'], 
                                             statistic='std', bins=r_bins)
        v_tan = np.sqrt(data['vx']**2 + data['vy']**2)
        sigma_t, _, _ = binned_statistic(data['R_proj'], v_tan, 
                                         statistic='std', bins=r_bins)
        beta = 1 - sigma_t**2 / (2*sigma_r**2 + 1e-10)
        r_centers = (r_bins[:-1] + r_bins[1:]) / 2
        ax.plot(r_centers, beta, 'o-', label=label, color=color, linewidth=2)
        ax.axhline(0, color='gray', linestyle=':')
        ax.set_xlabel('R_proj [kpc]')
        ax.set_ylabel('Anisotropy β')
        ax.set_title('Velocity Anisotropy')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('two_pop_radial_profiles.png', dpi=300, bbox_inches='tight')
        plt.show()

# ============================================================================
# PLOT 2: Räumliche Verteilung
# ============================================================================

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Face-on (x-y)
        ax = axes[0]
        ax.scatter(metal_rich['x'], metal_rich['y'], alpha=0.5, s=15, label='Metal-rich', color='blue')
        ax.scatter(metal_poor['x'], metal_poor['y'], alpha=0.5, s=15, label='Metal-poor', color='red')
        ax.set_xlabel('x [kpc]')
        ax.set_ylabel('y [kpc]')
        ax.set_title('Face-on (x-y)')
        ax.axis('equal')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Edge-on (x-z)
        ax = axes[1]
        ax.scatter(metal_rich['x'], metal_rich['z'], alpha=0.5, s=15, label='Metal-rich', color='blue')
        ax.scatter(metal_poor['x'], metal_poor['z'], alpha=0.5, s=15, label='Metal-poor', color='red')
        ax.set_xlabel('x [kpc]')
        ax.set_ylabel('z [kpc]')
        ax.set_title('Edge-on (x-z)')
        ax.axis('equal')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # R_proj histogram
        ax = axes[2]
        ax.hist(metal_rich['R_proj'], bins=20, alpha=0.6, label='Metal-rich', color='blue', edgecolor='black')
        ax.hist(metal_poor['R_proj'], bins=20, alpha=0.6, label='Metal-poor', color='red', edgecolor='black')
        ax.set_xlabel('R_proj [kpc]')
        ax.set_ylabel('Counts')
        ax.set_title('Radius Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('two_pop_spatial.png', dpi=300, bbox_inches='tight')
        plt.show()

# ============================================================================
# PLOT 3: Kinematische Streudiagramme
# ============================================================================

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))

        # v_los Histogramme
        ax = axes[0, 0]
        ax.hist(metal_rich['v_los'], bins=25, alpha=0.6, label='Metal-rich', color='blue', edgecolor='black')
        ax.hist(metal_poor['v_los'], bins=25, alpha=0.6, label='Metal-poor', color='red', edgecolor='black')
        ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('v_los [km/s]')
        ax.set_ylabel('Counts')
        ax.set_title('Line-of-Sight Velocity')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # v_los vs R_proj
        ax = axes[0, 1]
        ax.scatter(metal_rich['R_proj'], metal_rich['v_los'], alpha=0.5, s=15, label='Metal-rich', color='blue')
        ax.scatter(metal_poor['R_proj'], metal_poor['v_los'], alpha=0.5, s=15, label='Metal-poor', color='red')
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('R_proj [kpc]')
        ax.set_ylabel('v_los [km/s]')
        ax.set_title('Velocity vs Radius')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # v_los vs [Fe/H]
        ax = axes[0, 2]
        ax.scatter(metal_rich['[Fe/H]'], metal_rich['v_los'], alpha=0.5, s=15, label='Metal-rich', color='blue')
        ax.scatter(metal_poor['[Fe/H]'], metal_poor['v_los'], alpha=0.5, s=15, label='Metal-poor', color='red')
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('[Fe/H]')
        ax.set_ylabel('v_los [km/s]')
        ax.set_title('Velocity vs Metallicity')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Metallicity Histogramme
        ax = axes[1, 0]
        ax.hist(metal_rich['[Fe/H]'], bins=20, alpha=0.6, label='Metal-rich', color='blue', edgecolor='black')
        ax.hist(metal_poor['[Fe/H]'], bins=20, alpha=0.6, label='Metal-poor', color='red', edgecolor='black')
        ax.set_xlabel('[Fe/H]')
        ax.set_ylabel('Counts')
        ax.set_title('Metallicity Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # vx-vy
        ax = axes[1, 1]
        ax.scatter(metal_rich['vx'], metal_rich['vy'], alpha=0.5, s=15, label='Metal-rich', color='blue')
        ax.scatter(metal_poor['vx'], metal_poor['vy'], alpha=0.5, s=15, label='Metal-poor', color='red')
        ax.axhline(0, color='gray', linestyle='--', alpha=0.3)
        ax.axvline(0, color='gray', linestyle='--', alpha=0.3)
        ax.set_xlabel('vx [km/s]')
        ax.set_ylabel('vy [km/s]')
        ax.set_title('Velocity Space (vx-vy)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Summary table
        ax = axes[1, 2]
        ax.axis('off')
        summary_text = f"""
        Metal-rich ({len(metal_rich)} stars):
            r_h = {np.percentile(metal_rich['R_proj'], 50):.3f} kpc
            σ_los = {metal_rich['v_los'].std():.1f} km/s
            [Fe/H] = {metal_rich['[Fe/H]'].mean():.2f}±{metal_rich['[Fe/H]'].std():.2f}
            
        Metal-poor ({len(metal_poor)} stars):
            r_h = {np.percentile(metal_poor['R_proj'], 50):.3f} kpc
            σ_los = {metal_poor['v_los'].std():.1f} km/s
            [Fe/H] = {metal_poor['[Fe/H]'].mean():.2f}±{metal_poor['[Fe/H]'].std():.2f}
                
        Combined ({len(mock_two)} stars):
            r_h = {np.percentile(mock_two['R_proj'], 50):.3f} kpc
            σ_los = {mock_two['v_los'].std():.1f} km/s
        """
        ax.text(0.1, 0.9, summary_text, fontsize=10, family='monospace', 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                    
        plt.tight_layout()
        plt.savefig('two_pop_kinematics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # === EXPORT ===
        mock_keck = generator.export_mock_to_keck_format(mock_two, output_filename="two_pop_mock_.csv")
        print("\n Alle Plots und Analysen abgeschlossen!")