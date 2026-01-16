"""
REFACTORED: EmpiricalDFMockGenerator 
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class GalaxyProperties:
    """
    Galaxis-Eigenschaften
    """
    def __init__(self,
                 r_h: float = 0.365,
                 sigma_r: float = 9.8,
                 q: float = 0.55,
                 pa_deg: float = 0.0,
                 metallicity_mean: float = -1.8,
                 metallicity_sigma: float = 0.4,
                 beta: float = 0.0,
                 include_rotation: bool = False,
                 v_rot: float = 0.0,
                 include_metallicity: bool = True,
                 include_anisotropy: bool = True):
        
        self.r_h = r_h  # Half-light radius [kpc]
        self.sigma_r = sigma_r  # Radiale Geschwindigkeitsdispersion sigma_r [km/s]
        self.q = q  # Achsenverhältnis (b/a)
        self.pa_rad = np.radians(pa_deg)
        self.pa_deg = pa_deg
        
        # === r_pl aus r_h ===
        factor = (0.5**(-2/3) - 1)**(-0.5)
        self.r_pl = factor * r_h
        print(f"✓ Plummer-Radius berechnet: r_pl = {self.r_pl:.6f} kpc")
        
        # Kinematik
        self.beta = beta  # Anisotropie
        self.include_rotation = include_rotation
        self.v_rot = v_rot  # Rotationsgeschwindigkeit (konstant, radiusunabhängig) [km/s]
        
        # Metallizität
        self.metallicity_mean = metallicity_mean
        self.metallicity_sigma = metallicity_sigma
        self.include_metallicity = include_metallicity
        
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
        r, x, y, z = self._sample_spatial_positions(N_stars)
        R_proj = np.sqrt(x**2 + y**2)
        
        if verbose:
            print(f"  ✓ Positionen gesampelt (aus Plummer-CDF)")
            print(f"    r (sphärisch): mean={r.mean():.3f}, median={np.median(r):.3f} kpc")
            print(f"    R_proj: mean={R_proj.mean():.3f}, median={np.median(R_proj):.3f} kpc")
            print(f"    Achsenverhältnis (σ_y/σ_x): {y.std()/x.std():.3f} (erwartet ≈ {self.q:.3f})")
        
        # === SCHRITT 2: GESCHWINDIGKEITEN ===
        v_los, vx, vy, vz = self._sample_velocities_full(r, R_proj, x, y, z)
        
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
    
    def _sample_spatial_positions(self, N_stars: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample räumliche Positionen aus Plummer-Dichte
        
        Vorgehen:
        1. Sample aus CDF der Plummer-Dichte → r (sphärisch)
        2. Konvertiere zu kartesisch (sphärisch)
        3. Stauchung mit q in y-Richtung
        
        Returns
        -------
        r, x, y, z : np.ndarray
            Sphärischer Radius und kartesische Koordinaten (mit q-Stauchung)
        """
        # === Sample sphärische Radien aus PLUMMER-CDF ===
        u = np.random.uniform(0, 1, N_stars)
        r = self.cdf_inv_3d(u)
        
        # === Random Winkel ===
        # Gleichmäßig auf Sphäre verteilt
        theta = np.arccos(np.random.uniform(-1, 1, N_stars))  # Polar angle
        phi = np.random.uniform(0, 2*np.pi, N_stars)           # Azimuthal angle
        
        # === Konvertiere zu kartesisch (SPHÄRISCH) ===
        x_sph = r * np.sin(theta) * np.cos(phi)
        y_sph = r * np.sin(theta) * np.sin(phi)
        z_sph = r * np.cos(theta)
        
        # === ANWENDE ACHSENVERHÄLTNIS q (STAUCHUNG) ===
        # Das ist der entscheidende Schritt: y wird mit q gestaucht!
        x = x_sph
        y = y_sph * self.q  # ← y-Richtung mit q skaliert
        z = z_sph
        
        cos_pa = np.cos(self.props.pa_rad)
        sin_pa = np.sin(self.props.pa_rad)
        
        x = x * cos_pa - y * sin_pa
        y = x * sin_pa + y * cos_pa
        z = z_sph
        
        return r, x, y, z
    
    def _sample_velocities_full(self,r: np.ndarray, R_proj: np.ndarray,x: np.ndarray,y: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
        # Lokale Geschwindigkeitsdispersion
        sigma_r_local = self.sigma_r_func(r)
        sigma_t_local = self.sigma_t_func(r)
        # --- 1. Zufällige (dispersive) Komponenten ---
        
        # Radiale Komponente in 3D
        v_r = np.random.normal(0, sigma_r_local, len(r))
        
        # Zwei tangentiale Komponenten
        v_t_mag = np.random.normal(0, sigma_t_local, len(r))
        phi_t = np.random.uniform(0, 2*np.pi, len(r))

        v_t1 = v_t_mag * np.cos(phi_t)
        v_t2 = v_t_mag * np.sin(phi_t)
        
        # Richtungsvektoren der sphärischen Basis (aus Position)
        # r-Einheitsvektor
        r_hat_x = x / r
        r_hat_y = y / r
        r_hat_z = z / r
        
        # Wähle zwei orthogonale Tangentialvektoren
        # t1 = in Richtung (z-Achse × r), t2 = r × t1
        # (damit sind t1, t2 orthogonal zu r_hat)
        kx, ky, kz = 0.0, 0.0, 1.0  # z-Achse
        t1_x = ky * r_hat_z - kz * r_hat_y
        t1_y = kz * r_hat_x - kx * r_hat_z
        t1_z = kx * r_hat_y - ky * r_hat_x
        t1_norm = np.sqrt(t1_x**2 + t1_y**2 + t1_z**2)
        # Falls r || z-Achse: ersatzweise x-Richtung
        mask = t1_norm == 0
        t1_x[mask], t1_y[mask], t1_z[mask] = 1.0, 0.0, 0.0
        t1_norm[mask] = 1.0
        t1_x /= t1_norm
        t1_y /= t1_norm
        t1_z /= t1_norm
        
        # t2 = r_hat × t1
        t2_x = r_hat_y * t1_z - r_hat_z * t1_y
        t2_y = r_hat_z * t1_x - r_hat_x * t1_z
        t2_z = r_hat_x * t1_y - r_hat_y * t1_x
        
        # Zusammensetzen der zufälligen 3D-Geschwindigkeit
        v_disp_x = v_r * r_hat_x + v_t1 * t1_x + v_t2 * t2_x
        v_disp_y = v_r * r_hat_y + v_t1 * t1_y + v_t2 * t2_y
        v_disp_z = v_r * r_hat_z + v_t1 * t1_z + v_t2 * t2_z
        
        # --- 2. Systematische Rotation um y-Achse mit konstantem Betrag v_rot ---
        
        v_rot = 0.0
        if self.props.include_rotation and self.props.v_rot > 0:
            v_rot = self.props.v_rot
        
        # Koordinaten im Rotations-Ebene (x–z-Ebene, Rotationsachse = y)
        # Winkel im x–z-Plane: φ_rot = atan2(x, z)
        phi_rot = np.arctan2(x, z)
        v_rot_x = v_rot * np.sin(phi_rot)
        v_rot_z = -v_rot * np.cos(phi_rot)
        v_rot_y = np.zeros_like(v_rot_x)
        
        
        vx = v_disp_x + v_rot_x
        vy = v_disp_y + v_rot_y
        vz = v_disp_z + v_rot_z
        
        cos_pa = np.cos(self.props.pa_rad)
        sin_pa = np.sin(self.props.pa_rad)
        vx = vx * cos_pa - vy * sin_pa
        vy = vx * sin_pa + vy * cos_pa
        vz = vz
        
        v_los = vz
        
        return v_los, vx, vy, vz
    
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


    def export_mock_to_keck_format(self, mock_df, ra_center: float = 227.27, dec_center: float = 67.23, distance_kpc: float = 76.0, output_filename: str = "mock_umi_keck_format.csv"):
        """
        Exportiere Mock-Daten im Keck/DEIMOS Format
        """
        
        # Konvertiere projizierte Koordinaten zurück zu RA/DEC
        delta_deg_per_kpc = np.degrees(1.0 / (distance_kpc * np.tan(np.radians(1/60))))
        delta_ra = mock_df['x'].values * delta_deg_per_kpc / np.cos(np.radians(dec_center))
        delta_dec = mock_df['y'].values * delta_deg_per_kpc
        
        ra = ra_center + delta_ra
        dec = dec_center + delta_dec
        
        # Erstelle CSV-DataFrame im Keck-Format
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
            'mem_dsph': 1.00,
            'mem_mr': -1,
            'comments': '',
        })
        
        # Speichere CSV
        mock_keck.to_csv(output_filename, index=False)
        
        
        
        return mock_keck
    
    def export_mock_to_keck_format(self, mock_df, ra_center: float = 227.27, dec_center: float = 67.23, distance_kpc: float = 76.0, output_filename: str = "mock_umi_keck_format.csv"):
        """
        Exportiere Mock-Daten im Keck/DEIMOS Format
        """
        arcsec_per_kpc = 206265 / distance_kpc  # 206265 arcsec/rad
        arcmin_per_kpc = arcsec_per_kpc / 60    # arcmin/kpc
        
        delta_ra_arcmin = mock_df['x'].values * arcmin_per_kpc / np.cos(np.radians(dec_center))
        delta_dec_arcmin = mock_df['y'].values * arcmin_per_kpc
        
        # Konvertiere zu Grad für RA/Dec-Spalten
        delta_ra_deg = delta_ra_arcmin / 60.0
        delta_dec_deg = delta_dec_arcmin / 60.0
        
        ra = ra_center + delta_ra_deg
        dec = dec_center + delta_dec_deg
        
        # Erstelle CSV-DataFrame im Keck-Format
        mock_keck = pd.DataFrame({
            'id': np.arange(1, len(mock_df) + 1),
            'source_id': -1,
            'megacam_id': -1,
            'ra': ra,      # Jetzt ~227.2° ± 0.01°
            'dec': dec,    # Jetzt ~67.22° ± 0.01°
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
    
        print(f"\n✅ Mock-Daten exportiert!")
        print(f"📁 Datei: {output_filename}")
        print(f" Sterne: {len(mock_keck)}")
        print(f" RA range: {ra.min():.4f} - {ra.max():.4f} deg")    # ~227.19 - 227.35°
        print(f" DEC range: {dec.min():.4f} - {dec.max():.4f} deg")  # ~67.20 - 67.26°
        return mock_keck
    
    
    

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    
    # === SETUP MIT KONSTANTER ROTATION UM GESTAUCHTE ACHSE ===
    props = GalaxyProperties(
        r_h=0.15,           # Half-light radius [kpc]
        sigma_r=9.8,         # Geschwindigkeitsdispersion [km/s]
        q=0.44,              # Achsenverhältnis (für UMi)
        pa_deg=28.8,
        metallicity_mean=-1.8,
        metallicity_sigma=0.4,
        beta=0.58,          # Isotrope Kinetik
        include_rotation=True,      # ← AKTIVIERT!
        v_rot=2.5,                  # ← Konstante Rotationsgeschwindigkeit [km/s]
        include_metallicity=True,
        include_anisotropy=True
    )
    
    # === GENERATOR ===
    generator = EmpiricalDFMockGenerator(props, random_seed=42)
    
    # === MOCK GENERIEREN ===
    mock = generator.generate_mock_population(N_stars=10000, verbose=True)
    
    # === VALIDIERUNG ===
    generator.validate_mock_data(mock)

    # === LITERATURWERTE (UMi) ===
    umi_literature = {
        'r_h': 0.365,           # Half-light radius [kpc]
        'sigma_v': 9.8,         # Geschwindigkeitsdispersion [km/s]
        'q': 0.44,              # Achsenverhältnis
        'beta_z': 0.0,          # Anisotropie
    }
    
    print("\n" + "="*60)
    print("VERGLEICH MIT LITERATURWERTEN (UMi)")
    print("="*60)
    
    print("\n📋 EINGABEPARAMETER vs. LITERATUR:")
    print(f"  r_h:")
    print(f"    Input: {props.r_h:.3f} kpc")
    print(f"    Literatur: {umi_literature['r_h']:.3f} kpc ✓")
    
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
    q_from_mock = mock['y'].std() / mock['x'].std()
    
    print(f"\n  r_h (Half-light radius):")
    print(f"    Erwartet: {props.r_h:.3f} kpc")
    print(f"    Generiert: {r_h_from_mock:.3f} kpc")
    print(f"    Abweichung: {abs(r_h_from_mock - props.r_h)/props.r_h*100:.1f}%")
    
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
    mock_keck = generator.export_mock_to_keck_format(
    mock,
    ra_center=227.27,
    dec_center=67.23,
    distance_kpc=76.0,
    output_filename="mock_umi_keck_format.csv"
)
    
    print("\n✅ Alle Plots und Analysen abgeschlossen!")





