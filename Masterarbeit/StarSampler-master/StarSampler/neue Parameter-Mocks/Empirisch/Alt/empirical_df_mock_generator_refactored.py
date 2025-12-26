"""
REFACTORED: EmpiricalDFMockGenerator
- 3D Sampling (direkt, keine Abel-Projektion)
- Elliptische Plummer-Dichte mit q
- Keine unnötige Normalisierung
- Konsistent: r_pl = (0.5^(2/3) - 1)^(-0.5) * r_h
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class GalaxyProperties:
    """
    Galaxis-Eigenschaften (unverändert)
    """
    def __init__(self,
                 r_h: float = 0.365,
                 sigma_v: float = 9.8,
                 q: float = 0.55,
                 metallicity_mean: float = -1.8,
                 metallicity_sigma: float = 0.4,
                 beta_z: float = 0.0,
                 include_rotation: bool = False,
                 v_rot: float = 0.0,
                 include_metallicity: bool = True,
                 include_anisotropy: bool = True):
        
        self.r_h = r_h  # Half-light radius [kpc]
        self.sigma_v = sigma_v  # Geschwindigkeitsdispersion [km/s]
        self.q = q  # Achsenverhältnis (b/a)
        
        # === NEUE BERECHNUNG: r_pl aus r_h ===
        # r_pl = (0.5^(2/3) - 1)^(-0.5) * r_h
        factor = (0.5**(2/3) - 1)**(-0.5)
        self.r_pl = factor * r_h
        print(f"✓ Plummer-Radius berechnet: r_pl = {factor:.6f} * {r_h} = {self.r_pl:.6f} kpc")
        
        # Kinematik
        self.beta_z = beta_z  # Anisotropie
        self.include_rotation = include_rotation
        self.v_rot = v_rot
        
        # Metallizität
        self.metallicity_mean = metallicity_mean
        self.metallicity_sigma = metallicity_sigma
        self.include_metallicity = include_metallicity
        
        # Anisotropie
        self.include_anisotropy = include_anisotropy


class EmpiricalDFMockGenerator:
    """
    Erzeugt Mock-Populationen aus elliptischer Plummer-Dichte
    
    Basis: 3D elliptische Plummer-Dichte
      ν(m) = (3M / 4π r_pl³) × (1 + m²/r_pl²)^(-5/2)
    
    wobei:
      m = √(x² + (y/q)² + z²)  [elliptischer 3D Radius]
      q = Achsenverhältnis [b/a, typisch 0.55 für UMi]
    """
    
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
        
        print("\n" + "="*60)
        print("EMPIRICAL DF MOCK GENERATOR - REFACTORED")
        print("="*60)
        
        self._setup_spatial_model()
        self._setup_kinematic_model()
        self._setup_metallicity_model()
        
        print("="*60 + "\n")
    
    def _setup_spatial_model(self):
        """
        Elliptische 3D Plummer-Dichte 
        """
        print("🔧 Räumliches Modell aufgesetzt...")
        
        # Radius-Gitter für CDF
        self.r_grid = np.logspace(-3, 25*self.r_pl, 1000)  # [kpc]
        
        # === ANALYTISCHE 3D CDF ===
        # Für elliptische Plummer: M(m) / M_total = (m/r_pl)³ / (1 + m/r_pl)³
        
        r_norm = self.r_grid / self.props.r_pl
        
        # Kumulative Masse (CDF)
        # Diese Formel ist die analytische Lösung!
        m_3d = (r_norm**3) / (1 + r_norm)**3
        
        # Normalisiere auf [0, 1]
        self.m_3d_norm = m_3d / m_3d[-1]
        
        # Inverse CDF für Sampling via Inverse Transform Sampling
        self.cdf_inv_elliptic = interp1d(
            self.m_3d_norm, self.r_grid,
            kind='cubic',
            bounds_error=False,
            fill_value=(self.r_grid[0], self.r_grid[-1])
        )
        
        # Speichere Achsenverhältnis
        self.q = self.props.q
        
        print(f"  ✓ Elliptische 3D CDF erstellt (r_pl = {self.props.r_pl:.6f} kpc)")
        print(f"  ✓ Achsenverhältnis q = {self.q:.2f}")
        print(f"  ✓ Radius-Gitter: [{self.r_grid[0]:.3e}, {self.r_grid[-1]:.3f}] kpc")
    
    def _setup_kinematic_model(self):
        """
        Kinematisches Modell (unverändert von Original)
        
        σ_los wird NICHT von Elliptizität beeinflusst!
        q wirkt nur auf räumliche Struktur.
        """
        print("🔧 Kinematisches Modell aufgesetzt...")
        
        # Geschwindigkeitsdispersion (konstant, kann erweitert werden)
        def sigma_v_profile(r):
            return self.props.sigma_v * np.ones_like(r)
        
        self.sigma_v_func = sigma_v_profile
        
        # Anisotropie
        if self.props.include_anisotropy:
            self.beta_z = self.props.beta_z
            # σ_los = σ_v * √(1 - 2β_z/3)
            self.sigma_theta_factor = np.sqrt(1 - (2/3) * self.beta_z)
        else:
            self.beta_z = 0.0
            self.sigma_theta_factor = 1.0
        
        print(f"  ✓ σ_v = {self.props.sigma_v:.1f} km/s")
        print(f"  ✓ Anisotropie β_z = {self.beta_z:.2f}")
        print(f"  ✓ σ_theta/σ_r = {self.sigma_theta_factor:.3f}")
    
    def _setup_metallicity_model(self):
        """
        Metallizität (unverändert von Original)
        """
        print("🔧 Metallizitäts-Modell aufgesetzt...")
        
        self.metallicity_mean = self.props.metallicity_mean
        self.metallicity_sigma = self.props.metallicity_sigma
        
        if self.props.include_metallicity:
            print(f"  ✓ [Fe/H] = {self.metallicity_mean:.2f} ± {self.metallicity_sigma:.2f}")
        else:
            print(f"  ✓ [Fe/H] = konstant = {self.metallicity_mean:.2f}")
    
    def generate_mock_population(self,
                                N_stars: int,
                                verbose: bool = True) -> pd.DataFrame:
        """
        Erzeuge Mock-Population aus elliptischer Plummer-Dichte
        
        Parameters
        ----------
        N_stars : int
            Anzahl der Mock-Sterne
        verbose : bool
            Fortschritt anzeigen
        
        Returns
        -------
        pd.DataFrame
            Mock-Population mit Spalten:
            - m: elliptischer 3D Radius
            - r_sph: sphärischer 3D Radius (nur für Referenz)
            - x, y, z: kartesische Positionen
            - R_proj: projizierter Radius √(x²+y²)
            - v_los: Line-of-Sight Geschwindigkeit
            - v_los_error: Messfehler
            - [Fe/H]: Metallizität
            - [Fe/H]_error: Messfehler
            - vx, vy, vz: kartesische Geschwindigkeiten
        """
        
        if verbose:
            print(f"\n🌟 Generiere {N_stars} Mock-Sterne...\n")
        
        # === SCHRITT 1: RÄUMLICHE POSITIONEN ===
        m, x, y, z = self._sample_spatial_positions(N_stars)
        
        # Berechne sphärischen Radius (für Vergleich/Validierung)
        r_sph = np.sqrt(x**2 + y**2 + z**2)
        
        # Projizierter Radius (was Beobachter von oben sieht)
        R_proj = np.sqrt(x**2 + y**2)
        
        if verbose:
            print(f"  ✓ Positionen gesampelt")
            print(f"    m:     mean={m.mean():.3f}, median={np.median(m):.3f} kpc")
            print(f"    r_sph: mean={r_sph.mean():.3f}, median={np.median(r_sph):.3f} kpc")
            print(f"    R_proj: mean={R_proj.mean():.3f}, median={np.median(R_proj):.3f} kpc")
        
        # === SCHRITT 2: GESCHWINDIGKEITEN ===
        v_los = self._sample_velocities(m, R_proj, x, y, z)
        vx, vy, vz = self._los_to_cartesian_velocity(v_los, x, y, z, m)
        
        if verbose:
            print(f"  ✓ Geschwindigkeiten gesampelt")
            print(f"    v_los: σ={v_los.std():.1f} km/s (erwartet ~{self.props.sigma_v:.1f})")
            print(f"    |v_3d|: mean={np.sqrt(vx**2 + vy**2 + vz**2).mean():.1f} km/s")
        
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
            'm': m,                    # Elliptischer 3D Radius
            'r_sph': r_sph,           # Sphärischer 3D Radius (Referenz)
            'x': x,                    # kartesisch
            'y': y,
            'z': z,
            'R_proj': R_proj,         # Projizierte Radius (xy-Ebene)
            
            # Kinematik
            'v_los': v_los,           # Line-of-Sight Geschwindigkeit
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
        Sample räumliche Positionen aus elliptischer Plummer-Dichte
        
        Nutze elliptischen 3D Radius:
          m = √(x² + (y/q)² + z²)
        
        mit analytischer CDF:
          M(m) / M_total = (m/r_pl)³ / (1 + m/r_pl)³
        
        Returns
        -------
        m, x, y, z : np.ndarray
            Elliptischer Radius und kartesische Koordinaten
        """
        
        # === Sample elliptische Radien ===
        u = np.random.uniform(0, 1, N_stars)
        m = self.cdf_inv_elliptic(u)
        
        # === Random Winkel ===
        # Gleichmäßig auf Sphäre verteilt
        theta = np.arccos(np.random.uniform(-1, 1, N_stars))  # Polar angle
        phi = np.random.uniform(0, 2*np.pi, N_stars)           # Azimuthal angle
        
        # === Konvertiere zu kartesisch MIT ELLIPTIZITÄT ===
        # Das ist der Clou: wir konstruieren direkt auf dem Ellipsoid!
        
        x = m * np.sin(theta) * np.cos(phi)
        y = m * np.sin(theta) * np.sin(phi) * self.q  # ← q skaliert y!
        z = m * np.cos(theta)
        
        # Verifizierung: Punkte sollten exakt auf dem Ellipsoid liegen
        # m_verify = √(x² + (y/q)² + z²) sollte gleich m sein
        m_verify = np.sqrt(x**2 + (y/self.q)**2 + z**2)
        assert np.allclose(m, m_verify, rtol=1e-10), "Ellipsoid-Konsistenz verletzt!"
        
        return m, x, y, z
    
    def _sample_velocities(self, m: np.ndarray, R_proj: np.ndarray,
                          x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        Sample LoS Geschwindigkeiten
        
        Wichtig: v_los hängt NICHT von der Elliptizität ab!
        Nur von:
        - Geschwindigkeitsdispersion σ_v(R_proj)
        - Anisotropie β_z
        - Evtl. Rotation v_rot
        
        Die Elliptizität q beeinflusst nur die Positionen,
        nicht die Dynamik!
        """
        
        # Lokale Geschwindigkeitsdispersion
        # Könnte auch radial variieren: σ_v(R_proj)
        sigma_v_local = self.sigma_v_func(R_proj)
        
        # Sample radiale und tangentiale Komponenten
        v_r = np.random.normal(0, sigma_v_local, len(m))
        v_t = np.random.normal(0, sigma_v_local * self.sigma_theta_factor, len(m))
        
        # === Optional: Rotation ===
        if self.props.include_rotation and self.props.v_rot > 0:
            # Rotation nimmt mit Radius ab (z.B. exponentiell)
            v_rot_local = self.props.v_rot * np.exp(-R_proj / self.props.r_h)
            v_t += v_rot_local
        
        # === Projektion auf LoS ===
        # Random Winkel zwischen Geschwindigkeit und LoS-Richtung
        theta_los = np.arccos(np.random.uniform(-1, 1, len(m)))
        
        # v_los = radiale Komponente * cos(θ_los) + tangentiale * sin(θ_los)
        v_los = v_r * np.cos(theta_los) + v_t * np.sin(theta_los)
        
        return v_los
    
    def _sample_metallicity(self, R_proj: np.ndarray) -> np.ndarray:
        """
        Sample Metallizität [Fe/H]
        
        Konstant oder radial variabel
        """
        return np.random.normal(
            self.metallicity_mean,
            self.metallicity_sigma,
            len(R_proj)
        )
    
    def _los_to_cartesian_velocity(self, v_los: np.ndarray,
                                   x: np.ndarray, y: np.ndarray, z: np.ndarray,
                                   m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Konvertiere LoS Geschwindigkeit zu kartesischen Komponenten
        
        Das ist eine vereinfachte Version:
        LoS ist meist entlang z-Achse (Beobachter von oben)
        """
        
        # Vereinfachung: zufällige Richtung der Geschwindigkeit
        # (könnte sophistikierter gemacht werden)
        
        theta_vel = np.arccos(np.random.uniform(-1, 1, len(m)))
        phi_vel = np.random.uniform(0, 2*np.pi, len(m))
        
        v_mag = np.abs(v_los)
        
        vx = v_mag * np.sin(theta_vel) * np.cos(phi_vel)
        vy = v_mag * np.sin(theta_vel) * np.sin(phi_vel)
        vz = v_mag * np.cos(theta_vel)
        
        return vx, vy, vz
    
    def _add_kinematic_errors(self, v_los: np.ndarray) -> np.ndarray:
        """
        Addiere Messfehler auf v_los
        
        Typisch: ~3 km/s für dSph
        """
        return np.random.normal(0, 3.0, len(v_los))
    
    def _add_metallicity_errors(self, fe_h: np.ndarray) -> np.ndarray:
        """
        Addiere Messfehler auf [Fe/H]
        
        Typisch: ~0.1-0.2 dex für dSph
        """
        return np.random.normal(0, 0.1, len(fe_h))
    
    def validate_mock_data(self, mock_data: pd.DataFrame):
        """
        Validiere und zeige Zusammenfassung der Mock-Daten
        """
        print("\n" + "="*60)
        print("VALIDIERUNG MOCK-DATEN")
        print("="*60)
        
        print("\n📊 RÄUMLICHE STRUKTUR:")
        print(f"  m (elliptischer Radius):")
        print(f"    Mean: {mock_data['m'].mean():.3f} kpc")
        print(f"    Median: {mock_data['m'].median():.3f} kpc")
        print(f"    Std: {mock_data['m'].std():.3f} kpc")
        print(f"    Range: [{mock_data['m'].min():.3f}, {mock_data['m'].max():.3f}] kpc")
        
        print(f"\n  Sphärischer Radius (Referenz):")
        print(f"    Mean: {mock_data['r_sph'].mean():.3f} kpc")
        print(f"    Std: {mock_data['r_sph'].std():.3f} kpc")
        
        print(f"\n  Achsenverhältnis check:")
        ratio_y_x = mock_data['y'].std() / mock_data['x'].std()
        print(f"    σ_y / σ_x = {ratio_y_x:.3f} (erwartet ≈ {self.q:.3f})")
        print(f"    |y_max| / |x_max| = {mock_data['y'].abs().max() / mock_data['x'].abs().max():.3f}")
        
        print(f"\n  Projizierter Radius:")
        print(f"    Mean: {mock_data['R_proj'].mean():.3f} kpc")
        print(f"    Std: {mock_data['R_proj'].std():.3f} kpc")
        
        print(f"\n⚡ KINEMATIK:")
        print(f"  v_los:")
        print(f"    Mean: {mock_data['v_los'].mean():.1f} km/s")
        print(f"    Std (σ_los): {mock_data['v_los'].std():.1f} km/s")
        print(f"    (erwartet: σ_v ≈ {self.props.sigma_v:.1f} km/s)")
        
        print(f"\n  3D Geschwindigkeit:")
        v_3d = np.sqrt(mock_data['vx']**2 + mock_data['vy']**2 + mock_data['vz']**2)
        print(f"    Mean: {v_3d.mean():.1f} km/s")
        print(f"    Std: {v_3d.std():.1f} km/s")
        
        print(f"\n🧪 CHEMIE:")
        print(f"  [Fe/H]:")
        print(f"    Mean: {mock_data['[Fe/H]'].mean():.2f}")
        print(f"    Std: {mock_data['[Fe/H]'].std():.2f}")
        print(f"    (erwartet: {self.metallicity_mean:.2f} ± {self.metallicity_sigma:.2f})")
        
        print("\n" + "="*60 + "\n")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    
    # === SETUP ===
    props = GalaxyProperties(
        r_h=0.365,           # Half-light radius [kpc]
        sigma_v=9.8,         # Geschwindigkeitsdispersion [km/s]
        q=0.55,              # Achsenverhältnis (für UMi)
        metallicity_mean=-1.8,
        metallicity_sigma=0.4,
        beta_z=0.0,          # Isotrope Kinetik
        include_rotation=False,
        include_metallicity=True,
        include_anisotropy=True
    )
    
    # === GENERATOR ===
    generator = EmpiricalDFMockGenerator(props, random_seed=42)
    
    # === MOCK GENERIEREN ===
    mock = generator.generate_mock_population(N_stars=1000, verbose=True)
    
    # === VALIDIERUNG ===
    generator.validate_mock_data(mock)
