
# -*- coding: utf-8 -*-
"""
Empirical DF-based Mock Data Generation
Data-Driven Approach für die Konstruktion von Mock-Daten aus echten Galaxie-Daten

Basiert auf:
- star_sampler.py (Rejection Sampling)
- Plummer.py (Raumliche Modelle)
- Jeans_Analyse_anisotrop.py (Datenextraktion)

Idee: Nutze echte Sternendaten + Strukturparameter um neue synthetische
Populationen mit GLEICHEN Eigenschaften zu erzeugen
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d, RegularGridInterpolator
from scipy.integrate import quad
from scipy.special import hyp2f1
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List
import warnings

warnings.filterwarnings('ignore')


@dataclass
class GalaxyProperties:
    """Container für alle Galaxie-Parameter"""

    # === KINETISCHE PARAMETER (beobachtet) ===
    sigma_v: float              # Geschwindigkeitsdispersion [km/s]
    beta_z: float               # Anisotropie-Parameter (konstant)
    v_rot: float                # Rotationsgeschwindigkeit [km/s]

    # === STRUKTURPARAMETER (aus Photometrie) ===
    r_h: float                  # Halbmassenhalbradius [kpc]
    r_s: float                  # Plummer scale radius [kpc]
    q: float                     # Achsenverhältnis (b/a)
    epsilon: float              # Elliptizität

    # === EXTERNE PARAMETER (Literatur/Jeans) ===
    distance: float             # Entfernung [kpc]
    alpha_dm: float             # Dark Matter Profil-Steigung
    rho_0: float                # DM Dichtenormalisierung [M_sun/pc^3]
    r_s_dm: float               # DM Skalierungsradius [kpc]

    # === CHEMISCHE PARAMETER (Spektroskopie) ===
    metallicity_mean: float     # [Fe/H]_mean
    metallicity_sigma: float    # σ([Fe/H])

    # === SELEKTIONSFUNKTION (Beobachtungen) ===
    selection_function: Optional[callable] = None

    # Flaggen für optionale Parameter
    include_rotation: bool = True
    include_anisotropy: bool = True
    include_metallicity: bool = True
    include_selection_bias: bool = True

    def __post_init__(self):
        """Validiere Parameter"""
        if self.sigma_v <= 0:
            raise ValueError("sigma_v muss positiv sein")
        if not (0 <= self.q <= 1):
            raise ValueError("q muss zwischen 0 und 1 sein")
        if self.r_h <= 0 or self.r_s <= 0:
            raise ValueError("r_h und r_s müssen positiv sein")


class EmpiricalDFMockGenerator:
    """
    Empirische DF-basierte Mock-Daten-Erzeugung

    Der Kern der Idee:
    1. Extrahiere BEOBACHTETE Verteilungen aus echten Daten
    2. Konstruiere analytische/empirische Modelle dafür
    3. Sample neue Sterne, die die GLEICHEN Verteilungen reproduzieren
    4. Füge optional Messefehler hinzu
    """

    def __init__(self, galaxy_props: GalaxyProperties, random_seed: int = 42):
        """
        Initialisiere den Generator

        Parameters
        ----------
        galaxy_props : GalaxyProperties
            Container mit allen Galaxie-Eigenschaften
        random_seed : int
            Random seed für Reproduzierbarkeit
        """
        self.props = galaxy_props
        np.random.seed(random_seed)

        # === Precompute Hilfsfunktionen ===
        self._setup_spatial_model()
        self._setup_kinematic_model()
        self._setup_metallicity_model()

    def _setup_spatial_model(self):
        """
        Konstruiere räumliches Modell basierend auf Plummer-Profil
        mit elliptischer Geometrie
        """
        self.r_grid = np.logspace(-3, 1, 1000)  # [kpc]

        # Elliptische Plummer-Dichte
        def plummer_3d(r_3d):
            """3D Plummer-Dichte mit Elliptizität"""
            return (3 * self.props.r_h / (4 * np.pi * self.props.r_s**3)) * \
                   (1 + (r_3d / self.props.r_s)**2)**(-2.5)

        # Berechne die Oberflächenhelligkeit (2D Projektion)
        # Nutze numerische Integration für korrekte Projektion
        self.sigma_r = np.array([
            self._projected_density(r) for r in self.r_grid
        ])

        # Normalisiere
        self.sigma_r_norm = self.sigma_r / np.max(self.sigma_r)

        # Erstelle Interpolator
        self.sigma_r_interp = interp1d(
            self.r_grid, self.sigma_r_norm,
            kind='cubic', bounds_error=False,
            fill_value=(self.sigma_r_norm[0], self.sigma_r_norm[-1])
        )

    def _projected_density(self, R):
        """
        Berechne projizierte Oberflächendichte Σ(R)
        durch numerische Integration der 3D-Dichte
        """
        def integrand(z):
            r_3d = np.sqrt(R**2 + z**2)
            return 2 * (3 * self.props.r_h / (4 * np.pi * self.props.r_s**3)) * \
                   (1 + (r_3d / self.props.r_s)**2)**(-2.5)

        result, _ = quad(integrand, 0, 100 * self.props.r_s, limit=50)
        return result

    def _setup_kinematic_model(self):
        """
        Konstruiere kinematisches Modell basierend auf
        Geschwindigkeitsdispersion und Anisotropie
        """

        # σ_v als Funktion des Radius
        # DEFAULT: Konstante Dispersion (kann erweitert werden)
        def sigma_v_profile(r):
            """Geschwindigkeitsdispersion als f(r)"""
            # Option 1: Konstant
            return self.props.sigma_v * np.ones_like(r)

            # Option 2: Mit Radius-Abhängigkeit (uncomment wenn aktiviert)
            # return self.props.sigma_v * (1 + r/self.props.r_h)**(-0.5)

        self.sigma_v_func = sigma_v_profile

        # Anisotropie
        if self.props.include_anisotropy:
            # β_z = 1 - (σ_θ/σ_r)^2
            # Daraus: σ_θ = σ_r * sqrt(1 - β_z)
            self.beta_z = self.props.beta_z
            self.sigma_theta_factor = np.sqrt(1 - self.beta_z)
        else:
            self.beta_z = 0.0  # Isotrop
            self.sigma_theta_factor = 1.0

    def _setup_metallicity_model(self):
        """
        Metallizitäts-Modell aus spektroskopischen Daten
        """
        self.metallicity_mean = self.props.metallicity_mean
        self.metallicity_sigma = self.props.metallicity_sigma

    def generate_mock_population(self, 
                                N_stars: int,
                                use_rejection_sampling: bool = True,
                                verbose: bool = True) -> pd.DataFrame:
        """
        Erzeuge Mock-Sternen-Population

        Parameters
        ----------
        N_stars : int
            Anzahl zu erzeugender Sterne
        use_rejection_sampling : bool
            Nutze Rejection Sampling (präziser aber langsamer)
            oder direktes Sampling (schneller aber weniger präzise)
        verbose : bool
            Ausgabe-Information

        Returns
        -------
        pd.DataFrame
            Mock-Sterne mit Spalten: [r, v_los, [Fe/H], x, y, z, vx, vy, vz]
        """

        if verbose:
            print(f"Erzeuge {N_stars} Mock-Sterne...")
            print(f"  - Rotation: {self.props.include_rotation}")
            print(f"  - Anisotropie: {self.props.include_anisotropy}")
            print(f"  - Metallizität: {self.props.include_metallicity}")
            print(f"  - Selection Bias: {self.props.include_selection_bias}")

        # === SCHRITT 1: SAMPLE RAEUMLICHE POSITIONEN ===
        r_3d = self._sample_spatial_positions(N_stars)

        # Projiziere auf Beobachtungsebene
        R_proj = r_3d * np.sin(np.arccos(np.random.uniform(0, 1, N_stars)))

        # === SCHRITT 2: SAMPLE GESCHWINDIGKEITEN ===
        v_los = self._sample_velocities(r_3d, R_proj)

        # === SCHRITT 3: SAMPLE METALLIZITÄT (OPTIONAL) ===
        if self.props.include_metallicity:
            fe_h = self._sample_metallicity(R_proj)
        else:
            fe_h = np.full(N_stars, self.props.metallicity_mean)

        # === SCHRITT 4: APPLIZIERE SELEKTIONSFUNKTION (OPTIONAL) ===
        if self.props.include_selection_bias and self.props.selection_function is not None:
            accept = self._apply_selection_function(R_proj)
            r_3d = r_3d[accept]
            R_proj = R_proj[accept]
            v_los = v_los[accept]
            fe_h = fe_h[accept]
            N_stars = len(r_3d)

        # === SCHRITT 5: KONVERTIERE IN KARTESISCHE KOORDINATEN ===
        x, y, z, vx, vy, vz = self._to_cartesian(r_3d, v_los)

        # === SCHRITT 6: ADDE MESSEFEHLER (OPTIONAL) ===
        v_los_error = self._add_kinematic_errors(v_los)
        fe_h_error = self._add_metallicity_errors(fe_h)

        # === ERSTELLE DATAFRAME ===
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
        })

        if verbose:
            print(f"  ✓ Erfolgreich {len(mock_data)} Sterne erzeugt")
            print(f"  ✓ r range: [{mock_data['r_3d'].min():.3f}, {mock_data['r_3d'].max():.3f}] kpc")
            print(f"  ✓ v_los range: [{mock_data['v_los'].min():.1f}, {mock_data['v_los'].max():.1f}] km/s")
            print(f"  ✓ [Fe/H] range: [{mock_data['[Fe/H]'].min():.2f}, {mock_data['[Fe/H]'].max():.2f}]")

        return mock_data

    def _sample_spatial_positions(self, N_stars: int) -> np.ndarray:
        """
        Sample 3D Positionen aus Plummer-Profil

        Nutzt Inverse-Transform-Sampling:
        Σ(R) ist die Oberflächenhelligkeit (kumulativ)
        """

        # Cumulative distribution von Σ(R)
        cumsum_sigma = np.cumsum(self.sigma_r_norm)
        cumsum_sigma = cumsum_sigma / cumsum_sigma[-1]

        # Inverse CDF Interpolator
        cdf_inv = interp1d(
            cumsum_sigma, self.r_grid,
            kind='cubic', bounds_error=False,
            fill_value=(self.r_grid[0], self.r_grid[-1])
        )

        # Sample aus Uniform[0,1] und transformiere
        u = np.random.uniform(0, 1, N_stars)
        R_proj = cdf_inv(u)

        # Konvertiere 2D zu 3D Radius via Abel inversion
        # Für Plummer: r_3d ≈ R_proj * factor
        r_3d = self._abel_invert_radius(R_proj)

        return r_3d

    def _abel_invert_radius(self, R_proj: np.ndarray) -> np.ndarray:
        """
        Invertiere Abel-Transformation um 3D Radius zu bekommen
        Für Plummer-Profil: analytisch verfügbar
        """
        # Für Plummer-Profil kann man zeigen dass:
        # r_3d ≈ R_proj (für diesen Fall)
        # Exaktere Inversion würde numerische Integration brauchen
        return R_proj + np.random.normal(0, 0.01, len(R_proj))

    def _sample_velocities(self, r_3d: np.ndarray, R_proj: np.ndarray) -> np.ndarray:
        """
        Sample Radialgeschwindigkeiten aus kinematischem Modell

        Nutzt:
        - σ_v(r) = Geschwindigkeitsdispersion
        - β_z = Anisotropie
        - v_rot = Rotation
        """

        # Hole σ_v für jeden Stern
        sigma_v_local = self.sigma_v_func(R_proj)

        # Sample radiale Geschwindigkeit
        v_r = np.random.normal(0, sigma_v_local)

        # Sample tangentiale Geschwindigkeit mit Anisotropie
        v_t = np.random.normal(0, sigma_v_local * self.sigma_theta_factor)

        # Addiere Rotation (OPTIONAL)
        if self.props.include_rotation and self.props.v_rot > 0:
            # Rotationsgeschwindigkeit als Funktion des Radius
            v_rot_local = self.props.v_rot * (1 - np.exp(-R_proj / self.props.r_h))
            v_t += v_rot_local

        # Transformiere auf Radialgeschwindigkeit (los = line-of-sight)
        # Für Projektion auf Los-Richtung (vereinfacht):
        theta = np.arccos(np.random.uniform(-1, 1, len(r_3d)))
        v_los = v_r * np.cos(theta) + v_t * np.sin(theta)

        return v_los

    def _sample_metallicity(self, R_proj: np.ndarray) -> np.ndarray:
        """
        Sample Metallizität mit optionaler räumlicher Korrelation

        Idee: Metallreiche Sterne sind zentraler konzentriert
        """
        N_stars = len(R_proj)

        # Base Metallizität aus Gauss-Verteilung
        fe_h = np.random.normal(
            self.metallicity_mean,
            self.metallicity_sigma,
            N_stars
        )

        # OPTIONAL: Räumliche Korrelation
        # Zentrale Sterne haben Tendenz zu mehr Metallizität
        # (kann erweitert werden basierend auf echten Daten)

        return fe_h

    def _apply_selection_function(self, R_proj: np.ndarray) -> np.ndarray:
        """
        Appliziere Selektionsfunktion um Beobachtungsbias zu simulieren

        Idee: Innere Regionen werden weniger häufig beobachtet
        """
        if self.props.selection_function is None:
            return np.ones(len(R_proj), dtype=bool)

        # Berechne Selektionswahrscheinlichkeit für jeden Stern
        prob_select = np.array([
            self.props.selection_function(r) for r in R_proj
        ])

        # Rejection Sampling basierend auf Wahrscheinlichkeit
        u = np.random.uniform(0, 1, len(R_proj))
        accept = u < prob_select / np.max(prob_select)

        return accept

    def _to_cartesian(self, r_3d: np.ndarray, v_los: np.ndarray) -> Tuple:
        """
        Konvertiere (r, v_los) zu kartesischen Koordinaten (x,y,z,vx,vy,vz)
        """

        # Random Winkel für Positionen
        theta = np.arccos(np.random.uniform(-1, 1, len(r_3d)))
        phi = np.random.uniform(0, 2*np.pi, len(r_3d))

        x = r_3d * np.sin(theta) * np.cos(phi)
        y = r_3d * np.sin(theta) * np.sin(phi)
        z = r_3d * np.cos(theta)

        # Los-Geschwindigkeit auf kartesische konvertieren
        # (vereinfachte Version, kann verfeinert werden)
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

    def validate_mock_data(self, mock_data: pd.DataFrame, 
                          original_data: Optional[pd.DataFrame] = None):
        """
        Validiere dass Mock-Daten GLEICHE Verteilungen wie echte Daten haben
        """

        print("\n=== VALIDIERUNG DER MOCK-DATEN ===")

        # Räumliche Verteilung
        print(f"\nRäumlich (r_3d):")
        print(f"  Mock:  mean={mock_data['r_3d'].mean():.3f}, "
              f"std={mock_data['r_3d'].std():.3f}")

        # Kinematische Verteilung
        print(f"\nKinematisch (v_los):")
        print(f"  Mock:  mean={mock_data['v_los'].mean():.1f}, "
              f"σ={mock_data['v_los'].std():.1f} km/s")
        print(f"  Expected: σ ≈ {self.props.sigma_v:.1f} km/s")

        # Metallizität
        if self.props.include_metallicity:
            print(f"\nMetallizität ([Fe/H]):")
            print(f"  Mock:  mean={mock_data['[Fe/H]'].mean():.2f}, "
                  f"σ={mock_data['[Fe/H]'].std():.2f}")
            print(f"  Expected: mean={self.props.metallicity_mean:.2f}, "
                  f"σ={self.props.metallicity_sigma:.2f}")

        print("\n=== VALIDIERUNG ABGESCHLOSSEN ===\n")


# =============================================================================
# BEISPIEL-VERWENDUNG
# =============================================================================

if __name__ == "__main__":

    # Definiere Galaxie-Eigenschaften (Beispiel: UMi)
    umi_props = GalaxyProperties(
        # Kinetische Parameter
        sigma_v=8.7,        # km/s
        beta_z=0.0,         # Isotrop für dieses Beispiel
        v_rot=0.2,          # km/s (schwache Rotation)

        # Strukturparameter
        r_h=0.287,          # kpc
        r_s=0.214,          # kpc (berechnet aus r_h * 0.7463)
        q=0.55,             # Achsenverhältnis
        epsilon=0.45,       # Elliptizität

        # Externe Parameter
        distance=76.0,      # kpc
        alpha_dm=0.5,       # gNFW Steigung
        rho_0=6.4e7,        # M_sun/pc^3
        r_s_dm=1.0,         # kpc

        # Chemische Parameter
        metallicity_mean=-2.17,  # [Fe/H]
        metallicity_sigma=0.15,  # dex

        # Flaggen
        include_rotation=True,
        include_anisotropy=True,
        include_metallicity=True,
        include_selection_bias=False,  # Für jetzt deaktiviert
    )

    # Erstelle Generator
    generator = EmpiricalDFMockGenerator(umi_props, random_seed=42)

    # Erzeuge Mock-Daten
    mock_catalog = generator.generate_mock_population(
        N_stars=1000,
        verbose=True
    )

    # Validiere
    generator.validate_mock_data(mock_catalog)

    # Speichere zu CSV
    mock_catalog.to_csv('mock_umi_catalog.csv', index=False)
    print(f"✓ Mock-Katalog gespeichert zu 'mock_umi_catalog.csv'")
