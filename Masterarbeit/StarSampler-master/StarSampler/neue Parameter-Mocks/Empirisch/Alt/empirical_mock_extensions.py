
# -*- coding: utf-8 -*-
"""
EXTENSIONS ZUM EMPIRICAL MOCK GENERATOR
Integrationen mit star_sampler.py und Jeans_Analyse_anisotrop.py
"""

import numpy as np
import pandas as pd
from typing import Callable, Tuple, Optional
from scipy.interpolate import interp1d
from empirical_mock_generator import EmpiricalDFMockGenerator, GalaxyProperties


# =============================================================================
# MODULE 1: INTEGRATION MIT STAR_SAMPLER (Rejection Sampling)
# =============================================================================

class StarSamplerIntegration:
    """
    Verwende star_sampler.py Rejection-Sampling für Mock-Erzeugung

    Diese Klasse wraps den star_sampler mit echten Galaxie-Daten
    um eine präzisere DF zu konstruieren.
    """

    def __init__(self, generator: EmpiricalDFMockGenerator):
        """
        Parameters
        ----------
        generator : EmpiricalDFMockGenerator
            Bereits initialisierter Generator
        """
        self.generator = generator
        self.props = generator.props

    def create_empirical_df(self) -> Callable:
        """
        Erstelle empirische Verteilungsfunktion basierend auf Galaxie-Parametern

        Returns
        -------
        callable
            f(r, vr, vt) = probability
        """

        def empirical_df(r_array, vr_array, vt_array):
            """
            Empirische DF konstruiert aus:
            - Plummer Raumdichte ν(r)
            - Geschwindigkeitsverteilung P(vr, vt | r)
            """

            # === TEIL 1: RAUMDICHTE ===
            # Plummer: ν(r) = (3 * a) / (4π * b³) * (1 + (r/b)²)^(-5/2)
            b = self.props.r_s
            a = self.props.r_h
            nu_r = (3 * a) / (4 * np.pi * b**3) * (1 + (r_array / b)**2)**(-2.5)

            # === TEIL 2: GESCHWINDIGKEITSVERTEILUNG ===
            # σ_r(r), σ_t(r) basierend auf Anisotropie
            sigma_r = self.generator.sigma_v_func(r_array)
            sigma_t = sigma_r * self.generator.sigma_theta_factor

            # Gaussian velocity distribution
            vr_pdf = (1 / (np.sqrt(2*np.pi) * sigma_r)) * np.exp(-vr_array**2 / (2 * sigma_r**2))
            vt_pdf = (1 / (np.sqrt(2*np.pi) * sigma_t)) * np.exp(-vt_array**2 / (2 * sigma_t**2))

            # === TEIL 3: KOMBINIERE (Separation of variables) ===
            # Jacobian: d³x d³v = r² dr × v² dv_r dv_t (in spherical coords)
            jacobian_spatial = r_array**2
            jacobian_velocity = vr_array**2  # eigentlich dv_r dv_t aber wir nutzen magnitude

            df = nu_r * vr_pdf * vt_pdf * jacobian_spatial

            return np.atleast_1d(df)

        return empirical_df

    def sample_with_rejection(self, N_stars: int, 
                             r_limits: Tuple[float, float] = (0.01, 10.0),
                             v_limits: Tuple[float, float] = (0.1, 50.0),
                             verbose: bool = True) -> pd.DataFrame:
        """
        Nutze Rejection Sampling aus star_sampler.py

        Parameters
        ----------
        N_stars : int
            Anzahl zu erzeugender Sterne
        r_limits : tuple
            (r_min, r_max) für räumliches Sampling
        v_limits : tuple
            (v_min, v_max) für Geschwindigkeit
        verbose : bool
            Ausgabe-Information

        Returns
        -------
        pd.DataFrame
            Mock-Katalog
        """

        # Erstelle empirische DF
        empirical_df = self.create_empirical_df()

        # Finde Maximum für Rejection Sampling
        # (brute-force über representative points)
        r_test = np.array([self.props.r_h, self.props.r_s])
        v_test = np.array([0.5, 1.0]) * self.props.sigma_v

        max_val = 0
        for r in r_test:
            for vr in v_test:
                for vt in v_test:
                    val = empirical_df(np.array([r]), np.array([vr]), np.array([vt]))[0]
                    max_val = max(max_val, val)

        max_val *= 1.2  # Buffer

        if verbose:
            print(f"Starte Rejection Sampling mit max_df = {max_val:.4e}")

        # === REJECTION SAMPLING LOOP ===
        samples_r = []
        samples_vr = []
        samples_vt = []
        n_proposed = 0

        while len(samples_r) < N_stars:
            # Sample aus uniform distribution
            n_prop = max(1000, int(N_stars * 1.5 / (len(samples_r) + 1)))

            r_prop = np.random.uniform(r_limits[0], r_limits[1], n_prop)
            vr_prop = np.random.uniform(-v_limits[1], v_limits[1], n_prop)
            vt_prop = np.random.uniform(0, v_limits[1], n_prop)

            # Berechne DF-Werte
            df_vals = empirical_df(r_prop, vr_prop, vt_prop)

            # Accept-Reject
            u = np.random.uniform(0, 1, n_prop)
            accept = u < (df_vals / max_val)

            # Sammle akzeptierte Samples
            samples_r.extend(r_prop[accept])
            samples_vr.extend(vr_prop[accept])
            samples_vt.extend(vt_prop[accept])

            n_proposed += n_prop

            if verbose and len(samples_r) % 500 == 0:
                eff = len(samples_r) / n_proposed
                print(f"  {len(samples_r)}/{N_stars} samples, efficiency={eff:.3f}")

        # Trimme auf genau N_stars
        samples_r = np.array(samples_r)[:N_stars]
        samples_vr = np.array(samples_vr)[:N_stars]
        samples_vt = np.array(samples_vt)[:N_stars]

        # Konvertiere zu Los-Geschwindigkeit
        # Nutze geometrische Projektion
        theta = np.arccos(np.random.uniform(-1, 1, N_stars))
        v_los = samples_vr * np.cos(theta) + samples_vt * np.sin(theta)

        # Erstelle DataFrame wie in generate_mock_population
        R_proj = samples_r  # Vereinfachung

        if self.props.include_rotation:
            v_rot_term = self.props.v_rot * (1 - np.exp(-R_proj / self.props.r_h))
            v_los += v_rot_term

        # Konvertiere zu kartesisch
        x, y, z, vx, vy, vz = self.generator._to_cartesian(samples_r, v_los)

        # Sample Metallizität
        if self.props.include_metallicity:
            fe_h = np.random.normal(
                self.props.metallicity_mean,
                self.props.metallicity_sigma,
                N_stars
            )
        else:
            fe_h = np.full(N_stars, self.props.metallicity_mean)

        # Erstelle DataFrame
        mock_data = pd.DataFrame({
            'r_3d': samples_r,
            'R_proj': R_proj,
            'v_los': v_los,
            'v_los_error': np.random.normal(0, 3.0, N_stars),
            '[Fe/H]': fe_h,
            '[Fe/H]_error': np.random.normal(0, 0.1, N_stars),
            'x': x,
            'y': y,
            'z': z,
            'vx': vx,
            'vy': vy,
            'vz': vz,
        })

        if verbose:
            print(f"✓ Rejection Sampling abgeschlossen")
            print(f"  Efficiency: {N_stars / n_proposed:.3f}")
            print(f"  Sterne generiert: {len(mock_data)}")

        return mock_data


# =============================================================================
# MODULE 2: DATENEXTRAKTION AUS JEANS_ANALYSE_ANISOTROP
# =============================================================================

class JeansAnalysisExtractor:
    """
    Extrahiere Galaxie-Parameter aus Ergebnissen von Jeans_Analyse_anisotrop.py
    """

    @staticmethod
    def load_from_jeans_fit(fit_params: dict, 
                           data_file: str = None) -> GalaxyProperties:
        """
        Konstruiere GalaxyProperties aus Jeans-Fit-Ergebnissen

        Parameters
        ----------
        fit_params : dict
            Dictionary mit gefitteten Parametern:
            - 'rho_0': DM Normalisierung
            - 'r_s': DM Skalierungsradius
            - 'gamma': gNFW Steigung
            - 'beta': Anisotropie-Parameter
            - 'sigma_v': Geschwindigkeitsdispersion (gemessen)
            - 'v_rot': Rotation (gemessen)

        data_file : str, optional
            CSV-Datei mit Galaxie-Daten (r, [Fe/H], etc.)

        Returns
        -------
        GalaxyProperties
            Container mit allen Parametern
        """

        # Lade echte Daten wenn verfügbar
        if data_file:
            data = pd.read_csv(data_file)

            # Extrahiere statistische Parameter
            metallicity_mean = data['[Fe/H]'].mean()
            metallicity_sigma = data['[Fe/H]'].std()

            # Räumliche Ausdehnung
            r_h = np.percentile(data['r'], 50)  # Median als Halbmassenhalbradius

        else:
            # Defaults
            metallicity_mean = -2.0
            metallicity_sigma = 0.2
            r_h = 0.3

        # Erstelle GalaxyProperties
        props = GalaxyProperties(
            # Kinetische Parameter aus Jeans-Fit
            sigma_v=fit_params.get('sigma_v', 8.0),
            beta_z=fit_params.get('beta', 0.0),
            v_rot=fit_params.get('v_rot', 0.2),

            # Strukturparameter
            r_h=r_h,
            r_s=r_h * 0.7463,  # Konvention für Plummer
            q=fit_params.get('q', 0.55),
            epsilon=1 - fit_params.get('q', 0.55),

            # Externe Parameter aus Jeans-Fit
            distance=fit_params.get('distance', 80.0),
            alpha_dm=fit_params.get('gamma', 0.5),
            rho_0=fit_params.get('rho_0', 6.4e7),
            r_s_dm=fit_params.get('r_s', 1.0),

            # Chemische Parameter
            metallicity_mean=metallicity_mean,
            metallicity_sigma=metallicity_sigma,
        )

        return props

    @staticmethod
    def extract_from_csv(csv_path: str) -> Tuple[GalaxyProperties, pd.DataFrame]:
        """
        Lade echte Galaxie-Daten und extrahiere Parameter

        Parameters
        ----------
        csv_path : str
            Pfad zu CSV-Datei mit Sternendaten
            (erwartet Spalten: r, v_los, [Fe/H])

        Returns
        -------
        tuple
            (GalaxyProperties, echte Daten als DataFrame)
        """

        # Lade Daten
        data = pd.read_csv(csv_path)

        # Extrahiere Parameter
        sigma_v = data['v_los'].std()
        metallicity_mean = data['[Fe/H]'].mean()
        metallicity_sigma = data['[Fe/H]'].std()
        r_h = np.percentile(data['r'], 50)

        # Anisotropie (aus Unterschiede der Dispersionen)
        # Dies könnte aus Binned-Profilen gemacht werden
        beta_z = 0.0  # Default

        # Erstelle Properties
        props = GalaxyProperties(
            sigma_v=sigma_v,
            beta_z=beta_z,
            v_rot=0.2,
            r_h=r_h,
            r_s=r_h * 0.7463,
            q=0.55,
            epsilon=0.45,
            distance=80.0,
            alpha_dm=0.5,
            rho_0=6.4e7,
            r_s_dm=1.0,
            metallicity_mean=metallicity_mean,
            metallicity_sigma=metallicity_sigma,
        )

        return props, data


# =============================================================================
# MODULE 3: MULTI-POPULATION MOCK GENERATION
# =============================================================================

class MultiPopulationMockGenerator:
    """
    Erzeuge Mock-Daten für ZWEI Populationen (metallreich + metallarm)

    Wie in Sculptor (Zhu et al. 2016) und anderen dSph-Galaxien
    """

    def __init__(self, 
                 red_props: GalaxyProperties,  # Metal-rich
                 blue_props: GalaxyProperties):  # Metal-poor
        """
        Parameters
        ----------
        red_props : GalaxyProperties
            Parameter für metallreiche Population
        blue_props : GalaxyProperties
            Parameter für metallpobre Population
        """

        self.red_generator = EmpiricalDFMockGenerator(red_props)
        self.blue_generator = EmpiricalDFMockGenerator(blue_props)

        self.red_props = red_props
        self.blue_props = blue_props

    def generate_two_population_mock(self,
                                    N_red: int,
                                    N_blue: int,
                                    metallicity_separation: float = 0.25,
                                    verbose: bool = True) -> pd.DataFrame:
        """
        Erzeuge zwei Populationen

        Parameters
        ----------
        N_red : int
            Anzahl metallreicher Sterne
        N_blue : int
            Anzahl metallärmer Sterne
        metallicity_separation : float
            Separation zwischen den Metallizitätsverteilungen
        verbose : bool
            Output

        Returns
        -------
        pd.DataFrame
            Combined mock catalog mit Population-Markierung
        """

        if verbose:
            print(f"Erzeuge zwei-Population Mock-Katalog:")
            print(f"  RED (metallreich):  {N_red} Sterne")
            print(f"  BLUE (metallarm):   {N_blue} Sterne")

        # Erzeuge rote Population
        red_mock = self.red_generator.generate_mock_population(
            N_red, verbose=False
        )
        red_mock['population'] = 'red'

        # Erzeuge blaue Population
        blue_mock = self.blue_generator.generate_mock_population(
            N_blue, verbose=False
        )
        blue_mock['population'] = 'blue'

        # Kombiniere
        combined = pd.concat([red_mock, blue_mock], ignore_index=True)

        if verbose:
            print(f"✓ {len(combined)} Sterne insgesamt erzeugt")
            print(f"  RED [Fe/H]: {red_mock['[Fe/H]'].mean():.2f} ± {red_mock['[Fe/H]'].std():.2f}")
            print(f"  BLUE [Fe/H]: {blue_mock['[Fe/H]'].mean():.2f} ± {blue_mock['[Fe/H]'].std():.2f}")

        return combined


# =============================================================================
# BEISPIEL
# =============================================================================

if __name__ == "__main__":

    # === BEISPIEL 1: Rejection Sampling Integration ===
    print("=" * 60)
    print("BEISPIEL 1: Rejection Sampling Integration")
    print("=" * 60)

    from empirical_mock_generator import GalaxyProperties, EmpiricalDFMockGenerator

    props = GalaxyProperties(
        sigma_v=8.7, beta_z=0.0, v_rot=0.2,
        r_h=0.287, r_s=0.214, q=0.55, epsilon=0.45,
        distance=76.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
        metallicity_mean=-2.17, metallicity_sigma=0.15,
    )

    generator = EmpiricalDFMockGenerator(props)
    sampler_int = StarSamplerIntegration(generator)

    # Nutze Rejection Sampling
    mock_rej = sampler_int.sample_with_rejection(100, verbose=True)
    print(f"✓ {len(mock_rej)} Sterne via Rejection Sampling erzeugt\n")


    # === BEISPIEL 2: Multi-Population ===
    print("=" * 60)
    print("BEISPIEL 2: Multi-Population Mock Generation")
    print("=" * 60)

    red_props = GalaxyProperties(
        sigma_v=6.0, beta_z=0.0, v_rot=0.5,
        r_h=0.15, r_s=0.11, q=0.55, epsilon=0.45,
        distance=79.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
        metallicity_mean=-0.10, metallicity_sigma=0.12,
    )

    blue_props = GalaxyProperties(
        sigma_v=9.5, beta_z=0.1, v_rot=0.0,
        r_h=0.35, r_s=0.26, q=0.88, epsilon=0.12,
        distance=79.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
        metallicity_mean=-0.45, metallicity_sigma=0.15,
    )

    multi_gen = MultiPopulationMockGenerator(red_props, blue_props)
    mock_two_pop = multi_gen.generate_two_population_mock(300, 400, verbose=True)

    # Speichere
    mock_two_pop.to_csv('mock_two_population.csv', index=False)
    print("✓ Zwei-Population Mock gespeichert\n")
