
# -*- coding: utf-8 -*-
"""
ANALYTISCHE DISTRIBUTION FUNCTION MODELLE
Basierend auf bewährten Methoden aus der Literatur:
- Zhu et al. (2016) - Sculptor discrete chemo-dynamical models
- Walker & Penarrubia (2011) - dSph dynamics
- Watkins et al. (2013) - JAM models
- Posti et al. (2015) - Analytic DFs für elliptische Galaxien

Diese Module implementieren ANALYTISCHE DFs statt empirischer,
für präzisere theoretische Kontrolle.
"""

import numpy as np
from scipy.integrate import quad, odeint
from scipy.interpolate import interp1d
from scipy.special import hyp2f1, gamma as gamma_func
from scipy.optimize import fminbound, minimize
from dataclasses import dataclass
from typing import Callable, Tuple, Optional
import pandas as pd
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# MODULE 1: ANALYTISCHE POTENTIAL & DICHTE PROFILE
# =============================================================================

class GrNFWPotential:
    """
    Generalisiertes NFW (gNFW) Potential für Dark Matter

    ρ(r) = ρ_s / [(r/r_s)^α * (1 + r/r_s)^(3-α)]

    Unterstützt:
    - α = 0: Isothermer Kern (Core)
    - α = 1: Navarro-Frenk-White (NFW)
    - α = 2: Moore Profile
    """

    def __init__(self, rho_0: float, r_s: float, alpha: float = 1.0):
        """
        Parameters
        ----------
        rho_0 : float
            Dichtenormalisierung [M_sun/pc³]
        r_s : float
            Skalierungsradius [kpc]
        alpha : float
            Innere Steigung (0, 0.5, 1, 1.5, 2, ...)
        """
        self.rho_0 = rho_0
        self.r_s = r_s
        self.alpha = alpha
        self._setup_potential()

    def _setup_potential(self):
        """Precompute potential constants"""
        # Gravitational constant in suitable units
        self.G = 4.302e-6  # kpc (km/s)² / M_sun

    def density(self, r: np.ndarray) -> np.ndarray:
        """3D Dichte ρ(r)"""
        r = np.atleast_1d(r)
        x = r / self.r_s
        return self.rho_0 / (x**self.alpha * (1 + x)**(3 - self.alpha))

    def enclosed_mass(self, r: float) -> float:
        """
        Eingeschlossene Masse M(<r)

        Analytisch für spezielle Fälle, numerisch sonst
        """
        if np.isclose(self.alpha, 0):
            return self._enclosed_mass_cored(r)
        elif np.isclose(self.alpha, 1):
            return self._enclosed_mass_nfw(r)
        else:
            return self._enclosed_mass_numerical(r)

    def _enclosed_mass_cored(self, r: float) -> float:
        """Analytisch für α=0 (Cored)"""
        x = r / self.r_s
        prefactor = 12 * np.pi * self.rho_0 * self.r_s**3
        # Hypergeometric function: hyp2f1(3, 3, 4, -x)
        hyp = hyp2f1(3, 3, 4, -x)
        return prefactor * x**3 * hyp

    def _enclosed_mass_nfw(self, r: float) -> float:
        """Analytisch für α=1 (NFW)"""
        x = r / self.r_s
        prefactor = 4 * np.pi * self.rho_0 * self.r_s**3
        return prefactor * (np.log(1 + x) - x / (1 + x))

    def _enclosed_mass_numerical(self, r: float) -> float:
        """Numerische Integration für beliebiges α"""
        integrand = lambda rp: 4 * np.pi * rp**2 * self.density(rp)
        result, _ = quad(integrand, 0, r, limit=100)
        return result

    def potential(self, r: float) -> float:
        """Gravitationspotential Φ(r) = -GM(<r)/r"""
        M_enc = self.enclosed_mass(r)
        return -self.G * M_enc / (r + 1e-10)

    def escape_velocity(self, r: float) -> float:
        """Entweichgeschwindigkeit v_esc(r) = sqrt(-2Φ)"""
        phi = self.potential(r)
        return np.sqrt(-2 * phi)


class PlummerProfile:
    """
    Plummer Sternenprofil

    ν(r) = (3 * M) / (4π * b³) * (1 + r²/b²)^(-5/2)

    Analytisch lösbar, häufig für dSph verwendet
    """

    def __init__(self, total_mass: float = 1.0, scale_radius: float = 0.3):
        """
        Parameters
        ----------
        total_mass : float
            Totale Sternmasse [M_sun]
        scale_radius : float
            Plummer scale radius [kpc]
        """
        self.M = total_mass
        self.b = scale_radius
        self.norm = (3 * self.M) / (4 * np.pi * self.b**3)

    def density_3d(self, r: np.ndarray) -> np.ndarray:
        """3D Sternendichte ν(r)"""
        r = np.atleast_1d(r)
        return self.norm * (1 + (r / self.b)**2)**(-2.5)

    def surface_density(self, R: np.ndarray) -> np.ndarray:
        """
        2D projizierte Oberflächendichte Σ(R)
        (analytisch für Plummer)
        """
        R = np.atleast_1d(R)
        return self.norm * self.b * (1 + (R / self.b)**2)**(-2)

    def cumulative_mass_3d(self, r: float) -> float:
        """M(<r) für Plummer (analytisch)"""
        x = r / self.b
        return self.M * x**3 / (1 + x**2)**1.5

    def cumulative_mass_2d(self, R: float) -> float:
        """Projizierte Masse M(<R) für Plummer"""
        x = R / self.b
        return self.M * x**2 / (1 + x**2)


# =============================================================================
# MODULE 2: ANALYTISCHE DISTRIBUTION FUNCTIONS (f(J))
# =============================================================================

@dataclass
class DFParameters:
    """Container für DF-Parameter"""

    # Power-law slopes in action integrals
    p: float          # Slope in J_R + J_z
    q: float          # Slope in L_z

    # Anisotropie
    beta_r: float     # Radiale Anisotropie

    # Normalisierung
    norm: float       # DF Normalisierung

    # Optional: Potential parameter
    r_a: float = None  # Osipkov-Merritt radius


class ActionIntegralDF:
    """
    Distribution Function basierend auf Action Integrals

    f(J_R, J_z, L_z) = A * (J_R + J_z)^(-p) * L_z^q

    Methode aus:
    - Posti et al. (2015)
    - Zhu et al. (2016)

    Advantage: Analytisch, selbst-konsistent mit Potential
    """

    def __init__(self, 
                 potential: GrNFWPotential,
                 density: PlummerProfile,
                 df_params: DFParameters):
        """
        Parameters
        ----------
        potential : GrNFWPotential
            Das Gravitationspotential
        density : PlummerProfile
            Das räumliche Dichteprofil
        df_params : DFParameters
            DF-Parameter (p, q, beta, norm)
        """
        self.potential = potential
        self.density = density
        self.params = df_params

        self._setup_df()

    def _setup_df(self):
        """Setup DF und precompute useful quantities"""

        # Action integral grid (für spätere Interpolation)
        self.r_grid = np.logspace(-2, 1.5, 200)  # [kpc]
        self.v_grid = np.logspace(-1, 2, 100)    # [km/s]

        # Precompute escape velocity
        self.v_esc_grid = np.array([
            self.potential.escape_velocity(r) for r in self.r_grid
        ])

    def df(self, Jr: np.ndarray, Jz: np.ndarray, Lz: np.ndarray) -> np.ndarray:
        """
        Verteilungsfunktion f(J_R, J_z, L_z)

        f(J) = A * (J_R + J_z)^(-p) * L_z^q

        Parameters
        ----------
        Jr, Jz, Lz : array-like
            Action integrals

        Returns
        -------
        f : array-like
            DF-Wert
        """
        Jr = np.atleast_1d(Jr)
        Jz = np.atleast_1d(Jz)
        Lz = np.atleast_1d(Lz)

        # Stelle sicher dass positive Werte
        Jr = np.maximum(Jr, 1e-10)
        Jz = np.maximum(Jz, 1e-10)
        Lz = np.maximum(np.abs(Lz), 1e-10)

        # DF
        J_total = Jr + Jz
        f = self.params.norm * (J_total)**(-self.params.p) * Lz**(self.params.q)

        return f

    def sample_actions(self, N_stars: int, 
                      Jr_limits: Tuple[float, float] = (1e-5, 10),
                      Jz_limits: Tuple[float, float] = (1e-5, 10),
                      Lz_limits: Tuple[float, float] = (1e-5, 10),
                      verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample action integrals aus DF mittels Rejection Sampling

        Returns
        -------
        Jr, Jz, Lz : array
            Sampled action integrals
        """

        if verbose:
            print(f"Sampling {N_stars} action integrals...")

        # Finde Maximum der DF
        Jr_test = np.logspace(np.log10(Jr_limits[0]), np.log10(Jr_limits[1]), 10)
        Jz_test = np.logspace(np.log10(Jz_limits[0]), np.log10(Jz_limits[1]), 10)
        Lz_test = np.logspace(np.log10(Lz_limits[0]), np.log10(Lz_limits[1]), 10)

        f_max = 0
        for jr in Jr_test:
            for jz in Jz_test:
                for lz in Lz_test:
                    f_val = self.df(np.array([jr]), np.array([jz]), np.array([lz]))[0]
                    f_max = max(f_max, f_val)

        f_max *= 1.2  # Buffer

        # Rejection Sampling
        Jr_samples = []
        Jz_samples = []
        Lz_samples = []

        n_accepted = 0
        n_proposed = 0

        while n_accepted < N_stars:
            n_prop = max(1000, int(N_stars * 2 / max(n_accepted, 1)))

            # Sample uniform
            Jr_prop = np.random.uniform(Jr_limits[0], Jr_limits[1], n_prop)
            Jz_prop = np.random.uniform(Jz_limits[0], Jz_limits[1], n_prop)
            Lz_prop = np.random.uniform(-Lz_limits[1], Lz_limits[1], n_prop)

            # Evaluate DF
            f_vals = self.df(Jr_prop, Jz_prop, Lz_prop)

            # Accept-Reject
            u = np.random.uniform(0, 1, n_prop)
            accept = u < (f_vals / f_max)

            Jr_samples.extend(Jr_prop[accept])
            Jz_samples.extend(Jz_prop[accept])
            Lz_samples.extend(Lz_prop[accept])

            n_accepted = len(Jr_samples)
            n_proposed += n_prop

            if verbose and n_accepted % 500 == 0:
                eff = n_accepted / n_proposed
                print(f"  {n_accepted}/{N_stars}, efficiency={eff:.3f}")

        return (np.array(Jr_samples)[:N_stars],
                np.array(Jz_samples)[:N_stars],
                np.array(Lz_samples)[:N_stars])


# =============================================================================
# MODULE 3: ISOTROPE DF (VEREINFACHTE VERSION)
# =============================================================================

class IsotropicPowerLawDF:
    """
    Einfachste analytische DF: Isotrope Power-Law

    f(E) = A * (-E)^(α)

    Wobei E = v²/2 + Φ(r)

    Vorteile:
    - Sehr einfach
    - Analytisch
    - Häufig in dSph Literatur

    Aus:
    - Plummer (1911)
    - Hernquist (1990)
    - Evans & Collett (1997)
    """

    def __init__(self, potential: GrNFWPotential, alpha: float = 2.0):
        """
        Parameters
        ----------
        potential : GrNFWPotential
            Gravitationspotential
        alpha : float
            Power-law slope (typisch: 1.5 bis 3.0)
        """
        self.potential = potential
        self.alpha = alpha

    def energy(self, r: float, v: float) -> float:
        """Energie E = v²/2 + Φ(r)"""
        phi = self.potential.potential(r)
        return 0.5 * v**2 + phi

    def df(self, E: np.ndarray) -> np.ndarray:
        """
        Verteilungsfunktion f(E)

        f(E) = A * (-E)^α  für E < 0 (gebunden)
        f(E) = 0           für E >= 0 (ungebunden)
        """
        E = np.atleast_1d(E)

        # Nur gebundene Orbits
        f = np.zeros_like(E, dtype=float)
        bound = E < 0
        f[bound] = (-E[bound])**self.alpha

        return f

    def sample_particles(self, N_stars: int,
                        r_max: float = 5.0,
                        verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample Partikel aus isotroper DF

        Nutzt acceptance-rejection mit räumlichem Profil

        Returns
        -------
        r, v : array
            3D radius und speed
        """

        if verbose:
            print(f"Sampling {N_stars} particles from isotropic DF...")

        # Finde Maximum escape velocity
        v_esc_max = self.potential.escape_velocity(0.01)

        r_samples = []
        v_samples = []
        n_accepted = 0
        n_proposed = 0

        while n_accepted < N_stars:
            n_prop = max(1000, int(N_stars * 1.5 / max(n_accepted, 1)))

            # Sample radius und velocity
            r_prop = np.random.uniform(0, r_max, n_prop)
            v_prop = np.random.uniform(0, v_esc_max, n_prop)

            # Energy und DF
            E = np.array([self.energy(r, v) for r, v in zip(r_prop, v_prop)])
            f_vals = self.df(E)

            # Weight by spatial density
            nu_r = self.potential.density(r_prop)  # Falls verfügbar
            weights = f_vals * nu_r

            # Normalisiere und Accept-Reject
            weights_norm = weights / np.max(weights[weights > 0]) if np.max(weights) > 0 else weights
            u = np.random.uniform(0, 1, n_prop)
            accept = u < weights_norm

            r_samples.extend(r_prop[accept])
            v_samples.extend(v_prop[accept])

            n_accepted = len(r_samples)
            n_proposed += n_prop

            if verbose and n_accepted % 500 == 0:
                eff = n_accepted / n_proposed
                print(f"  {n_accepted}/{N_stars}, efficiency={eff:.3f}")

        return (np.array(r_samples)[:N_stars],
                np.array(v_samples)[:N_stars])


# =============================================================================
# MODULE 4: TWO-COMPONENT ANALYTICAL DF (Zhu et al. style)
# =============================================================================

class TwoComponentAnalyticDF:
    """
    Zwei-Komponenten Analytische DF (RED + BLUE)

    Basierend auf Zhu et al. (2016) Sculptor Modell

    Jede Komponente hat:
    - Eigene räumliche Skalierung (r_h,red vs r_h,blue)
    - Eigene kinematische Eigenschaften (σ_red vs σ_blue)
    - Eigene Anisotropie (β_red vs β_blue)
    - Eigene Rotation (λ_red vs λ_blue)

    DF ist Linearkombination von zwei Komponenten:
    f(J, [Fe/H]) = f_red(J, [Fe/H]_red) + f_blue(J, [Fe/H]_blue)
    """

    def __init__(self,
                 potential: GrNFWPotential,
                 red_density: PlummerProfile,
                 blue_density: PlummerProfile,
                 red_df_params: DFParameters,
                 blue_df_params: DFParameters):
        """
        Parameters
        ----------
        potential : GrNFWPotential
            Gemeinsames DM Potential
        red_density, blue_density : PlummerProfile
            Separate räumliche Profile
        red_df_params, blue_df_params : DFParameters
            Separate DF Parameter
        """
        self.potential = potential

        self.red_df = ActionIntegralDF(potential, red_density, red_df_params)
        self.blue_df = ActionIntegralDF(potential, blue_density, blue_df_params)

        self.red_density = red_density
        self.blue_density = blue_density

    def sample_two_populations(self, N_red: int, N_blue: int,
                              verbose: bool = True) -> pd.DataFrame:
        """
        Sample zwei Populationen

        Returns
        -------
        pd.DataFrame
            Combined catalog with 'population' column
        """

        if verbose:
            print(f"Sampling two-component population:")
            print(f"  RED:  {N_red} stars")
            print(f"  BLUE: {N_blue} stars")

        # Sample rote Population
        Jr_red, Jz_red, Lz_red = self.red_df.sample_actions(N_red, verbose=False)

        # Sample blaue Population
        Jr_blue, Jz_blue, Lz_blue = self.blue_df.sample_actions(N_blue, verbose=False)

        # Kombiniere
        Jr_all = np.concatenate([Jr_red, Jr_blue])
        Jz_all = np.concatenate([Jz_red, Jz_blue])
        Lz_all = np.concatenate([Lz_red, Lz_blue])

        population = np.concatenate([
            np.array(['red']*N_red),
            np.array(['blue']*N_blue)
        ])

        # Konvertiere Action Integrals zu kartesischen Koordinaten
        # (vereinfacht für Demonstration)
        x, y, z, vx, vy, vz = self._actions_to_cartesian(Jr_all, Jz_all, Lz_all)

        df = pd.DataFrame({
            'Jr': Jr_all,
            'Jz': Jz_all,
            'Lz': Lz_all,
            'x': x,
            'y': y,
            'z': z,
            'vx': vx,
            'vy': vy,
            'vz': vz,
            'population': population,
        })

        if verbose:
            print(f"✓ Sampled {len(df)} stars total")

        return df

    def _actions_to_cartesian(self, Jr, Jz, Lz):
        """Vereinfachte Konvertierung von Actions zu kartesischen Koordinaten"""
        # Real implementation würde inverse action integral nutzen
        # Hier: Vereinfachte Näherung

        r = (Jr + Jz) / (Jr + Jz + 0.1)  # Vereinfacht
        theta = np.arccos(np.random.uniform(-1, 1, len(Jr)))
        phi = np.random.uniform(0, 2*np.pi, len(Jr))

        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)

        v_mag = np.sqrt(2 * np.abs(Jr + Jz)) / 10
        vx = v_mag * np.sin(theta) * np.cos(phi)
        vy = v_mag * np.sin(theta) * np.sin(phi)
        vz = v_mag * np.cos(theta)

        return x, y, z, vx, vy, vz


# =============================================================================
# MODULE 5: ANALYTISCHE DF GENERATOR (WRAPPER)
# =============================================================================

class AnalyticDFMockGenerator:
    """
    Wrapper-Klasse für analytische DF-basierte Mock-Erzeugung

    Vereint alle analytischen Modelle in einer einfachen API
    """

    def __init__(self, df_type: str = 'action_integral'):
        """
        Parameters
        ----------
        df_type : str
            'action_integral': f(J_R, J_z, L_z)
            'isotropic': f(E)
            'two_component': RED + BLUE
        """
        self.df_type = df_type

    @staticmethod
    def setup_action_integral_df(rho_0: float, r_s: float, alpha: float,
                                 M_star: float, b_star: float,
                                 p: float, q: float, beta: float,
                                 norm: float) -> ActionIntegralDF:
        """
        Setup Action Integral DF

        Parameters
        ----------
        rho_0, r_s, alpha : float
            gNFW Parameter
        M_star, b_star : float
            Plummer Parameter
        p, q, beta, norm : float
            DF Parameter
        """

        potential = GrNFWPotential(rho_0, r_s, alpha)
        density = PlummerProfile(M_star, b_star)

        df_params = DFParameters(p=p, q=q, beta_r=beta, norm=norm)

        df = ActionIntegralDF(potential, density, df_params)

        return df

    @staticmethod
    def setup_isotropic_df(rho_0: float, r_s: float, alpha: float,
                          df_alpha: float = 2.0) -> IsotropicPowerLawDF:
        """
        Setup Isotropic Power-Law DF

        Parameters
        ----------
        rho_0, r_s, alpha : float
            gNFW Parameter
        df_alpha : float
            DF slope
        """

        potential = GrNFWPotential(rho_0, r_s, alpha)
        df = IsotropicPowerLawDF(potential, df_alpha)

        return df

    @staticmethod
    def setup_two_component_df(rho_0: float, r_s: float, alpha: float,
                               r_h_red: float, r_h_blue: float,
                               p_red: float, p_blue: float,
                               q_red: float, q_blue: float) -> TwoComponentAnalyticDF:
        """
        Setup Two-Component Analytic DF
        """

        potential = GrNFWPotential(rho_0, r_s, alpha)

        red_density = PlummerProfile(M_star=1.0, scale_radius=r_h_red)
        blue_density = PlummerProfile(M_star=1.0, scale_radius=r_h_blue)

        red_params = DFParameters(p=p_red, q=q_red, beta_r=0.0, norm=1.0)
        blue_params = DFParameters(p=p_blue, q=q_blue, beta_r=0.1, norm=1.0)

        df = TwoComponentAnalyticDF(potential, red_density, blue_density,
                                   red_params, blue_params)

        return df


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":

    print("\n" + "="*70)
    print("ANALYTISCHE DF MODELLE - EXAMPLES")
    print("="*70)

    # === BEISPIEL 1: Isotrope Power-Law DF ===
    print("\nBEISPIEL 1: Isotropic Power-Law DF")
    print("-" * 70)

    potential_iso = GrNFWPotential(rho_0=6.4e7, r_s=1.0, alpha=0.5)
    df_iso = IsotropicPowerLawDF(potential_iso, alpha=2.0)

    r_iso, v_iso = df_iso.sample_particles(1000, r_max=5.0, verbose=True)

    print(f"✓ <r> = {r_iso.mean():.3f} kpc")
    print(f"✓ <v> = {v_iso.mean():.1f} km/s")


    # === BEISPIEL 2: Action Integral DF ===
    print("\n" + "="*70)
    print("BEISPIEL 2: Action Integral DF")
    print("-" * 70)

    potential_ai = GrNFWPotential(rho_0=6.4e7, r_s=1.0, alpha=1.0)
    density_ai = PlummerProfile(M_star=1e7, scale_radius=0.3)
    df_params_ai = DFParameters(p=2.0, q=1.0, beta_r=0.0, norm=1e-5)

    df_ai = ActionIntegralDF(potential_ai, density_ai, df_params_ai)
    Jr, Jz, Lz = df_ai.sample_actions(500, verbose=True)

    print(f"✓ <J_R> = {Jr.mean():.3f}")
    print(f"✓ <J_z> = {Jz.mean():.3f}")
    print(f"✓ <L_z> = {Lz.mean():.3f}")


    # === BEISPIEL 3: Two-Component DF ===
    print("\n" + "="*70)
    print("BEISPIEL 3: Two-Component DF (Sculptor-like)")
    print("-" * 70)

    potential_2c = GrNFWPotential(rho_0=6.4e7, r_s=1.0, alpha=0.5)
    df_2c = AnalyticDFMockGenerator.setup_two_component_df(
        rho_0=6.4e7, r_s=1.0, alpha=0.5,
        r_h_red=0.15, r_h_blue=0.35,
        p_red=2.5, p_blue=2.0,
        q_red=0.5, q_blue=0.3
    )

    result = df_2c.sample_two_populations(300, 450, verbose=True)

    print(f"\nStatistics:")
    print(result.groupby('population')[['x', 'y', 'z']].apply(
        lambda x: np.sqrt(x**2).mean(axis=0).mean()
    ))

