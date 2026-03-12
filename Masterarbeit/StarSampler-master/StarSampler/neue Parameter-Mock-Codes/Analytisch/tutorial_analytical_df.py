
# -*- coding: utf-8 -*-
"""
TUTORIAL: Analytische DF-basierte Mock-Erzeugung

Vergleich der Ansätze:
1. Empirische DF (aus echten Daten)
2. Analytische DF (theoretisch basiert)

Diese Variante nutzt bekannte analytische Modelle aus der Literatur
für mehr theoretische Kontrolle.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analytical_df_models import (
    GrNFWPotential,
    PlummerProfile,
    ActionIntegralDF,
    IsotropicPowerLawDF,
    TwoComponentAnalyticDF,
    DFParameters,
    AnalyticDFMockGenerator
)


def example_1_simple_isotropic():
    """
    BEISPIEL 1: Einfachste DF - Isotrope Power-Law

    Verwendet: f(E) = A * (-E)^α

    Vorteil: Sehr schnell, analytisch
    Nachteil: Keine Anisotropie, keine Rotation
    """
    print("\n" + "="*70)
    print("BEISPIEL 1: ISOTROPE POWER-LAW DF")
    print("="*70)

    # Setup Potential (gNFW mit α=0.5)
    potential = GrNFWPotential(
        rho_0=6.4e7,   # M_sun/pc³
        r_s=1.0,       # kpc (DM scale)
        alpha=0.5      # gNFW Steigung (0=Core, 1=NFW)
    )

    # Erstelle isotrope DF
    df = IsotropicPowerLawDF(
        potential,
        alpha=2.5  # DF slope (typisch 1.5-3.0)
    )

    # Sample Partikel
    r_samples, v_samples = df.sample_particles(
        N_stars=1000,
        r_max=5.0,
        verbose=True
    )

    # Statistiken
    print(f"\nStatistiken:")
    print(f"  <r> = {r_samples.mean():.3f} kpc, σ_r = {r_samples.std():.3f} kpc")
    print(f"  <v> = {v_samples.mean():.1f} km/s, σ_v = {v_samples.std():.1f} km/s")

    # Speichere
    df_data = pd.DataFrame({
        'r': r_samples,
        'v': v_samples,
    })
    df_data.to_csv('mock_isotropic_df.csv', index=False)
    print(f"✓ Gespeichert zu 'mock_isotropic_df.csv'")

    return df_data


def example_2_action_integral():
    """
    BEISPIEL 2: Action Integral DF

    Verwendet: f(J_R, J_z, L_z) = A * (J_R+J_z)^(-p) * L_z^q

    Vorteil: Analytisch, beliebige Anisotropie möglich
    Referenz: Zhu et al. (2016), Posti et al. (2015)
    """
    print("\n" + "="*70)
    print("BEISPIEL 2: ACTION INTEGRAL DF")
    print("="*70)

    # Potential
    potential = GrNFWPotential(
        rho_0=6.4e7,
        r_s=1.0,
        alpha=1.0  # NFW
    )

    # Sternenprofil
    density = PlummerProfile(
        total_mass=1e7,    # M_sun
        scale_radius=0.3   # kpc
    )

    # DF Parameter (nach Zhu et al. 2016 style)
    df_params = DFParameters(
        p=2.0,        # Slope in (J_R + J_z)
        q=0.5,        # Slope in L_z
        beta_r=0.0,   # Anisotropie
        norm=1e-6     # Normalisierung
    )

    # Erstelle DF
    df = ActionIntegralDF(potential, density, df_params)

    # Sample action integrals
    Jr, Jz, Lz = df.sample_actions(
        N_stars=800,
        Jr_limits=(1e-4, 10),
        Jz_limits=(1e-4, 10),
        Lz_limits=(1e-4, 10),
        verbose=True
    )

    print(f"\nAction Integral Statistiken:")
    print(f"  <J_R> = {Jr.mean():.4f}, σ = {Jr.std():.4f}")
    print(f"  <J_z> = {Jz.mean():.4f}, σ = {Jz.std():.4f}")
    print(f"  <L_z> = {Lz.mean():.4f}, σ = {Lz.std():.4f}")

    df_data = pd.DataFrame({
        'Jr': Jr,
        'Jz': Jz,
        'Lz': Lz,
    })
    df_data.to_csv('mock_action_integral_df.csv', index=False)
    print(f"✓ Gespeichert zu 'mock_action_integral_df.csv'")

    return df_data


def example_3_two_component_sculpture():
    """
    BEISPIEL 3: Two-Component DF (wie Sculptor Zhu et al. 2016)

    RED Population:
    - Zentraler konzentriert (r_h ~ 0.15 kpc)
    - Kleinere Geschwindigkeitsdispersion
    - Stärkere Rotation
    - Metallreicher

    BLUE Population:
    - Ausgedehnter (r_h ~ 0.35 kpc)
    - Größere Geschwindigkeitsdispersion
    - Keine/schwache Rotation
    - Metallärmer
    """
    print("\n" + "="*70)
    print("BEISPIEL 3: TWO-COMPONENT DF (SCULPTOR-LIKE)")
    print("="*70)

    # Gemeinsames Potential
    potential = GrNFWPotential(
        rho_0=6.4e7,
        r_s=1.0,
        alpha=0.5  # Sculptor: cored DM
    )

    # RED (Metal-Rich) Population
    red_density = PlummerProfile(
        total_mass=3e6,    # Kleinere Sternmasse
        scale_radius=0.15  # Zentraler
    )

    # BLUE (Metal-Poor) Population
    blue_density = PlummerProfile(
        total_mass=7e6,    # Größere Sternmasse
        scale_radius=0.35  # Ausgedehnter
    )

    # RED DF Parameter
    red_params = DFParameters(
        p=2.5,       # Steilerer Profil
        q=1.0,       # Mehr Rotation
        beta_r=0.0,  # Isotrop
        norm=1e-5
    )

    # BLUE DF Parameter
    blue_params = DFParameters(
        p=2.0,       # Flacherer Profil
        q=-0.5,      # Weniger/keine Rotation
        beta_r=0.2,  # Schwache Anisotropie
        norm=1e-5
    )

    # Erstelle Two-Component DF
    df_2c = TwoComponentAnalyticDF(
        potential,
        red_density, blue_density,
        red_params, blue_params
    )

    # Sample beide Populationen
    mock_data = df_2c.sample_two_populations(
        N_red=300,
        N_blue=450,
        verbose=True
    )

    # Statistiken pro Population
    print(f"\n{'Population':<12} {'N':<6} {'<r>':<10} {'<v>':<10}")
    print("-" * 45)
    for pop in ['red', 'blue']:
        subset = mock_data[mock_data['population'] == pop]
        r_mean = np.sqrt(subset['x']**2 + subset['y']**2 + subset['z']**2).mean()
        v_mean = np.sqrt(subset['vx']**2 + subset['vy']**2 + subset['vz']**2).mean()
        print(f"{pop.upper():<12} {len(subset):<6} {r_mean:<10.3f} {v_mean:<10.1f}")

    mock_data.to_csv('mock_two_component_sculpture.csv', index=False)
    print(f"\n✓ Gespeichert zu 'mock_two_component_sculpture.csv'")

    return mock_data


def example_4_test_different_slopes():
    """
    BEISPIEL 4: Test verschiedener gNFW Steigungen

    Vergleiche:
    - α = 0: Cored (flacher Kern)
    - α = 0.5: Intermediate
    - α = 1: NFW (Navarro-Frenk-White)

    Nutzt für jeden: Isotrope DF
    """
    print("\n" + "="*70)
    print("BEISPIEL 4: COMPARE gNFW SLOPES (α = 0, 0.5, 1.0)")
    print("="*70)

    slopes = [0.0, 0.5, 1.0]
    results = {}

    for alpha in slopes:
        print(f"\nTesting α = {alpha}...")

        # Potential
        potential = GrNFWPotential(
            rho_0=6.4e7,
            r_s=1.0,
            alpha=alpha
        )

        # DF
        df = IsotropicPowerLawDF(potential, alpha=2.5)

        # Sample
        r, v = df.sample_particles(500, r_max=5.0, verbose=False)

        results[f'α={alpha}'] = {
            'r_mean': r.mean(),
            'r_std': r.std(),
            'v_mean': v.mean(),
            'v_std': v.std(),
            'M_enclosed_1kpc': potential.enclosed_mass(1.0),
        }

        print(f"  <r> = {r.mean():.3f} ± {r.std():.3f} kpc")
        print(f"  <v> = {v.mean():.1f} ± {v.std():.1f} km/s")
        print(f"  M(<1 kpc) = {potential.enclosed_mass(1.0):.2e} M_sun")

    # Erstelle Vergleichstabelle
    df_compare = pd.DataFrame(results).T
    print(f"\nVergleichstabelle:")
    print(df_compare)

    df_compare.to_csv('comparison_gnfw_slopes.csv')
    print(f"✓ Gespeichert zu 'comparison_gnfw_slopes.csv'")

    return results


def example_5_parameter_variation():
    """
    BEISPIEL 5: DF Parameter Variation

    Teste verschiedene DF slopes (p) und Normalisierung
    um Effekt auf Mock-Katalog zu sehen
    """
    print("\n" + "="*70)
    print("BEISPIEL 5: DF PARAMETER VARIATION")
    print("="*70)

    potential = GrNFWPotential(6.4e7, 1.0, 0.5)
    density = PlummerProfile(1e7, 0.3)

    # Verschiedene p slopes
    p_values = [1.5, 2.0, 2.5, 3.0]

    results = {}
    for p in p_values:
        print(f"\nTesting p = {p}...")

        df_params = DFParameters(
            p=p,
            q=0.5,
            beta_r=0.0,
            norm=1e-6
        )

        df = ActionIntegralDF(potential, density, df_params)
        Jr, Jz, Lz = df.sample_actions(400, verbose=False)

        results[f'p={p}'] = {
            '<Jr>': Jr.mean(),
            '<Jz>': Jz.mean(),
            '<Lz>': Lz.mean(),
            'Jr_std': Jr.std(),
        }

        print(f"  <J_R> = {Jr.mean():.4f}, std = {Jr.std():.4f}")

    df_params = pd.DataFrame(results).T
    print(f"\nParameter Variation Summary:")
    print(df_params)

    df_params.to_csv('df_parameter_variation.csv')
    print(f"✓ Gespeichert zu 'df_parameter_variation.csv'")

    return results


# =============================================================================
# COMPARISON: EMPIRICAL vs ANALYTICAL
# =============================================================================

def compare_empirical_vs_analytical():
    """
    VERGLEICH: Empirische vs Analytische DF

    Pros/Cons der beiden Ansätze
    """

    comparison = """

╔═══════════════════════════════════════════════════════════════════╗
║   VERGLEICH: EMPIRISCHE vs ANALYTISCHE DF                        ║
╚═══════════════════════════════════════════════════════════════════╝

EMPIRISCHE DF:
──────────────
  ✅ Basiert direkt auf echten Daten
  ✅ Garantiert reproduzierbare Eigenschaften
  ✅ Flexible Parameter-Toggles
  ✅ Kann reale Biases implementieren
  ✅ Gut für Bootstrap/Error-Analyse

  ❌ Keine echte theoretische Begründung
  ❌ Kann künstliche Korrelationen einführen
  ❌ Schwerer zu vergleichen mit N-Body Sims
  ❌ Parameter nicht immer physikalisch sinnvoll

ANALYTISCHE DF:
───────────────
  ✅ Theoretisch fundiert (aus Literatur)
  ✅ Analytische Lösungen für viele Fälle
  ✅ Leicht zu interpretieren
  ✅ Kompatibel mit Standardmodellen
  ✅ Gut für Theorienvergleiche
  ✅ Konsistent mit N-Body Simulationen

  ❌ Vereinfachende Annahmen
  ❌ Können echte Daten-Komplexität nicht reproduzieren
  ❌ Brauchen mehr theoretische Inputs
  ❌ Weniger flexibel bei exotischen Systemen

═════════════════════════════════════════════════════════════════════

WANN WELCHE?
────────────

EMPIRISCHE DF:
  • Wenn echte Daten sehr vollständig sind
  • Für Bootstrap/Fehlerquantifizierung
  • Wenn Reproduktion echte Eigenschaften kritisch
  • Für schnelle Tests mit realistischen Daten

ANALYTISCHE DF:
  • Wenn theoretisches Verständnis wichtig ist
  • Für Vergleiche mit anderen Modellen
  • Bei unvollständigen echten Daten
  • Für Publikationen mit theoretischem Fokus

HYBRID:
  • Nutze beide! (best of both worlds)
  • Empirisch für räumliche Struktur
  • Analytisch für Kinetik
  • Oder umgekehrt...

═════════════════════════════════════════════════════════════════════
    """

    print(comparison)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + "  ANALYTISCHE DF MOCK-DATA GENERATION TUTORIAL".center(68) + "║")
    print("║" + "  Theoretisch basierte Modelle aus der Literatur".center(68) + "║")
    print("╚" + "="*68 + "╝")

    # Beispiele
    data_1 = example_1_simple_isotropic()
    data_2 = example_2_action_integral()
    data_3 = example_3_two_component_sculpture()
    results_4 = example_4_test_different_slopes()
    results_5 = example_5_parameter_variation()

    # Vergleich
    compare_empirical_vs_analytical()

    print("\n" + "="*70)
    print("✓ TUTORIAL ABGESCHLOSSEN")
    print("="*70)

    print("""

Erzeugte Dateien:
  - mock_isotropic_df.csv
  - mock_action_integral_df.csv
  - mock_two_component_sculpture.csv
  - comparison_gnfw_slopes.csv
  - df_parameter_variation.csv

Nächste Schritte:
  1. Vergleiche empirisch vs analytisch
  2. Wähle beste Methode für deine Daten
  3. Nutze für Jeans-Analyse
  4. Evaluiere Ergebnisse

    """)

