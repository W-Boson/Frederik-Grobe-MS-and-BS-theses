
# -*- coding: utf-8 -*-
"""
TUTORIAL: Empirical Mock-Data Generation für Jeans-Analyse

Dieses Skript zeigt die komplette Workflow:
1. Lade echte Galaxie-Daten
2. Extrahiere Parameter für GalaxyProperties
3. Erzeuge Mock-Daten mit verschiedenen Optionen
4. Validiere Mock-Daten
5. Nutze für verbesserte Jeans-Analyse
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from empirical_mock_generator import (
    EmpiricalDFMockGenerator, GalaxyProperties
)
from empirical_mock_extensions import (
    StarSamplerIntegration,
    JeansAnalysisExtractor,
    MultiPopulationMockGenerator
)


def example_1_basic_mock_generation():
    """
    BEISPIEL 1: Basis-Mock-Erzeugung mit manuell eingegebenen Parametern
    """
    print("\n" + "="*70)
    print("BEISPIEL 1: BASIS MOCK-GENERATION")
    print("="*70)

    # Definiere Parameter (z.B. für Ultra-Faint Dwarf UMi)
    umi_props = GalaxyProperties(
        # Kinetische Parameter (gemessen)
        sigma_v=8.7,        # km/s
        beta_z=0.0,         # Isotrop
        v_rot=0.2,          # km/s (schwache Rotation)

        # Räumliche Struktur (aus Photometrie)
        r_h=0.287,          # kpc (Halbmassenhalbradius)
        r_s=0.214,          # kpc (Plummer scale radius)
        q=0.55,             # Achsenverhältnis
        epsilon=0.45,       # Elliptizität

        # DM Halo (aus Jeans-Analyse)
        distance=76.0,      # kpc
        alpha_dm=0.5,       # gNFW Steigung
        rho_0=6.4e7,        # M_sun/pc^3
        r_s_dm=1.0,         # kpc

        # Chemie (aus Spektroskopie)
        metallicity_mean=-2.17,  # [Fe/H]
        metallicity_sigma=0.15,   # dex

        # Aktiviere alle Features
        include_rotation=True,
        include_anisotropy=True,
        include_metallicity=True,
        include_selection_bias=False,
    )

    # Erstelle Generator
    generator = EmpiricalDFMockGenerator(umi_props, random_seed=42)

    # Erzeuge Mock-Daten (verdopple echte sample-größe)
    mock_data = generator.generate_mock_population(
        N_stars=2000,
        verbose=True
    )

    # Validiere
    generator.validate_mock_data(mock_data)

    # Speichere
    mock_data.to_csv('mock_umi_basic.csv', index=False)
    print(f"✓ Gespeichert zu 'mock_umi_basic.csv'\n")

    return mock_data, generator


def example_2_load_from_jeans_analysis():
    """
    BEISPIEL 2: Lade Parameter direkt aus Jeans-Analyse Resultat
    """
    print("\n" + "="*70)
    print("BEISPIEL 2: PARAMETER AUS JEANS-ANALYSE LADEN")
    print("="*70)

    # Simuliere einen Jeans-Fit
    jeans_fit_results = {
        'rho_0': 6.4e7,      # M_sun/pc^3
        'r_s': 1.0,          # kpc
        'gamma': 0.5,        # gNFW Steigung
        'beta': 0.1,         # Anisotropie
        'sigma_v': 9.2,      # km/s (gemessen)
        'v_rot': 0.15,       # km/s
        'q': 0.55,
        'distance': 76.0,
    }

    # Lade aus Jeans-Ergebnissen
    extractor = JeansAnalysisExtractor()
    props = extractor.load_from_jeans_fit(jeans_fit_results)

    print(f"Geladen Parameter:")
    print(f"  σ_v = {props.sigma_v:.1f} km/s")
    print(f"  β_z = {props.beta_z:.2f}")
    print(f"  α_DM = {props.alpha_dm:.1f}")

    # Erzeuge Mock-Daten
    generator = EmpiricalDFMockGenerator(props)
    mock_data = generator.generate_mock_population(1500, verbose=True)

    mock_data.to_csv('mock_umi_from_jeans.csv', index=False)
    print(f"✓ Gespeichert zu 'mock_umi_from_jeans.csv'\n")

    return mock_data


def example_3_toggle_features():
    """
    BEISPIEL 3: Toggles für verschiedene Features
    """
    print("\n" + "="*70)
    print("BEISPIEL 3: FEATURE TOGGLES")
    print("="*70)

    # Base properties
    props = GalaxyProperties(
        sigma_v=8.7, beta_z=0.0, v_rot=0.2,
        r_h=0.287, r_s=0.214, q=0.55, epsilon=0.45,
        distance=76.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
        metallicity_mean=-2.17, metallicity_sigma=0.15,
    )

    # Verschiedene Szenarien
    scenarios = [
        ("Nur Raumzeit", {"include_rotation": False, "include_anisotropy": False,
                         "include_metallicity": False}),
        ("Mit Anisotropie", {"include_rotation": False, "include_anisotropy": True,
                           "include_metallicity": False}),
        ("Mit Rotation", {"include_rotation": True, "include_anisotropy": False,
                        "include_metallicity": False}),
        ("Alles inkl. Metallizität", {"include_rotation": True, "include_anisotropy": True,
                                     "include_metallicity": True}),
    ]

    results = {}
    for scenario_name, kwargs in scenarios:
        print(f"\n  Szenario: {scenario_name}")

        # Aktualisiere properties
        for key, val in kwargs.items():
            setattr(props, key, val)

        # Erzeuge
        generator = EmpiricalDFMockGenerator(props)
        mock = generator.generate_mock_population(500, verbose=False)

        results[scenario_name] = {
            'sigma_v': mock['v_los'].std(),
            'mean_Fe/H': mock['[Fe/H]'].mean() if props.include_metallicity else "N/A",
            'N_stars': len(mock),
        }

        print(f"    σ_v = {mock['v_los'].std():.2f} km/s")
        if props.include_metallicity:
            print(f"    [Fe/H] = {mock['[Fe/H]'].mean():.2f}")

    return results


def example_4_rejection_sampling():
    """
    BEISPIEL 4: Nutze Rejection Sampling (präzisere DF)
    """
    print("\n" + "="*70)
    print("BEISPIEL 4: REJECTION SAMPLING INTEGRATION")
    print("="*70)

    # Create properties
    props = GalaxyProperties(
        sigma_v=8.7, beta_z=0.0, v_rot=0.2,
        r_h=0.287, r_s=0.214, q=0.55, epsilon=0.45,
        distance=76.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
        metallicity_mean=-2.17, metallicity_sigma=0.15,
    )

    # Generator + Sampler
    generator = EmpiricalDFMockGenerator(props)
    sampler = StarSamplerIntegration(generator)

    # Sample mit Rejection
    mock_rej = sampler.sample_with_rejection(
        N_stars=1000,
        r_limits=(0.01, 5.0),
        v_limits=(0.1, 30.0),
        verbose=True
    )

    mock_rej.to_csv('mock_umi_rejection.csv', index=False)
    print(f"✓ Gespeichert zu 'mock_umi_rejection.csv'\n")

    return mock_rej


def example_5_two_populations():
    """
    BEISPIEL 5: Zwei Populationen (wie Sculptor)
    """
    print("\n" + "="*70)
    print("BEISPIEL 5: ZWEI-POPULATION MOCK (WIE SCULPTOR)")
    print("="*70)

    # Metal-rich Population (RED)
    red_props = GalaxyProperties(
        sigma_v=7.0, beta_z=0.0, v_rot=0.5,
        r_h=0.15, r_s=0.11, q=0.55, epsilon=0.45,
        distance=79.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
        metallicity_mean=-0.10, metallicity_sigma=0.12,
    )

    # Metal-poor Population (BLUE)
    blue_props = GalaxyProperties(
        sigma_v=9.5, beta_z=0.1, v_rot=0.0,
        r_h=0.35, r_s=0.26, q=0.88, epsilon=0.12,
        distance=79.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
        metallicity_mean=-0.45, metallicity_sigma=0.15,
    )

    # Generator
    multi_gen = MultiPopulationMockGenerator(red_props, blue_props)

    # Erzeuge (300 red, 450 blue = Sculptor-ähnlich)
    mock_two_pop = multi_gen.generate_two_population_mock(
        N_red=300,
        N_blue=450,
        verbose=True
    )

    # Analyse per Population
    print("\nStatistiken pro Population:")
    for pop in ['red', 'blue']:
        subset = mock_two_pop[mock_two_pop['population'] == pop]
        print(f"\n{pop.upper()}:")
        print(f"  N = {len(subset)}")
        print(f"  σ_v = {subset['v_los'].std():.1f} km/s")
        print(f"  <r> = {subset['r_3d'].mean():.2f} kpc")
        print(f"  [Fe/H] = {subset['[Fe/H]'].mean():.2f}")

    mock_two_pop.to_csv('mock_sculptor_like.csv', index=False)
    print(f"\n✓ Gespeichert zu 'mock_sculptor_like.csv'\n")

    return mock_two_pop


def visualize_results(mock_data, title="Mock Data"):
    """
    Visualisiere Mock-Daten
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Raumverteilung (x-y)
    axes[0, 0].scatter(mock_data['x'], mock_data['y'], alpha=0.5, s=10)
    axes[0, 0].set_xlabel('x [kpc]')
    axes[0, 0].set_ylabel('y [kpc]')
    axes[0, 0].set_title('Spatial Distribution')
    axes[0, 0].set_aspect('equal')

    # Radius-Profil
    axes[0, 1].hist(mock_data['r_3d'], bins=30, alpha=0.7, edgecolor='k')
    axes[0, 1].set_xlabel('r [kpc]')
    axes[0, 1].set_ylabel('N')
    axes[0, 1].set_title('3D Radius Distribution')

    # Geschwindigkeits-Histogram
    axes[0, 2].hist(mock_data['v_los'], bins=30, alpha=0.7, edgecolor='k')
    axes[0, 2].set_xlabel('v_los [km/s]')
    axes[0, 2].set_ylabel('N')
    axes[0, 2].set_title(f'Velocity Distribution (σ={mock_data["v_los"].std():.1f} km/s)')

    # Metallizität
    axes[1, 0].hist(mock_data['[Fe/H]'], bins=30, alpha=0.7, edgecolor='k')
    axes[1, 0].set_xlabel('[Fe/H]')
    axes[1, 0].set_ylabel('N')
    axes[1, 0].set_title(f'Metallicity Distribution')

    # r vs v_los
    axes[1, 1].scatter(mock_data['r_3d'], mock_data['v_los'], alpha=0.3, s=10)
    axes[1, 1].set_xlabel('r [kpc]')
    axes[1, 1].set_ylabel('v_los [km/s]')
    axes[1, 1].set_title('Phase Space')

    # r vs [Fe/H]
    axes[1, 2].scatter(mock_data['r_3d'], mock_data['[Fe/H]'], alpha=0.3, s=10)
    axes[1, 2].set_xlabel('r [kpc]')
    axes[1, 2].set_ylabel('[Fe/H]')
    axes[1, 2].set_title('Chemical vs Spatial')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN - RUN ALL EXAMPLES
# =============================================================================

if __name__ == "__main__":

    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*68 + "║")
    print("║" + "  EMPIRICAL DF MOCK-DATA GENERATION TUTORIAL".center(68) + "║")
    print("║" + "  Data-Driven Approach für verbesserte Jeans-Analyse".center(68) + "║")
    print("║" + " "*68 + "║")
    print("╚" + "="*68 + "╝")

    # Beispiel 1: Basic
    mock_1, gen_1 = example_1_basic_mock_generation()

    # Beispiel 2: Aus Jeans-Analyse
    #mock_2 = example_2_load_from_jeans_analysis()

    # Beispiel 3: Toggles
    #results_3 = example_3_toggle_features()

    # Beispiel 4: Rejection Sampling
    #mock_4 = example_4_rejection_sampling()

    # Beispiel 5: Zwei Populationen
    #mock_5 = example_5_two_populations()

    # Visualisiere
    print("\n" + "="*70)
    print("VISUALISIERUNG")
    print("="*70)

    fig1 = visualize_results(mock_1, "Basic Mock Generation")
    fig1.savefig('mock_basic_visualization.png', dpi=100, bbox_inches='tight')
    print("✓ Gespeichert zu 'mock_basic_visualization.png'")

    #fig5 = visualize_results(mock_5, "Two-Population Mock (Sculptor-like)")
    #fig5.savefig('mock_two_pop_visualization.png', dpi=100, bbox_inches='tight')
    #print("✓ Gespeichert zu 'mock_two_pop_visualization.png'")

    # Summary
    print("\n" + "="*70)
    print("ZUSAMMENFASSUNG")
    print("="*70)
    print(f"""
Erzeugte Mock-Kataloge:
  1. mock_umi_basic.csv              (2000 Sterne, Basic Parameter)
  2. mock_umi_from_jeans.csv         (1500 Sterne, aus Jeans-Fit)
  3. mock_umi_rejection.csv          (1000 Sterne, Rejection Sampling)
  4. mock_sculptor_like.csv          (750 Sterne, zwei Populationen)

Visualisierungen:
  - mock_basic_visualization.png
  - mock_two_pop_visualization.png

Nächste Schritte:
  1. Lade diese Mock-Kataloge in Jeans_Analyse_anisotrop.py
  2. Vergleiche Ergebnisse mit Original-Daten
  3. Validiere, dass die Mock-Daten bessere Constraints geben
  4. Nutze für Bootstrap/Error-Analyse
""")

    print("=" * 70)
    print("✓ TUTORIAL ABGESCHLOSSEN")
    print("=" * 70)
