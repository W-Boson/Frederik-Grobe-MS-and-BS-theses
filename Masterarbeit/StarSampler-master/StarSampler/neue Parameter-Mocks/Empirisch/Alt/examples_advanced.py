# -*- coding: utf-8 -*-
"""
PRAKTISCHE BEISPIELE - ADVANCED EMPIRICAL MOCK GENERATOR

Dieses Skript demonstriert alle neuen Features
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from empirical_mock_advanced import (
    GalaxyProperties,
    AdvancedEmpiricalDFMockGenerator,
    MultiPopulationMockGenerator
)


def example_1_single_population_with_powerlaw_sigma():
    """
    Beispiel 1: Einzelne Population mit Power-Law σ_los Profil
    
    Reproduziert UMi-ähnliche Struktur mit zentral höherer Dispersion
    """
    print("\n" + "="*70)
    print("BEISPIEL 1: Single Population with Power-Law σ_los")
    print("="*70)
    
    props = GalaxyProperties(
        # Kinetik
        sigma_v=8.7,
        beta_z=0.0,
        v_rot=0.2,
        
        # Struktur (UMi-ähnlich)
        r_h=0.287,
        r_s=0.214,
        q=0.55,
        epsilon=0.45,
        
        # Extern
        distance=76.0,
        alpha_dm=0.5,
        rho_0=6.4e7,
        r_s_dm=1.0,
        
        # Chemie
        metallicity_mean=-2.17,
        metallicity_sigma=0.15,
        
        # === NEUES FEATURE: Radial abhängiges σ_los ===
        sigma_los_type="power_law",
        sigma_los_exponent=-0.3,      # σ_los ~ r^(-0.3)
        use_radial_sigma_los=True,
        
        population_name="UMi_powerlaw",
    )
    
    # Erzeuge Generator
    gen = AdvancedEmpiricalDFMockGenerator(props, random_seed=42)
    
    # Erzeuge Mock
    mock = gen.generate_mock_population(N_stars=2000, verbose=True)
    
    # Umfassende Validierung
    gen.validate_mock_data(mock, make_plots=True, 
                          save_plots="example1_validation.png")
    
    # Phase Space Plot
    gen.plot_phasespace_log_radius(mock, save_path="example1_phasespace.png")
    
    # Stellar Positions
    gen.plot_stellar_positions(mock, use_simple_plot=True,
                              save_path="example1_positions.png")
    
    # Speichern
    mock.to_csv("example1_mock.csv", index=False)
    
    print("\n✓ Beispiel 1 abgeschlossen")
    print("  Outputs: example1_*.png, example1_mock.csv")
    
    return gen, mock


def example_2_exponential_sigma_profile():
    """
    Beispiel 2: Exponentiell zerfallendes σ_los Profil
    
    Für Systeme mit dichtem Zentrum und ausgedehntem Halo
    """
    print("\n" + "="*70)
    print("BEISPIEL 2: Exponential σ_los Profile")
    print("="*70)
    
    props = GalaxyProperties(
        sigma_v=10.0,
        beta_z=0.1,
        v_rot=0.3,
        
        r_h=0.4,
        r_s=0.3,
        q=0.7,
        epsilon=0.3,
        
        distance=80.0,
        alpha_dm=0.5,
        rho_0=5.0e7,
        r_s_dm=1.2,
        
        metallicity_mean=-1.8,
        metallicity_sigma=0.2,
        
        # === Exponential Profile ===
        sigma_los_type="exponential",
        sigma_los_scale=0.15,         # Skalierungsradius
        use_radial_sigma_los=True,
        
        population_name="exponential_profile",
    )
    
    gen = AdvancedEmpiricalDFMockGenerator(props, random_seed=123)
    mock = gen.generate_mock_population(N_stars=1500, verbose=True)
    
    # Validierung
    gen.validate_mock_data(mock, make_plots=True,
                          save_plots="example2_validation.png")
    
    # Speichern
    mock.to_csv("example2_mock.csv", index=False)
    
    print("\n✓ Beispiel 2 abgeschlossen")
    
    return gen, mock


def example_3_two_population_system():
    """
    Beispiel 3: Zwei-Populationen System (Sculptor-ähnlich)
    
    Metallreiche zentrale + Metallpobre halo Population
    """
    print("\n" + "="*70)
    print("BEISPIEL 3: Two-Population System")
    print("="*70)
    
    # === METALLREICHE POPULATION (rot) ===
    red_props = GalaxyProperties(
        # Kompakt, zentral
        sigma_v=6.0,
        beta_z=0.0,
        v_rot=0.6,
        
        r_h=0.12,
        r_s=0.09,
        q=0.55,
        epsilon=0.45,
        
        distance=79.0,
        alpha_dm=0.5,
        rho_0=6.4e7,
        r_s_dm=1.0,
        
        metallicity_mean=-0.05,
        metallicity_sigma=0.10,
        
        # Ausgedehntes σ_los Profil
        sigma_los_type="exponential",
        sigma_los_scale=0.08,
        use_radial_sigma_los=True,
        
        population_id=0,
        population_name="metal-rich",
    )
    
    # === METALLPOBRE POPULATION (blau) ===
    blue_props = GalaxyProperties(
        # Ausgedehnt, halo-artig
        sigma_v=9.5,
        beta_z=0.15,
        v_rot=0.0,
        
        r_h=0.35,
        r_s=0.26,
        q=0.85,
        epsilon=0.15,
        
        distance=79.0,
        alpha_dm=0.5,
        rho_0=6.4e7,
        r_s_dm=1.0,
        
        metallicity_mean=-0.45,
        metallicity_sigma=0.15,
        
        # Konstante Dispersion im Halo
        sigma_los_type="constant",
        use_radial_sigma_los=False,
        
        population_id=1,
        population_name="metal-poor",
    )
    
    # === MULTI-POP GENERATOR ===
    multi_gen = MultiPopulationMockGenerator([red_props, blue_props])
    
    # Erzeuge beide Populationen
    mock_combined = multi_gen.generate_combined_mock(
        {0: 350,    # 350 metallreiche Sterne
         1: 650},   # 650 metallpobre Sterne
        verbose=True
    )
    
    # Validiere getrennt
    for pop_id, props in enumerate([red_props, blue_props]):
        mask = mock_combined['population'] == pop_id
        mock_pop = mock_combined[mask]
        
        gen_pop = AdvancedEmpiricalDFMockGenerator(props)
        print(f"\nValidiere Population {pop_id} ({props.population_name})...")
        
        gen_pop.validate_mock_data(mock_pop, make_plots=True,
                                  save_plots=f"example3_validation_pop{pop_id}.png")
    
    # Speichern
    mock_combined.to_csv("example3_mock_combined.csv", index=False)
    
    print("\n✓ Beispiel 3 abgeschlossen")
    
    return multi_gen, mock_combined


def example_4_comparison_sigma_profiles():
    """
    Beispiel 4: Vergleich verschiedener σ_los Profile
    
    Generiert 4 Mocks mit unterschiedlichen Profilen
    und vergleicht die Ergebnisse
    """
    print("\n" + "="*70)
    print("BEISPIEL 4: Comparison of σ_los Profiles")
    print("="*70)
    
    # === DEFINIERE PROFILE ===
    profiles = {
        "constant": {
            "sigma_los_type": "constant",
            "use_radial_sigma_los": False,
        },
        "power_law_steep": {
            "sigma_los_type": "power_law",
            "sigma_los_exponent": -0.5,
            "use_radial_sigma_los": True,
        },
        "power_law_flat": {
            "sigma_los_type": "power_law",
            "sigma_los_exponent": -0.1,
            "use_radial_sigma_los": True,
        },
        "exponential": {
            "sigma_los_type": "exponential",
            "sigma_los_scale": 0.2,
            "use_radial_sigma_los": True,
        },
    }
    
    mocks = {}
    gens = {}
    
    # === ERZEUGE ALLE MOCKS ===
    for name, profile_params in profiles.items():
        print(f"\nGeneriere {name}...")
        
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
            
            population_name=name,
            **profile_params
        )
        
        gen = AdvancedEmpiricalDFMockGenerator(props, random_seed=42)
        mock = gen.generate_mock_population(N_stars=1000, verbose=False)
        
        mocks[name] = mock
        gens[name] = gen
    
    # === VERGLEICHE IN EINEM PLOT ===
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Comparison of σ_los Profiles", fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    
    for idx, (name, mock) in enumerate(mocks.items()):
        ax = axes[idx]
        
        R_proj = mock['R_proj'].values
        v_los = mock['v_los'].values
        
        # Scatter
        scatter = ax.scatter(R_proj, v_los, c=v_los, s=10, alpha=0.5,
                            cmap='RdYlBu_r', edgecolors='none')
        
        # Binned Profile
        r_bins = np.logspace(np.log10(R_proj.min()), np.log10(R_proj.max()), 6)
        sigma_bins = []
        r_bin_centers = []
        
        for i in range(len(r_bins)-1):
            mask = (R_proj >= r_bins[i]) & (R_proj < r_bins[i+1])
            if np.sum(mask) > 5:
                sigma_bins.append(v_los[mask].std())
                r_bin_centers.append(10**(np.log10(r_bins[i]) + 
                                         np.log10(r_bins[i+1])) / 2)
        
        ax.plot(r_bin_centers, sigma_bins, 'o-', linewidth=2.5, 
               markersize=8, color='darkviolet', markeredgecolor='black',
               markeredgewidth=1, label='Binned σ')
        
        ax.axhline(v_los.std(), color='red', linestyle='--', 
                  linewidth=2, alpha=0.7, label=f'Overall σ={v_los.std():.1f}')
        
        ax.set_xscale('log')
        ax.set_xlabel('$R_{proj}$ [kpc]')
        ax.set_ylabel('$v_{los}$ [km/s]')
        ax.set_title(name)
        ax.grid(alpha=0.3, which='both')
        ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig("example4_profile_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # === TABELLE MIT STATISTIKEN ===
    stats_table = []
    
    for name, mock in mocks.items():
        stats_table.append({
            'Profile': name,
            'Mean(v_los)': f"{mock['v_los'].mean():.2f}",
            'Sigma(v_los)': f"{mock['v_los'].std():.2f}",
            'Mean(r_3d)': f"{mock['r_3d'].mean():.3f}",
            'Mean(R_proj)': f"{mock['R_proj'].mean():.3f}",
        })
    
    stats_df = pd.DataFrame(stats_table)
    print("\n" + "="*70)
    print("STATISTICS COMPARISON")
    print("="*70)
    print(stats_df.to_string(index=False))
    
    # Speichern
    stats_df.to_csv("example4_comparison_stats.csv", index=False)
    
    print("\n✓ Beispiel 4 abgeschlossen")
    
    return mocks, gens


def example_5_mock_vs_real_comparison():
    """
    Beispiel 5: Mock vs. Echte Daten Vergleich
    
    Demonstriert Validierung durch Vergleich mit echten Daten
    """
    print("\n" + "="*70)
    print("BEISPIEL 5: Mock vs. Real Data Comparison")
    print("="*70)
    
    # === ERSTELLE KÜNSTLICHE "ECHTE DATEN" ===
    # (In Realität würde man echte Observationsdaten laden)
    
    print("\nErstelle künstliche echte Daten...")
    
    np.random.seed(99)
    n_real = 500
    
    # True Verteilungen
    r_real = np.random.exponential(0.3, n_real)
    r_real = r_real[r_real < 1.5]  # Truncate
    n_real = len(r_real)
    
    v_los_real = np.random.normal(0, 8.5, n_real)
    fe_h_real = np.random.normal(-2.15, 0.15, n_real)
    
    real_data = pd.DataFrame({
        'r_3d': r_real,
        'v_los': v_los_real,
        '[Fe/H]': fe_h_real,
    })
    
    print(f"  ✓ {len(real_data)} echte Sterne")
    print(f"    Mean(v_los) = {real_data['v_los'].mean():.2f} km/s")
    print(f"    Sigma(v_los) = {real_data['v_los'].std():.2f} km/s")
    
    # === ERZEUGE MOCK MIT ÄHNLICHEN PARAMETERN ===
    print("\nErzeuge Mock-Daten...")
    
    props = GalaxyProperties(
        sigma_v=real_data['v_los'].std(),
        beta_z=0.0,
        v_rot=0.2,
        
        r_h=np.median(real_data['r_3d']),
        r_s=np.median(real_data['r_3d']) * 0.7463,
        q=0.55,
        epsilon=0.45,
        
        distance=76.0,
        alpha_dm=0.5,
        rho_0=6.4e7,
        r_s_dm=1.0,
        
        metallicity_mean=real_data['[Fe/H]'].mean(),
        metallicity_sigma=real_data['[Fe/H]'].std(),
        
        sigma_los_type="power_law",
        sigma_los_exponent=-0.2,
        use_radial_sigma_los=True,
        
        population_name="mock_vs_real",
    )
    
    gen = AdvancedEmpiricalDFMockGenerator(props, random_seed=42)
    mock = gen.generate_mock_population(N_stars=len(real_data)*2, verbose=False)
    
    # === VALIDIERE MIT VERGLEICH ===
    print("\nValidiere Mock gegen echte Daten...")
    gen.validate_mock_data(mock, original_data=real_data, make_plots=True,
                          save_plots="example5_validation_comparison.png")
    
    # === ERSTELLE VERGLEICHSPLOT ===
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Mock vs. Real Data Comparison", fontsize=14, fontweight='bold')
    
    # r_3d
    axes[0, 0].hist(real_data['r_3d'], bins=15, alpha=0.5, label='Real', 
                   color='blue', density=True)
    axes[0, 0].hist(mock['r_3d'], bins=15, alpha=0.5, label='Mock',
                   color='orange', density=True)
    axes[0, 0].set_xlabel('$r_{3d}$ [kpc]')
    axes[0, 0].set_ylabel('PDF')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # v_los
    axes[0, 1].hist(real_data['v_los'], bins=20, alpha=0.5, label='Real',
                   color='blue', density=True)
    axes[0, 1].hist(mock['v_los'], bins=20, alpha=0.5, label='Mock',
                   color='orange', density=True)
    axes[0, 1].set_xlabel('$v_{los}$ [km/s]')
    axes[0, 1].set_ylabel('PDF')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # [Fe/H]
    axes[1, 0].hist(real_data['[Fe/H]'], bins=15, alpha=0.5, label='Real',
                   color='blue', density=True)
    axes[1, 0].hist(mock['[Fe/H]'], bins=15, alpha=0.5, label='Mock',
                   color='orange', density=True)
    axes[1, 0].set_xlabel('[Fe/H]')
    axes[1, 0].set_ylabel('PDF')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # r vs v_los Phase Space
    axes[1, 1].scatter(real_data['r_3d'], real_data['v_los'], alpha=0.5,
                      label='Real', s=20, color='blue')
    axes[1, 1].scatter(mock['r_3d'], mock['v_los'], alpha=0.3, label='Mock',
                      s=20, color='orange')
    axes[1, 1].set_xlabel('$r_{3d}$ [kpc]')
    axes[1, 1].set_ylabel('$v_{los}$ [km/s]')
    axes[1, 1].set_xscale('log')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("example5_comparison_plots.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Beispiel 5 abgeschlossen")
    
    return real_data, mock


def run_all_examples():
    """Führe alle Beispiele nacheinander aus"""
    
    print("\n" + "#"*70)
    print("# ADVANCED EMPIRICAL MOCK GENERATOR - ALLE BEISPIELE")
    print("#"*70)
    
    # Beispiel 1
    gen1, mock1 = example_1_single_population_with_powerlaw_sigma()
    
    # Beispiel 2
    gen2, mock2 = example_2_exponential_sigma_profile()
    
    # Beispiel 3
    multi_gen, mock_combined = example_3_two_population_system()
    
    # Beispiel 4
    mocks_comp, gens_comp = example_4_comparison_sigma_profiles()
    
    # Beispiel 5
    real_data, mock5 = example_5_mock_vs_real_comparison()
    
    print("\n" + "#"*70)
    print("# ALLE BEISPIELE ABGESCHLOSSEN!")
    print("#"*70)
    print("\nGenerierte Dateien:")
    print("  example1_*.png, example1_mock.csv")
    print("  example2_*.png, example2_mock.csv")
    print("  example3_*.png, example3_mock_combined.csv")
    print("  example4_*.png, example4_comparison_stats.csv")
    print("  example5_*.png")
    print("\n")


if __name__ == "__main__":
    run_all_examples()
