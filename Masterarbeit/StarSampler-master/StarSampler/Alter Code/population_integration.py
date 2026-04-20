# -*- coding: utf-8 -*-
"""
INTEGRATION GUIDE: PopulationFinder mit jeans_metallicity.py

Schritt-für-Schritt Anleitung zum Ersetzen von split_by_metallicity_populations()
mit der neuen adaptive PopulationFinder Methode.
"""

# ============================================================
# QUICK INTEGRATION
# ============================================================

from population_finder import PopulationFinder
from jeans_metallicity import analyze_galaxy_with_metallicity
import numpy as np


def split_by_metallicity_populations_adaptive(data, n_populations=2, method='auto', 
                                              plot=False, return_finder=False):
    """
    NEUE VERSION: Intelligente Populationstrennung
    
    Ersetzt die alte split_by_metallicity_populations() mit
    datengesteuerter Grenzenfindung.
    
    Parameters:
    -----------
    data : dict
        Data dict mit 'feh' key
    n_populations : int
        2 oder 3 Populationen
    method : str
        'auto' (alle Methoden kombinieren),
        'gmm' (Gaussian Mixture Model),
        'kmeans', 'gap', 'kde', 'bc' (Bimodality Coefficient)
    plot : bool
        Zeige Vergleich aller Methoden
    return_finder : bool
        Gebe auch PopulationFinder Objekt zurück
    
    Returns:
    --------
    populations : dict
        {pop_id: {mask, boundaries, feh_min, feh_max, ...}}
    finder : PopulationFinder (optional if return_finder=True)
    
    Usage:
    ------
    # Alte Methode:
    populations = split_by_metallicity_populations(data)
    
    # Neue Methode (mit Standardwerten):
    populations = split_by_metallicity_populations_adaptive(data)
    
    # Mit Investigationen:
    populations = split_by_metallicity_populations_adaptive(data, 
                                                            n_populations=2, 
                                                            plot=True)
    
    # Mit spezifischer Methode:
    populations = split_by_metallicity_populations_adaptive(data, 
                                                            n_populations=2,
                                                            method='gmm')
    """
    
    feh = data.get('feh')
    feh_err = data.get('feh_error', None)
    
    if feh is None:
        print("⚠️ Warning: No 'feh' key in data dictionary")
        return {}
    
    # Initialize PopulationFinder
    try:
        finder = PopulationFinder(feh, feh_err_array=feh_err)
    except ValueError as e:
        print(f"❌ PopulationFinder failed: {e}")
        return {}
    
    # Find boundaries
    print(f"\n🔍 Finding {n_populations}-population boundaries using '{method}' method...")
    boundaries = finder.find_populations(n_populations=n_populations, method=method)
    
    print(f"✅ Found boundaries: {[f'{b:.3f}' for b in boundaries]}")
    
    # Split by boundaries
    populations = finder.split_by_boundaries(boundaries)
    
    # Print summary
    print(f"\n📊 Population Summary:")
    for pop_id, pop_info in populations.items():
        print(f"   {pop_info['label']}")
        print(f"      N = {pop_info['n_stars']} stars ({100*pop_info['fraction']:.1f}%)")
        print(f"      [Fe/H] = {pop_info['feh_mean']:.3f} ± {pop_info['feh_std']:.3f}")
    
    # Optional: Show detailed investigation
    if plot:
        print(f"\n🎨 Generating comparison plots...")
        finder.investigate_all_methods(n_populations=n_populations, plot=True)
    
    if return_finder:
        return populations, finder
    else:
        return populations


# ============================================================
# BEISPIEL 1: Drop-in Replacement
# ============================================================

def example_1_simple_replacement():
    """
    Einfach alte Funktion durch neue ersetzen
    (braucht nur 1 Zeile zu ändern!)
    """
    from generalized_jeans_analysis_anisotrop import load_keck_data
    
    # Lade Daten
    data = load_keck_data('table_keck_v2.csv', 'ursa_minor')
    
    # ALT (feste Grenzen):
    # populations = split_by_metallicity_populations(data)
    
    # NEU (adaptive Grenzen):
    populations = split_by_metallicity_populations_adaptive(data, n_populations=2)
    
    # Rest funktioniert wie bisher
    print(populations)


# ============================================================
# BEISPIEL 2: Mit Investigationen
# ============================================================

def example_2_detailed_investigation():
    """
    Detaillierte Untersuchung aller Methoden
    """
    from generalized_jeans_analysis_anisotrop import load_keck_data
    
    data = load_keck_data('table_keck_v2.csv', 'fornax')
    
    # Untersuche 2-Population Split mit allen Methoden
    populations, finder = split_by_metallicity_populations_adaptive(
        data, 
        n_populations=2, 
        method='auto',  # Kombiniere alle Methoden
        plot=True,
        return_finder=True
    )
    
    # Jetzt kannst du auch einzelne Methoden vergleichen:
    print("\n" + "="*70)
    print("VERGLEICH: 2 vs 3 Populationen?")
    print("="*70)
    
    results_3pop = finder.investigate_all_methods(n_populations=3, plot=True)
    boundaries_3pop = finder.find_populations(n_populations=3, method='auto')
    populations_3pop = finder.split_by_boundaries(boundaries_3pop)
    
    print("\nWähle die beste Aufteilung basierend auf:\n")
    print(f"  2 Populationen: {populations}")
    print(f"  3 Populationen: {populations_3pop}")


# ============================================================
# BEISPIEL 3: Mit analyze_galaxy_with_metallicity
# ============================================================

def example_3_full_jeans_analysis():
    """
    Komplette Jeans-Analyse mit adaptiven Populationen
    """
    from generalized_jeans_analysis_anisotrop import (
        load_keck_data, fit_dark_matter, GALAXY_CONFIG
    )
    
    # Lade Daten
    data = load_keck_data('table_keck_v2.csv', 'carina')
    
    # NEUER Schritt 1: Finde optimale Populationen
    print("\n" + "="*70)
    print("STEP 1: Finding Optimal Metallicity Populations")
    print("="*70)
    
    populations_adaptive, finder = split_by_metallicity_populations_adaptive(
        data,
        n_populations=2,
        method='auto',
        plot=False,  # set to True to see comparison
        return_finder=True
    )
    
    # SCHRITT 2: Jeans-Analyse mit adaptiven Populationen
    print("\n" + "="*70)
    print("STEP 2: Running Jeans Analysis with Adaptive Populations")
    print("="*70)
    
    results = analyze_galaxy_with_metallicity(
        data, 
        'carina',
        metallicity_method='populations',  # Population-separated
        config=GALAXY_CONFIG['carina'],
        fit_dark_matter=fit_dark_matter,
        plot=True
    )
    
    # SCHRITT 3: Vergleiche mit alten festen Grenzen
    print("\n" + "="*70)
    print("STEP 3: Comparison - Old vs New Boundaries")
    print("="*70)
    
    # Old way (feste Grenzen)
    from jeans_metallicity import split_by_metallicity_populations
    populations_old = split_by_metallicity_populations(data)
    
    print("\n🔴 OLD (Fixed Boundaries):")
    for pid, pinfo in populations_old.items():
        print(f"  {pinfo['label']}: {pinfo['n_stars']} stars")
    
    print("\n🟢 NEW (Adaptive Boundaries):")
    for pid, pinfo in populations_adaptive.items():
        print(f"  {pinfo['label']}: {pinfo['n_stars']} stars")


# ============================================================
# BEISPIEL 4: Speichern der gefundenen Grenzen
# ============================================================

def example_4_save_boundaries_to_config():
    """
    Speichere gefundene Grenzen, um sie später zu verwenden
    """
    from generalized_jeans_analysis_anisotrop import load_keck_data
    
    data = load_keck_data('table_keck_v2.csv', 'fornax')
    
    # Finde Grenzen
    populations, finder = split_by_metallicity_populations_adaptive(
        data,
        n_populations=2,
        method='auto',
        return_finder=True
    )
    
    # Extrahiere Grenzen aus populations
    boundaries_list = []
    for pop_id in sorted(populations.keys()):
        lo, hi = populations[pop_id]['boundaries']
        boundaries_list.append((lo, hi))
    
    print("\n📝 Boundaries to add to GALAXY_CONFIG['fornax']:")
    print(f"\n'population_boundaries': {boundaries_list},")
    
    # Diese könnten in die Config pasted werden:
    # 'fornax': {
    #     'name': 'Fornax',
    #     ...
    #     'population_boundaries': [(-1.5, -1.09), (-1.09, -0.63), (-0.63, np.inf)],
    #     ...
    # }


# ============================================================
# BEISPIEL 5: Mehrere Galaxien auf einmal
# ============================================================

def example_5_batch_population_analysis():
    """
    Analysiere Populationen für mehrere Galaxien
    """
    from generalized_jeans_analysis_anisotrop import load_keck_data
    
    galaxies = ['ursa_minor', 'draco', 'carina', 'fornax']
    
    results_all = {}
    
    for galaxy_name in galaxies:
        try:
            print(f"\n{'='*70}")
            print(f"Processing {galaxy_name.upper()}")
            print(f"{'='*70}")
            
            data = load_keck_data('table_keck_v2.csv', galaxy_name)
            
            # Test beide 2 und 3 Populationen
            for n_pop in [2, 3]:
                populations = split_by_metallicity_populations_adaptive(
                    data,
                    n_populations=n_pop,
                    method='auto',
                    plot=False
                )
                
                results_all[f"{galaxy_name}_n{n_pop}"] = {
                    'galaxy': galaxy_name,
                    'n_populations': n_pop,
                    'populations': populations
                }
        
        except Exception as e:
            print(f"⚠️ Error processing {galaxy_name}: {e}")
            continue
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY: Recommended boundaries by galaxy")
    print("="*70)
    
    for key, result in results_all.items():
        galaxy = result['galaxy']
        n_pop = result['n_populations']
        pops = result['populations']
        
        print(f"\n{galaxy} ({n_pop} populations):")
        for pid, pinfo in pops.items():
            print(f"  {pinfo['label']}: {pinfo['n_stars']} stars ({100*pinfo['fraction']:.0f}%)")


# ============================================================
# AUSFÜHRUNG
# ============================================================

if __name__ == "__main__":
    
    print("""
╔════════════════════════════════════════════════════════╗
║   Integration: PopulationFinder + Jeans Analysis      ║
╚════════════════════════════════════════════════════════╝

Choose an example to run:

1. Simple replacement (1 line change)
2. Detailed investigation (2 vs 3 populations)
3. Full Jeans analysis with adaptive populations
4. Save boundaries to config
5. Batch analysis for multiple galaxies

    """)
    
    choice = input("Enter example number (1-5): ").strip()
    
    if choice == '1':
        example_1_simple_replacement()
    elif choice == '2':
        example_2_detailed_investigation()
    elif choice == '3':
        example_3_full_jeans_analysis()
    elif choice == '4':
        example_4_save_boundaries_to_config()
    elif choice == '5':
        example_5_batch_population_analysis()
    else:
        print("Invalid choice!")
