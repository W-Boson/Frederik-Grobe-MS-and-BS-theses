# =============================================================================
# J-FACTOR INTEGRATION FÜR IHRE BESTEHENDEN CODES
# =============================================================================

# ERGÄNZUNGEN FÜR "Bandzusammen_eigenes_Modell-Gamma.py" (Mock-Data Analysis)
# --------------------------------------------------------------------------

def add_j_factor_to_mock_analysis():
    """
    Ergänzungen für fit_mock_sample() Funktion
    """
    j_factor_mock_code = '''
    # Fügen Sie diese Imports hinzu:
    from j_factor_implementation import (
        compute_j_factor_angular, 
        j_factor_uncertainty_propagation,
        analyze_dwarf_with_j_factor
    )
    
    # In der fit_mock_sample() Funktion, nach dem erfolgreichen Fit:
    if res.success:
        # Bestehender Code...
        rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)
        
        # NEU: J-Faktor Berechnung
        print(f"🎯 Berechne J-Faktor für Mock-Sample N={sample_size}...")
        
        # Standard J-Faktor (Punkt-Schätzer)
        j_result = compute_j_factor_angular(
            R_max=3.0,  # kpc
            rho_0=rho0_fit,
            r_s=rs_fit, 
            gamma=gamma_fit,
            alpha_max=0.5,  # degrees, standard für dwarf studies
            distance_kpc=50,  # Angenommene Distanz für Mock
            N_R=100,
            N_s=150,
            integration_method='fixed'
        )
        
        # Für größere Samples: Unsicherheitspropagation
        j_stats = None
        if sample_size >= 100:
            j_stats = j_factor_uncertainty_propagation(
                r_proj, v_los, r_pl, bounds,
                alpha_max=0.5,
                distance_kpc=50,
                n_bootstrap=min(200, sample_size),  # Adaptive bootstrap
                fit_kwargs={'maxiter': 20, 'popsize': 5}
            )
        
        # Erweitere CSV Fields um J-Faktor
        extended_row = {
            'sample_size': sample_size,
            'realization': i,
            'mean_factor': np.mean(factor_ratio),
            'std_factor': np.std(factor_ratio), 
            'min_factor': np.min(factor_ratio),
            'max_factor': np.max(factor_ratio),
            'mean_diff': mean_diff,
            'std_diff': std_diff,
            'll_true': ll_true,
            'll_fit': ll_fit,
            'rho0_fit': rho0_fit,
            'rs_fit': rs_fit,
            'gamma_fit': gamma_fit,
            # NEU: J-Faktor Spalten
            'log10_J_point': j_result['log10_J'],
            'log10_J_median': j_stats['log10_J_median'] if j_stats else np.nan,
            'log10_J_std': j_stats['log10_J_std'] if j_stats else np.nan,
            'log10_J_68_lower': j_stats['log10_J_68_lower'] if j_stats else np.nan,
            'log10_J_68_upper': j_stats['log10_J_68_upper'] if j_stats else np.nan,
            'j_success_rate': j_stats['success_rate'] if j_stats else np.nan
        }
        
        print(f"   log₁₀(J) = {j_result['log10_J']:.2f}")
        if j_stats:
            print(f"   mit Unsicherheit: +{j_stats['log10_J_68_upper']:.2f}/-{j_stats['log10_J_68_lower']:.2f}")
    '''
    return j_factor_mock_code

# ERGÄNZUNGEN FÜR "eigenes_Modell-Gamma-Ursa.py" (Reale Ursa Minor Daten)
# --------------------------------------------------------------------------

def add_j_factor_to_ursa_analysis():
    """
    Ergänzungen für Ursa Minor Analyse
    """
    j_factor_ursa_code = '''
    # Fügen Sie diese Imports hinzu:
    from j_factor_implementation import (
        compute_j_factor_angular,
        j_factor_uncertainty_propagation, 
        analyze_dwarf_with_j_factor
    )
    
    # Nach dem erfolgreichen Dark Matter Fit:
    if res.success:
        print("\\n" + "="*60)
        print("J-FAKTOR ANALYSE FÜR URSA MINOR")
        print("="*60)
        
        # Ursa Minor spezifische Parameter
        ursa_distance_kpc = 76  # kpc (Literaturwert)
        integration_angle = 0.5  # degrees (standard für dwarf studies)
        
        # Vollständige J-Faktor Analyse
        j_results = analyze_dwarf_with_j_factor(
            r_proj=r_proj,
            v_los=v_los,
            r_pl=r_pl,
            bounds=bounds,
            dwarf_name="Ursa Minor",
            distance_kpc=ursa_distance_kpc,
            alpha_integration=integration_angle,
            save_plots=True,
            n_bootstrap=500  # Für robuste Unsicherheiten
        )
        
        if j_results and j_results['j_factor_stats']:
            # Vergleich mit Chang & Necib Literaturwerten
            print("\\n📚 LITERATURVERGLEICH:")
            
            # Ursa Minor aus Chang & Necib (2021), Tabelle D1:
            literature_log10_J = 18.93  # +0.19/-0.27 (GS15 Werte)
            our_log10_J = j_results['j_factor_stats']['log10_J_median']
            
            print(f"   Literatur (GS15): log₁₀(J) = 18.93 +0.19/-0.27")
            print(f"   Unsere Analyse:   log₁₀(J) = {our_log10_J:.2f} +{j_results['j_factor_stats']['log10_J_68_upper']:.2f}/-{j_results['j_factor_stats']['log10_J_68_lower']:.2f}")
            print(f"   Differenz: Δlog₁₀(J) = {our_log10_J - literature_log10_J:.2f}")
            
            # Klassifizierung für Indirect Detection
            if our_log10_J > 19.0:
                detection_potential = "🌟 HOCH - Prime target für DM searches"
            elif our_log10_J > 18.0:
                detection_potential = "⭐ MITTEL - Guter candidate"  
            else:
                detection_potential = "📊 NIEDRIG - Schwieriges target"
                
            print(f"   Detection Potential: {detection_potential}")
            
            # Speichere Ergebnisse für weitere Analyse
            j_factor_results = {
                'dwarf': 'Ursa Minor',
                'distance_kpc': ursa_distance_kpc,
                'integration_angle_deg': integration_angle, 
                'n_stars': len(r_proj),
                'log10_J_point': j_results['j_factor_point']['log10_J'],
                'log10_J_median': j_results['j_factor_stats']['log10_J_median'],
                'log10_J_uncertainty_lower': j_results['j_factor_stats']['log10_J_68_lower'],
                'log10_J_uncertainty_upper': j_results['j_factor_stats']['log10_J_68_upper'],
                'bootstrap_success_rate': j_results['j_factor_stats']['success_rate'],
                'dm_rho0': j_results['dm_parameters']['rho_0'],
                'dm_rs': j_results['dm_parameters']['r_s'],
                'dm_gamma': j_results['dm_parameters']['gamma']
            }
            
            # Optional: Speichere als JSON für weitere Verwendung
            import json
            with open('ursa_minor_j_factor_results.json', 'w') as f:
                json.dump(j_factor_results, f, indent=2, default=str)
                
            print("\\n💾 Ergebnisse gespeichert in: ursa_minor_j_factor_results.json")
        
        # NEU: J-Faktor Profil Plot
        print("\\n📈 Erstelle J-Faktor Profil Plot...")
        
        rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)
        R_profile = np.logspace(-2, 0.5, 50)  # 0.01 - 3 kpc
        
        J_profile = compute_j_factor_profile(
            R_profile, rho0_fit, rs_fit, gamma_fit, 
            s_max=5*rs_fit, N_s=200
        )
        
        # Kumulatives J(< R)
        J_cumulative = np.array([
            compute_j_factor_angular(
                R_max=R, rho_0=rho0_fit, r_s=rs_fit, gamma=gamma_fit,
                alpha_max=np.degrees(np.arctan(R/ursa_distance_kpc)),
                distance_kpc=ursa_distance_kpc, N_R=50, N_s=100
            )['J_factor'] for R in R_profile
        ])
        
        # Plot J-Faktor Profile
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.loglog(R_profile, J_profile, 'b-', linewidth=2, 
                   label=f'J(R) profile\\nγ={gamma_fit:.2f}')
        plt.xlabel('Projected Radius R [kpc]')
        plt.ylabel('J(R) [M☉²/kpc⁵]')
        plt.title('J-Factor Differential Profile')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.loglog(R_profile, J_cumulative, 'r-', linewidth=2,
                   label=f'J(< R)\\nTotal at 0.5° = {j_results["j_factor_point"]["log10_J"]:.2f}')
        plt.xlabel('Projected Radius R [kpc]')  
        plt.ylabel('J(< R) [GeV²/cm⁵]')
        plt.title('J-Factor Cumulative Profile')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('ursa_minor_j_factor_profiles.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print("📊 J-Faktor Profile Plot gespeichert als: ursa_minor_j_factor_profiles.png")
    '''
    return j_factor_ursa_code

# ERWEITERTE CSV FELDER FÜR MOCK-DATA ANALYSE
# --------------------------------------------------------------------------

def get_extended_csv_fields():
    """
    Erweiterte CSV-Felder inklusive J-Faktor Spalten
    """
    EXTENDED_CSV_FIELDS = [
        # Bestehende Felder
        'sample_size', 'realization',
        'mean_factor', 'std_factor', 'min_factor', 'max_factor',
        'mean_diff', 'std_diff',
        'll_true', 'll_fit', 'rho0_fit', 'rs_fit', 'gamma_fit',
        
        # Neue J-Faktor Felder
        'log10_J_point',        # Punkt-Schätzer
        'log10_J_median',       # Bootstrap Median
        'log10_J_std',          # Bootstrap Standardabweichung
        'log10_J_68_lower',     # 68% CI untere Grenze
        'log10_J_68_upper',     # 68% CI obere Grenze
        'log10_J_95_lower',     # 95% CI untere Grenze  
        'log10_J_95_upper',     # 95% CI obere Grenze
        'j_success_rate',       # Bootstrap Erfolgsrate
        'j_computation_time'    # Rechenzeit für J-Faktor
    ]
    
    return EXTENDED_CSV_FIELDS

# VERGLEICHSANALYSE MIT CHANG & NECIB LITERATUR
# --------------------------------------------------------------------------

def compare_with_chang_necib_literature():
    """
    Vergleichsfunktion mit publizierten J-Faktoren aus Chang & Necib (2021)
    """
    # Literaturwerte aus Chang & Necib Supplementary Material, Table D1
    literature_j_factors = {
        'Ursa Major II': {'log10_J': 19.42, 'uncertainty': (0.44, 0.42), 'n_stars': 20},
        'Segue 1': {'log10_J': 19.36, 'uncertainty': (0.32, 0.35), 'n_stars': 70}, 
        'Coma Berenices': {'log10_J': 19.02, 'uncertainty': (0.37, 0.41), 'n_stars': 59},
        'Ursa Minor': {'log10_J': 18.93, 'uncertainty': (0.27, 0.19), 'n_stars': 313},
        'Draco': {'log10_J': 18.84, 'uncertainty': (0.12, 0.13), 'n_stars': 292},
        'Sculptor': {'log10_J': 18.54, 'uncertainty': (0.06, 0.05), 'n_stars': 1365},
        'Bootes I': {'log10_J': 18.24, 'uncertainty': (0.40, 0.37), 'n_stars': 37},
        'Leo II': {'log10_J': 17.97, 'uncertainty': (0.20, 0.18), 'n_stars': 126}
    }
    
    def compare_j_factor_result(dwarf_name, our_log10_J, our_uncertainty_lower, our_uncertainty_upper):
        """
        Vergleiche unsere Ergebnisse mit Literatur
        """
        if dwarf_name not in literature_j_factors:
            print(f"⚠️  Keine Literaturwerte für {dwarf_name} verfügbar")
            return
            
        lit = literature_j_factors[dwarf_name]
        difference = our_log10_J - lit['log10_J']
        
        # Kombinierte Unsicherheit (quadratisch)
        combined_uncertainty = np.sqrt(
            ((our_uncertainty_lower + our_uncertainty_upper) / 2)**2 + 
            ((lit['uncertainty'][0] + lit['uncertainty'][1]) / 2)**2
        )
        
        # Statistischer Vergleich
        z_score = abs(difference) / combined_uncertainty
        
        print(f"\\n📊 LITERATURVERGLEICH - {dwarf_name}")
        print(f"   Chang & Necib: log₁₀(J) = {lit['log10_J']:.2f} +{lit['uncertainty'][1]:.2f}/-{lit['uncertainty'][0]:.2f}")
        print(f"   Unsere Analyse: log₁₀(J) = {our_log10_J:.2f} +{our_uncertainty_upper:.2f}/-{our_uncertainty_lower:.2f}")
        print(f"   Differenz: Δlog₁₀(J) = {difference:.2f}")
        print(f"   Z-Score: {z_score:.1f}")
        
        if z_score < 1:
            agreement = "✅ Ausgezeichnete Übereinstimmung"
        elif z_score < 2:
            agreement = "👍 Gute Übereinstimmung"
        elif z_score < 3:
            agreement = "⚠️  Moderate Abweichung"
        else:
            agreement = "❌ Signifikante Abweichung"
            
        print(f"   Bewertung: {agreement}")
        
        return {
            'literature_log10_J': lit['log10_J'],
            'our_log10_J': our_log10_J,
            'difference': difference,
            'z_score': z_score,
            'agreement_level': agreement
        }
    
    return compare_j_factor_result

# BEISPIEL-VERWENDUNG
# --------------------------------------------------------------------------

def example_integration():
    """
    Beispiel wie die Integration aussehen könnte
    """
    example_code = '''
    # In Ihrem Mock-Data Code:
    from j_factor_integration import get_extended_csv_fields
    
    # Aktualisierte CSV-Felder verwenden
    CSV_FIELDS = get_extended_csv_fields()
    
    # In der Fit-Schleife:
    for i in range(num_samples):
        # ... bestehender Fit-Code ...
        
        if res.success:
            # J-Faktor Integration
            j_result = compute_j_factor_angular(...)
            j_stats = j_factor_uncertainty_propagation(...)
            
            # Erweiterte CSV-Daten
            csv_row.update({
                'log10_J_point': j_result['log10_J'],
                'log10_J_median': j_stats['log10_J_median'] if j_stats else np.nan,
                # ... weitere J-Faktor Felder
            })
    
    # In Ihrem Ursa Minor Code:
    from j_factor_integration import compare_with_chang_necib_literature
    
    compare_func = compare_with_chang_necib_literature()
    comparison = compare_func("Ursa Minor", our_log10_J, uncertainty_lower, uncertainty_upper)
    '''
    
    return example_code

if __name__ == "__main__":
    print("J-Factor Integration Code für Chang & Necib Analyse")
    print("="*60)
    print("Dieses Modul enthält alle Ergänzungen für:")
    print("✅ Mock-Data Analyse (Bandzusammen_eigenes_Modell-Gamma.py)")
    print("✅ Ursa Minor Analyse (eigenes_Modell-Gamma-Ursa.py)") 
    print("✅ Literaturvergleich mit Chang & Necib (2021)")
    print("✅ Erweiterte CSV-Ausgabe")
    print("✅ Unsicherheitspropagation")