# =============================================================================
# LINEARE FEHLERANALYSE FÜR SYSTEMATISCHE ABWEICHUNGEN
# Einfache Analyse der Differenzen: fit_value = a * true_value + b
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
import seaborn as sns

def analyze_linear_errors(csv_file='diagnostic_statistics.csv'):
    """
    Analysiert lineare systematische Fehler in den Fit-Ergebnissen
    """
    print("🔍 LINEARE FEHLERANALYSE")
    print("=" * 50)
    
    # Lade Daten
    try:
        df = pd.read_csv(csv_file)
        print(f"✅ {len(df)} Einträge geladen")
    except FileNotFoundError:
        print("❌ CSV-Datei nicht gefunden!")
        return None
    
    # Bereinige Daten (entferne failed fits)
    df_clean = df.dropna(subset=['mean_factor', 'rho0_fit', 'rs_fit', 'gamma_fit'])
    print(f"📊 {len(df_clean)} erfolgreiche Fits zur Analyse")
    
    # Definiere wahre Parameter
    true_params = {
        'rho0_true': 6.4e7,    # M☉/kpc³
        'rs_true': 1.0,        # kpc  
        'gamma_true': 1.0      # dimensionslos
    }
    
    results = {}
    
    # 1. SIGMA_LOS LINEARE ANALYSE
    print("\n1. SIGMA_LOS LINEARE FEHLER")
    print("-" * 30)
    
    sigma_analysis = analyze_sigma_linear_errors(df_clean)
    results['sigma_errors'] = sigma_analysis
    
    # 2. PARAMETER LINEARE ANALYSE  
    print("\n2. DM-PARAMETER LINEARE FEHLER")
    print("-" * 30)
    
    param_analysis = analyze_parameter_linear_errors(df_clean, true_params)
    results['param_errors'] = param_analysis
    
    # 3. SAMPLE-SIZE ABHÄNGIGKEIT
    print("\n3. SAMPLE-SIZE ABHÄNGIGKEIT DER FEHLER")
    print("-" * 30)
    
    size_analysis = analyze_error_scaling(df_clean, true_params)
    results['scaling'] = size_analysis
    
    # 4. ERSTELLE PLOTS
    create_linear_error_plots(df_clean, true_params, results)
    
    return results

def analyze_sigma_linear_errors(df):
    """
    Analysiert lineare Fehler für sigma_los: sigma_fit = a * sigma_true + b
    """
    results = {}
    
    print("Analysiere sigma_los Verhältnis und Differenzen...")
    
    # Für alle Daten zusammen
    factors = df['mean_factor'].values
    diffs = df['mean_diff'].values
    
    # 1. Multiplikativer Fehler: factor = sigma_fit / sigma_true
    factor_mean = np.mean(factors)
    factor_std = np.std(factors)
    factor_bias = (factor_mean - 1.0) * 100  # Prozent
    
    # 2. Additiver Fehler: diff = sigma_fit - sigma_true  
    diff_mean = np.mean(diffs)
    diff_std = np.std(diffs)
    
    # 3. Lineare Regression für systematischen Trend
    # Annahme: sigma_fit = a * sigma_true + b
    # Bei perfektem Fit: a = 1, b = 0
    
    # Simuliere sigma_true durch Rückrechnung (vereinfacht)
    sigma_fit_approx = factors * 15.0  # Angenommener typischer sigma_true Wert
    sigma_true_approx = np.full_like(factors, 15.0)
    
    # Linear fit: y = a*x + b
    slope, intercept, r_value, p_value, std_err = stats.linregress(sigma_true_approx, sigma_fit_approx)
    
    print(f"  Multiplikativer Bias:")
    print(f"    Mittlerer Faktor: {factor_mean:.4f} ± {factor_std:.4f}")
    print(f"    Bias: {factor_bias:+.2f}%")
    print(f"    Streuung: {factor_std:.4f} ({factor_std/factor_mean*100:.1f}%)")
    
    print(f"  Additiver Bias:")
    print(f"    Mittlere Differenz: {diff_mean:+.3f} ± {diff_std:.3f} km/s")
    print(f"    Streuung: {diff_std:.3f} km/s")
    
    print(f"  Lineare Beziehung σ_fit = a·σ_true + b:")
    print(f"    Steigung a = {slope:.4f} ± {std_err:.4f}")
    print(f"    Achsenabschnitt b = {intercept:.3f} km/s") 
    print(f"    R² = {r_value**2:.4f}")
    print(f"    Signifikanz: p = {p_value:.6f}")
    
    # Systematische Abweichung quantifizieren
    systematic_deviation = abs(slope - 1.0)
    bias_classification = "NIEDRIG" if systematic_deviation < 0.02 else "MITTEL" if systematic_deviation < 0.05 else "HOCH"
    
    print(f"  Systematische Abweichung: {systematic_deviation:.4f} ({bias_classification})")
    
    results['overall'] = {
        'factor_mean': factor_mean,
        'factor_std': factor_std,
        'factor_bias_percent': factor_bias,
        'diff_mean': diff_mean,
        'diff_std': diff_std,
        'linear_slope': slope,
        'linear_intercept': intercept,
        'linear_r_squared': r_value**2,
        'linear_p_value': p_value,
        'systematic_deviation': systematic_deviation,
        'bias_level': bias_classification
    }
    
    return results

def analyze_parameter_linear_errors(df, true_params):
    """
    Analysiert lineare Fehler für DM-Parameter: param_fit = a * param_true + b
    """
    results = {}
    
    param_names = ['rho0_fit', 'rs_fit', 'gamma_fit']
    param_labels = ['ρ₀', 'r_s', 'γ']
    param_units = ['M☉/kpc³', 'kpc', '']
    
    for param, label, unit in zip(param_names, param_labels, param_units):
        if param not in df.columns:
            continue
            
        true_key = param.replace('_fit', '_true')
        true_value = true_params[true_key]
        fitted_values = df[param].values
        
        # Entferne extreme Outliers (3-sigma)
        z_scores = np.abs(stats.zscore(fitted_values))
        mask = z_scores < 3.0
        fitted_clean = fitted_values[mask]
        n_outliers = len(fitted_values) - len(fitted_clean)
        
        if len(fitted_clean) < 5:
            print(f"  {label}: Zu wenige gültige Werte ({len(fitted_clean)})")
            continue
        
        # Lineare Fehleranalyse
        diff_abs = fitted_clean - true_value  # Absolute Differenz
        diff_rel = (fitted_clean - true_value) / true_value  # Relative Differenz
        
        # Statistiken
        mean_fitted = np.mean(fitted_clean)
        std_fitted = np.std(fitted_clean)
        mean_abs_diff = np.mean(diff_abs)
        std_abs_diff = np.std(diff_abs) 
        mean_rel_diff = np.mean(diff_rel)
        std_rel_diff = np.std(diff_rel)
        
        # Lineare Regression: fitted = a * true + b
        # Da true_value konstant ist, vereinfachen wir zu: bias = fitted - true
        slope = mean_fitted / true_value  # Entspricht dem Faktor
        intercept = mean_fitted - slope * true_value
        
        # Signifikanz-Test (t-test gegen keinen Bias)
        t_stat, p_value = stats.ttest_1samp(fitted_clean, true_value)
        
        print(f"  Parameter {label} ({unit}):")
        print(f"    Wahrer Wert: {true_value:.3e}")
        print(f"    Gefitteter Wert: {mean_fitted:.3e} ± {std_fitted:.3e}")
        print(f"    Absolute Differenz: {mean_abs_diff:+.3e} ± {std_abs_diff:.3e}")
        print(f"    Relative Differenz: {mean_rel_diff*100:+.2f}% ± {std_rel_diff*100:.2f}%")
        print(f"    Lineare Beziehung: {label}_fit = {slope:.4f} · {label}_true + {intercept:.3e}")
        print(f"    Signifikanz: t = {t_stat:.3f}, p = {p_value:.6f}")
        if n_outliers > 0:
            print(f"    Outliers entfernt: {n_outliers}")
        
        # Bias-Bewertung
        rel_bias_abs = abs(mean_rel_diff)
        if rel_bias_abs < 0.05:
            bias_assessment = "✅ NIEDRIG (<5%)"
        elif rel_bias_abs < 0.15:
            bias_assessment = "⚠️ MITTEL (5-15%)"
        else:
            bias_assessment = "❌ HOCH (>15%)"
            
        print(f"    Bias-Bewertung: {bias_assessment}")
        print()
        
        results[param] = {
            'true_value': true_value,
            'fitted_mean': mean_fitted,
            'fitted_std': std_fitted,
            'abs_diff_mean': mean_abs_diff,
            'abs_diff_std': std_abs_diff,
            'rel_diff_mean': mean_rel_diff,
            'rel_diff_std': std_rel_diff,
            'linear_slope': slope,
            'linear_intercept': intercept,
            't_statistic': t_stat,
            'p_value': p_value,
            'n_outliers': n_outliers,
            'bias_assessment': bias_assessment,
            'n_valid': len(fitted_clean)
        }
    
    return results

def analyze_error_scaling(df, true_params):
    """
    Analysiert wie sich die Fehler mit Sample-Size skalieren
    """
    results = {}
    sample_sizes = sorted(df['sample_size'].unique())
    
    print("Sample-Size Abhängigkeit der linearen Fehler:")
    
    scaling_data = []
    
    for size in sample_sizes:
        subset = df[df['sample_size'] == size]
        n_fits = len(subset)
        
        if n_fits < 3:
            continue
        
        # Sigma-Fehler
        factor_bias = (subset['mean_factor'].mean() - 1.0) * 100
        diff_bias = subset['mean_diff'].mean()
        factor_std = subset['mean_factor'].std()
        diff_std = subset['mean_diff'].std()
        
        # Parameter-Fehler
        param_biases = {}
        for param in ['rho0_fit', 'rs_fit', 'gamma_fit']:
            if param in subset.columns:
                true_key = param.replace('_fit', '_true')
                true_val = true_params[true_key]
                fitted_vals = subset[param].values
                
                # Entferne Outliers
                z_scores = np.abs(stats.zscore(fitted_vals))
                clean_vals = fitted_vals[z_scores < 3.0]
                
                if len(clean_vals) > 0:
                    rel_bias = ((np.mean(clean_vals) - true_val) / true_val) * 100
                    param_biases[param] = rel_bias
                else:
                    param_biases[param] = np.nan
        
        print(f"  N = {size:4d} ({n_fits:2d} Fits):")
        print(f"    σ_los: Mult.Bias = {factor_bias:+6.2f}%, Add.Bias = {diff_bias:+6.3f} km/s")
        print(f"    σ_los: Streuung = {factor_std:.4f}, {diff_std:.3f} km/s")
        
        if param_biases:
            bias_str = ", ".join([f"{k.replace('_fit','')}={v:+.1f}%" 
                                for k, v in param_biases.items() if not np.isnan(v)])
            print(f"    Parameter-Bias: {bias_str}")
        
        scaling_data.append({
            'sample_size': size,
            'n_fits': n_fits,
            'factor_bias': factor_bias,
            'diff_bias': diff_bias,
            'factor_std': factor_std,
            'diff_std': diff_std,
            **param_biases
        })
    
    # Power-law Fits für Scaling
    if len(scaling_data) >= 3:
        scaling_df = pd.DataFrame(scaling_data)
        
        print("\\n  Scaling-Gesetze (Power-law Fits):")
        
        # Fit verschiedene Scaling-Beziehungen
        N_vals = scaling_df['sample_size'].values
        
        def power_law(x, a, b):
            return a * np.power(x, b)
        
        try:
            # Multiplikativer Bias Scaling
            factor_bias_vals = np.abs(scaling_df['factor_bias'].values)
            if np.all(factor_bias_vals > 0):
                popt, _ = curve_fit(power_law, N_vals, factor_bias_vals)
                print(f"    |Multiplikativer Bias| ∝ N^{popt[1]:.3f}")
            
            # Streuung Scaling
            factor_std_vals = scaling_df['factor_std'].values
            popt_std, _ = curve_fit(power_law, N_vals, factor_std_vals)
            print(f"    Faktor-Streuung ∝ N^{popt_std[1]:.3f}")
            
            # Additiver Bias Scaling
            diff_bias_vals = np.abs(scaling_df['diff_bias'].values)
            if np.all(diff_bias_vals > 0):
                popt_diff, _ = curve_fit(power_law, N_vals, diff_bias_vals)
                print(f"    |Additiver Bias| ∝ N^{popt_diff[1]:.3f}")
                
        except Exception as e:
            print(f"    Scaling-Fit fehlgeschlagen: {e}")
    
    results['scaling_data'] = scaling_data
    return results

def create_linear_error_plots(df, true_params, analysis_results):
    """
    Erstellt Plots für die lineare Fehleranalyse
    """
    print("\\n4. ERSTELLE ERROR-PLOTS")
    print("-" * 20)
    
    # Plot 1: Bias vs Sample Size
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Extract scaling data
    if 'scaling' in analysis_results and 'scaling_data' in analysis_results['scaling']:
        scaling_data = analysis_results['scaling']['scaling_data']
        scaling_df = pd.DataFrame(scaling_data)
        
        N_vals = scaling_df['sample_size']
        
        # Subplot 1: Multiplikativer Bias
        axes[0,0].semilogx(N_vals, scaling_df['factor_bias'], 'o-', 
                          markersize=8, linewidth=2, color='red')
        axes[0,0].axhline(0, color='black', linestyle='--', alpha=0.7)
        axes[0,0].set_xlabel('Sample Size N')
        axes[0,0].set_ylabel('Multiplikativer σ-Bias [%]')
        axes[0,0].set_title('Multiplikativer Bias vs Sample Size')
        axes[0,0].grid(True, alpha=0.3)
        
        # Subplot 2: Additiver Bias
        axes[0,1].semilogx(N_vals, scaling_df['diff_bias'], 's-', 
                          markersize=8, linewidth=2, color='blue')
        axes[0,1].axhline(0, color='black', linestyle='--', alpha=0.7)
        axes[0,1].set_xlabel('Sample Size N')
        axes[0,1].set_ylabel('Additiver σ-Bias [km/s]')
        axes[0,1].set_title('Additiver Bias vs Sample Size')
        axes[0,1].grid(True, alpha=0.3)
        
        # Subplot 3: Parameter Biases
        colors = ['green', 'orange', 'purple']
        param_names = ['rho0_fit', 'rs_fit', 'gamma_fit']
        param_labels = ['ρ₀', 'r_s', 'γ']
        
        for param, label, color in zip(param_names, param_labels, colors):
            if param in scaling_df.columns:
                bias_vals = scaling_df[param].values
                # Entferne NaN Werte
                valid_mask = ~np.isnan(bias_vals)
                if np.any(valid_mask):
                    axes[1,0].semilogx(N_vals[valid_mask], bias_vals[valid_mask], 
                                      'o-', label=label, color=color, markersize=6, linewidth=1.5)
        
        axes[1,0].axhline(0, color='black', linestyle='--', alpha=0.7)
        axes[1,0].set_xlabel('Sample Size N')
        axes[1,0].set_ylabel('Parameter Relativer Bias [%]')
        axes[1,0].set_title('Parameter Bias vs Sample Size')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # Subplot 4: Streuungen
        axes[1,1].loglog(N_vals, scaling_df['factor_std'], 'o-', 
                        label='Faktor-Streuung', markersize=6, linewidth=2)
        axes[1,1].loglog(N_vals, scaling_df['diff_std'], 's-', 
                        label='Differenz-Streuung [km/s]', markersize=6, linewidth=2)
        
        # Theoretische 1/√N Linie
        theoretical_scaling = 0.1 / np.sqrt(N_vals / 100)  # Normiert auf N=100
        axes[1,1].loglog(N_vals, theoretical_scaling, '--', 
                        color='gray', alpha=0.7, label='∝ 1/√N')
        
        axes[1,1].set_xlabel('Sample Size N')
        axes[1,1].set_ylabel('Streuung')
        axes[1,1].set_title('Streuung vs Sample Size')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    
    plt.suptitle('Lineare Fehleranalyse - Systematische Abweichungen', fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('linear_error_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Plot 2: Detaillierte Parameter-Analyse
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    param_names = ['rho0_fit', 'rs_fit', 'gamma_fit']
    param_labels = ['ρ₀ [M☉/kpc³]', 'r_s [kpc]', 'γ']
    
    for i, (param, label) in enumerate(zip(param_names, param_labels)):
        if param in df.columns:
            true_key = param.replace('_fit', '_true')
            true_val = true_params[true_key]
            fitted_vals = df[param].values
            
            # Entferne extreme Outliers
            z_scores = np.abs(stats.zscore(fitted_vals))
            fitted_clean = fitted_vals[z_scores < 3.0]
            
            # Histogram der gefitteten Werte
            axes[i].hist(fitted_clean, bins=min(30, len(fitted_clean)//5), 
                        alpha=0.7, density=True, color='skyblue', edgecolor='black')
            
            # Wahrer Wert markieren
            axes[i].axvline(true_val, color='red', linestyle='--', linewidth=2, 
                           label=f'True: {true_val:.2e}')
            
            # Gefitteter Mittelwert markieren  
            fitted_mean = np.mean(fitted_clean)
            axes[i].axvline(fitted_mean, color='green', linestyle='-', linewidth=2,
                           label=f'Fit: {fitted_mean:.2e}')
            
            # Bias anzeigen
            bias_percent = ((fitted_mean - true_val) / true_val) * 100
            axes[i].text(0.05, 0.95, f'Bias: {bias_percent:+.1f}%', 
                        transform=axes[i].transAxes, fontsize=12,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            
            axes[i].set_xlabel(label)
            axes[i].set_ylabel('Density')
            axes[i].set_title(f'Parameter {param_labels[i].split()[0]} Distribution')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('parameter_distributions.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✅ Plots erstellt:")
    print("   - linear_error_analysis.png")
    print("   - parameter_distributions.png")

def generate_error_correction_formulas(analysis_results):
    """
    Generiert Korrektur-Formeln basierend auf der linearen Fehleranalyse
    """
    print("\\n5. KORREKTUR-FORMELN")
    print("-" * 20)
    
    if 'sigma_errors' in analysis_results and 'overall' in analysis_results['sigma_errors']:
        sigma_data = analysis_results['sigma_errors']['overall']
        
        print("SIGMA_LOS KORREKTUR:")
        print(f"  Aktuell: σ_fit = {sigma_data['linear_slope']:.4f} × σ_true + {sigma_data['linear_intercept']:.3f}")
        print(f"  Problem: {sigma_data['bias_level']} systematischer Bias")
        
        # Korrektur-Faktoren
        mult_correction = 1.0 / sigma_data['factor_mean']
        add_correction = -sigma_data['diff_mean']
        
        print(f"\\n  EMPFOHLENE KORREKTUR:")
        print(f"  σ_corrected = {mult_correction:.4f} × σ_raw + {add_correction:.3f}")
        print(f"  oder")
        print(f"  σ_corrected = σ_raw / {sigma_data['factor_mean']:.4f} - {sigma_data['diff_mean']:.3f}")
        
    if 'param_errors' in analysis_results:
        print("\\n  PARAMETER KORREKTUREN:")
        
        for param, data in analysis_results['param_errors'].items():
            if abs(data['rel_diff_mean']) > 0.05:  # >5% Bias
                correction_factor = 1.0 / data['linear_slope']
                param_name = param.replace('_fit', '')
                print(f"    {param_name}_corrected = {correction_factor:.4f} × {param_name}_raw")

# HAUPTFUNKTION
def main_linear_error_analysis():
    """
    Führt die vollständige lineare Fehleranalyse durch
    """
    print("🔍 STARTE LINEARE FEHLERANALYSE")
    print("=" * 50)
    
    results = analyze_linear_errors('diagnostic_statistics.csv')
    
    if results:
        generate_error_correction_formulas(results)
        
        print("\\n" + "=" * 50)
        print("✅ LINEARE FEHLERANALYSE ABGESCHLOSSEN")
        print("=" * 50)
        
        # Zusammenfassung
        if 'sigma_errors' in results and 'overall' in results['sigma_errors']:
            sigma_data = results['sigma_errors']['overall']
            print(f"\\n📊 ZUSAMMENFASSUNG:")
            print(f"   Multiplikativer σ-Bias: {sigma_data['factor_bias_percent']:+.2f}%")
            print(f"   Additiver σ-Bias: {sigma_data['diff_mean']:+.3f} km/s")
            print(f"   Systematische Abweichung: {sigma_data['bias_level']}")
            print(f"   R² (Linearität): {sigma_data['linear_r_squared']:.4f}")
    
    return results

if __name__ == "__main__":
    # Führe Analyse aus
    results = main_linear_error_analysis()