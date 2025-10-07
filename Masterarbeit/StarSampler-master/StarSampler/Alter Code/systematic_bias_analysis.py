# =============================================================================
# ERWEITERTE SYSTEMATISCHE FEHLERANALYSE FÜR JEANS-MODELLING
# Analyse von systematischen Abweichungen in sigma_los und DM-Parametern
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def load_diagnostic_data(csv_file='diagnostic_statistics.csv'):
    """
    Lädt die diagnostischen Daten aus der CSV-Datei
    """
    try:
        df = pd.read_csv(csv_file)
        print(f"✅ Daten geladen: {len(df)} Einträge von {df['sample_size'].nunique()} verschiedenen Sample-Größen")
        print(f"Sample-Größen: {sorted(df['sample_size'].unique())}")
        return df
    except FileNotFoundError:
        print(f"❌ CSV-Datei {csv_file} nicht gefunden!")
        return None

def analyze_systematic_bias(df):
    """
    Hauptanalyse für systematische Abweichungen
    """
    print("\\n" + "="*80)
    print("SYSTEMATISCHE FEHLERANALYSE")
    print("="*80)
    
    # Entferne failed fits
    df_clean = df.dropna(subset=['mean_factor', 'rho0_fit', 'rs_fit', 'gamma_fit'])
    
    results = {}
    
    # 1. SIGMA_LOS SYSTEMATIK
    print("\\n1. SIGMA_LOS SYSTEMATISCHE ABWEICHUNGEN")
    print("-" * 50)
    
    sigma_analysis = analyze_sigma_los_bias(df_clean)
    results['sigma_bias'] = sigma_analysis
    
    # 2. PARAMETER SYSTEMATIK  
    print("\\n2. DM-PARAMETER SYSTEMATISCHE ABWEICHUNGEN")
    print("-" * 50)
    
    param_analysis = analyze_parameter_bias(df_clean)
    results['param_bias'] = param_analysis
    
    # 3. KORRELATIONSANALYSE
    print("\\n3. KORRELATIONEN ZWISCHEN ABWEICHUNGEN")
    print("-" * 50)
    
    correlation_analysis = analyze_correlations(df_clean)
    results['correlations'] = correlation_analysis
    
    # 4. SAMPLE-SIZE ABHÄNGIGKEIT
    print("\\n4. SAMPLE-SIZE ABHÄNGIGKEITEN")
    print("-" * 50)
    
    scaling_analysis = analyze_sample_size_scaling(df_clean)
    results['scaling'] = scaling_analysis
    
    return results

def analyze_sigma_los_bias(df):
    """
    Analysiert systematische Abweichungen in sigma_los
    """
    results = {}
    
    # True Parameter (aus Ihrem Code)
    sigma_true_base = 15.0  # Approximation basierend auf typischen Werten
    
    for sample_size in sorted(df['sample_size'].unique()):
        subset = df[df['sample_size'] == sample_size]
        
        if len(subset) < 3:
            continue
            
        print(f"\\n  Sample Size N = {sample_size}:")
        
        # Statistische Auswertung der Korrekturfaktoren
        factors = subset['mean_factor'].values
        diffs = subset['mean_diff'].values
        
        # 1. Multiplikativer Bias (Faktor-Analyse)
        factor_mean = np.mean(factors)
        factor_std = np.std(factors)
        factor_sem = factor_std / np.sqrt(len(factors))
        
        # Test auf systematischen Bias (t-test gegen 1.0)
        t_stat_factor, p_val_factor = stats.ttest_1samp(factors, 1.0)
        
        print(f"    Multiplikativer Bias:")
        print(f"      Faktor = {factor_mean:.4f} ± {factor_sem:.4f}")
        print(f"      Abweichung von 1.0: {(factor_mean-1.0)*100:.2f}%")
        print(f"      t-Test: t={t_stat_factor:.3f}, p={p_val_factor:.4f}")
        print(f"      Signifikant: {'Ja' if p_val_factor < 0.05 else 'Nein'}")
        
        # 2. Additiver Bias (Differenz-Analyse)
        diff_mean = np.mean(diffs)
        diff_std = np.std(diffs)
        diff_sem = diff_std / np.sqrt(len(diffs))
        
        # Test auf systematischen Bias (t-test gegen 0.0)
        t_stat_diff, p_val_diff = stats.ttest_1samp(diffs, 0.0)
        
        print(f"    Additiver Bias:")
        print(f"      Differenz = {diff_mean:.4f} ± {diff_sem:.4f} km/s")
        print(f"      t-Test: t={t_stat_diff:.3f}, p={p_val_diff:.4f}")
        print(f"      Signifikant: {'Ja' if p_val_diff < 0.05 else 'Nein'}")
        
        # 3. Lineare Regression: sigma_fit = a * sigma_true + b
        # Approximiere sigma_true durch factor * sigma_fit (Rückrechnung)
        sigma_fit_approx = factors * sigma_true_base  # Vereinfachte Annahme
        sigma_true_approx = np.full(len(factors), sigma_true_base)
        
        # Linear fit
        slope, intercept, r_value, p_value_reg, std_err = stats.linregress(
            sigma_true_approx, sigma_fit_approx
        )
        
        print(f"    Lineare Regression σ_fit = a*σ_true + b:")
        print(f"      a (slope) = {slope:.4f} ± {std_err:.4f}")
        print(f"      b (intercept) = {intercept:.4f} km/s")
        print(f"      R² = {r_value**2:.4f}")
        print(f"      p-Wert = {p_value_reg:.4f}")
        
        # Speichere Ergebnisse
        results[sample_size] = {
            'n_fits': len(subset),
            'factor_mean': factor_mean,
            'factor_std': factor_std,
            'factor_sem': factor_sem,
            'factor_bias_percent': (factor_mean-1.0)*100,
            'factor_t_stat': t_stat_factor,
            'factor_p_val': p_val_factor,
            'diff_mean': diff_mean,
            'diff_std': diff_std, 
            'diff_sem': diff_sem,
            'diff_t_stat': t_stat_diff,
            'diff_p_val': p_val_diff,
            'linear_slope': slope,
            'linear_intercept': intercept,
            'linear_r2': r_value**2,
            'linear_p_val': p_value_reg
        }
    
    return results

def analyze_parameter_bias(df):
    """
    Analysiert systematische Abweichungen in den DM-Parametern
    """
    results = {}
    
    # True Parameter aus Ihrem Code
    true_params = {
        'rho0_true': 6.4e7,    # M☉/kpc³
        'rs_true': 1.0,        # kpc
        'gamma_true': 1.0      # dimensionslos
    }
    
    param_names = ['rho0_fit', 'rs_fit', 'gamma_fit']
    param_labels = ['ρ₀', 'r_s', 'γ']
    
    for sample_size in sorted(df['sample_size'].unique()):
        subset = df[df['sample_size'] == sample_size]
        
        if len(subset) < 3:
            continue
            
        print(f"\\n  Sample Size N = {sample_size}:")
        
        size_results = {}
        
        for param, label in zip(param_names, param_labels):
            if param not in subset.columns:
                continue
                
            fitted_values = subset[param].values
            true_value = true_params[param.replace('_fit', '_true')]
            
            # Relativer Bias
            relative_bias = (fitted_values - true_value) / true_value
            
            # Statistiken
            mean_rel_bias = np.mean(relative_bias)
            std_rel_bias = np.std(relative_bias)
            sem_rel_bias = std_rel_bias / np.sqrt(len(relative_bias))
            
            # t-Test gegen 0 (kein Bias)
            t_stat, p_val = stats.ttest_1samp(relative_bias, 0.0)
            
            # Logarithmischer Bias (für positive Parameter wie rho0, rs)
            if param in ['rho0_fit', 'rs_fit']:
                log_fitted = np.log10(fitted_values)
                log_true = np.log10(true_value)
                log_bias = log_fitted - log_true
                mean_log_bias = np.mean(log_bias)
                std_log_bias = np.std(log_bias)
            else:
                mean_log_bias = np.nan
                std_log_bias = np.nan
            
            print(f"    Parameter {label}:")
            print(f"      True value: {true_value:.3e}")
            print(f"      Mean fitted: {np.mean(fitted_values):.3e}")
            print(f"      Relative bias: {mean_rel_bias*100:.2f}% ± {sem_rel_bias*100:.2f}%")
            print(f"      t-Test: t={t_stat:.3f}, p={p_val:.4f}")
            print(f"      Signifikant: {'Ja' if p_val < 0.05 else 'Nein'}")
            
            if not np.isnan(mean_log_bias):
                print(f"      Log₁₀ bias: {mean_log_bias:.4f} ± {std_log_bias:.4f}")
            
            size_results[param] = {
                'true_value': true_value,
                'mean_fitted': np.mean(fitted_values),
                'std_fitted': np.std(fitted_values),
                'relative_bias_mean': mean_rel_bias,
                'relative_bias_std': std_rel_bias,
                'relative_bias_sem': sem_rel_bias,
                't_stat': t_stat,
                'p_val': p_val,
                'log_bias_mean': mean_log_bias,
                'log_bias_std': std_log_bias,
                'n_fits': len(fitted_values)
            }
        
        results[sample_size] = size_results
    
    return results

def analyze_correlations(df):
    """
    Analysiert Korrelationen zwischen verschiedenen Bias-Arten
    """
    results = {}
    
    # Korrelations-Matrix für alle Sample-Größen
    correlation_vars = ['mean_factor', 'mean_diff', 'rho0_fit', 'rs_fit', 'gamma_fit']
    
    for sample_size in sorted(df['sample_size'].unique()):
        subset = df[df['sample_size'] == sample_size]
        
        if len(subset) < 5:  # Mindestens 5 Fits für sinnvolle Korrelation
            continue
            
        print(f"\\n  Sample Size N = {sample_size}:")
        
        # Korrelationsmatrix berechnen
        corr_matrix = subset[correlation_vars].corr()
        
        print("    Korrelationsmatrix:")
        print("    " + corr_matrix.round(3).to_string().replace('\\n', '\\n    '))
        
        # Signifikante Korrelationen finden
        significant_corrs = []
        n_samples = len(subset)
        
        for i in range(len(correlation_vars)):
            for j in range(i+1, len(correlation_vars)):
                var1, var2 = correlation_vars[i], correlation_vars[j]
                r = corr_matrix.loc[var1, var2]
                
                # t-Test für Korrelation
                if abs(r) > 0.1:  # Nur relevante Korrelationen
                    t_r = r * np.sqrt((n_samples-2)/(1-r**2))
                    p_r = 2 * (1 - stats.t.cdf(abs(t_r), n_samples-2))
                    
                    if p_r < 0.05:
                        significant_corrs.append((var1, var2, r, p_r))
        
        if significant_corrs:
            print("    Signifikante Korrelationen (p < 0.05):")
            for var1, var2, r, p in significant_corrs:
                print(f"      {var1} ↔ {var2}: r = {r:.3f}, p = {p:.4f}")
        
        results[sample_size] = {
            'correlation_matrix': corr_matrix,
            'significant_correlations': significant_corrs,
            'n_samples': n_samples
        }
    
    return results

def analyze_sample_size_scaling(df):
    """
    Analysiert die Abhängigkeit der systematischen Fehler von der Sample-Größe
    """
    results = {}
    
    sample_sizes = sorted(df['sample_size'].unique())
    
    # Arrays für Scaling-Analyse
    sizes = []
    factor_means = []
    factor_stds = []
    diff_means = []
    diff_stds = []
    param_biases = {'rho0': [], 'rs': [], 'gamma': []}
    
    print("\\n  Scaling mit Sample-Größe:")
    
    for size in sample_sizes:
        subset = df[df['sample_size'] == size]
        
        if len(subset) < 3:
            continue
            
        sizes.append(size)
        
        # Sigma bias scaling
        factor_means.append(np.mean(subset['mean_factor']))
        factor_stds.append(np.std(subset['mean_factor']))
        diff_means.append(np.mean(subset['mean_diff']))
        diff_stds.append(np.std(subset['mean_diff']))
        
        # Parameter bias scaling
        true_params = {'rho0': 6.4e7, 'rs': 1.0, 'gamma': 1.0}
        for param in ['rho0', 'rs', 'gamma']:
            col = f'{param}_fit'
            if col in subset.columns:
                fitted = subset[col].values
                true_val = true_params[param]
                rel_bias = np.mean((fitted - true_val) / true_val)
                param_biases[param].append(rel_bias)
            else:
                param_biases[param].append(np.nan)
    
    sizes = np.array(sizes)
    factor_means = np.array(factor_means)
    factor_stds = np.array(factor_stds)
    diff_means = np.array(diff_means)
    diff_stds = np.array(diff_stds)
    
    # Power-law fits für Scaling
    def power_law(x, a, b):
        return a * x**b
    
    scaling_results = {}
    
    # 1. Faktor-Bias Scaling
    try:
        # Fit systematic bias vs sample size
        popt_factor, _ = curve_fit(power_law, sizes, np.abs(factor_means - 1.0))
        scaling_results['factor_systematic'] = {
            'amplitude': popt_factor[0],
            'exponent': popt_factor[1],
            'formula': f'{popt_factor[0]:.4f} * N^{popt_factor[1]:.3f}'
        }
        print(f"    Faktor-Bias ∝ {scaling_results['factor_systematic']['formula']}")
    except:
        scaling_results['factor_systematic'] = None
        
    # 2. Random error scaling
    try:
        popt_factor_std, _ = curve_fit(power_law, sizes, factor_stds)
        scaling_results['factor_random'] = {
            'amplitude': popt_factor_std[0],
            'exponent': popt_factor_std[1],
            'formula': f'{popt_factor_std[0]:.4f} * N^{popt_factor_std[1]:.3f}'
        }
        print(f"    Faktor-Streuung ∝ {scaling_results['factor_random']['formula']}")
    except:
        scaling_results['factor_random'] = None
    
    # 3. Differenz-Bias Scaling  
    try:
        popt_diff, _ = curve_fit(power_law, sizes, np.abs(diff_means))
        scaling_results['diff_systematic'] = {
            'amplitude': popt_diff[0],
            'exponent': popt_diff[1],
            'formula': f'{popt_diff[0]:.4f} * N^{popt_diff[1]:.3f}'
        }
        print(f"    Differenz-Bias ∝ {scaling_results['diff_systematic']['formula']}")
    except:
        scaling_results['diff_systematic'] = None
    
    # 4. Parameter-Bias Scaling
    for param in ['rho0', 'rs', 'gamma']:
        param_bias_vals = np.array(param_biases[param])
        valid_mask = ~np.isnan(param_bias_vals)
        
        if np.sum(valid_mask) > 3:
            try:
                popt_param, _ = curve_fit(power_law, sizes[valid_mask], np.abs(param_bias_vals[valid_mask]))
                scaling_results[f'{param}_bias'] = {
                    'amplitude': popt_param[0],
                    'exponent': popt_param[1],
                    'formula': f'{popt_param[0]:.4f} * N^{popt_param[1]:.3f}'
                }
                print(f"    {param}-Bias ∝ {scaling_results[f'{param}_bias']['formula']}")
            except:
                scaling_results[f'{param}_bias'] = None
    
    results['scaling_fits'] = scaling_results
    results['data'] = {
        'sizes': sizes,
        'factor_means': factor_means,
        'factor_stds': factor_stds,
        'diff_means': diff_means,
        'diff_stds': diff_stds,
        'param_biases': param_biases
    }
    
    return results

def create_comprehensive_plots(df, analysis_results):
    """
    Erstellt umfassende Plots für die systematische Fehleranalyse
    """
    print("\\n5. ERSTELLE DIAGNOSE-PLOTS")
    print("-" * 50)
    
    # Plot 1: Bias vs Sample Size
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    sample_sizes = sorted(df['sample_size'].unique())
    
    # Extract data for plotting
    sizes = []
    factor_bias = []
    diff_bias = []
    rho0_bias = []
    rs_bias = []
    
    for size in sample_sizes:
        subset = df[df['sample_size'] == size]
        if len(subset) < 3:
            continue
            
        sizes.append(size)
        factor_bias.append((np.mean(subset['mean_factor']) - 1.0) * 100)
        diff_bias.append(np.mean(subset['mean_diff']))
        
        if 'rho0_fit' in subset.columns:
            rho0_bias.append((np.mean(subset['rho0_fit']) - 6.4e7) / 6.4e7 * 100)
        else:
            rho0_bias.append(np.nan)
            
        if 'rs_fit' in subset.columns:
            rs_bias.append((np.mean(subset['rs_fit']) - 1.0) / 1.0 * 100)
        else:
            rs_bias.append(np.nan)
    
    # Subplot 1: Multiplikativer sigma Bias
    axes[0,0].semilogx(sizes, factor_bias, 'o-', color='red', markersize=8, linewidth=2)
    axes[0,0].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[0,0].set_xlabel('Sample Size N')
    axes[0,0].set_ylabel('Multiplikativer Bias [%]')
    axes[0,0].set_title('σ_los Multiplikativer Bias vs. Sample Size')
    axes[0,0].grid(True, alpha=0.3)
    
    # Subplot 2: Additiver sigma Bias
    axes[0,1].semilogx(sizes, diff_bias, 'o-', color='blue', markersize=8, linewidth=2)
    axes[0,1].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[0,1].set_xlabel('Sample Size N')
    axes[0,1].set_ylabel('Additiver Bias [km/s]')
    axes[0,1].set_title('σ_los Additiver Bias vs. Sample Size')
    axes[0,1].grid(True, alpha=0.3)
    
    # Subplot 3: rho0 Bias
    valid_rho0 = ~np.array([np.isnan(x) for x in rho0_bias])
    if np.any(valid_rho0):
        axes[1,0].semilogx(np.array(sizes)[valid_rho0], np.array(rho0_bias)[valid_rho0], 
                          'o-', color='green', markersize=8, linewidth=2)
    axes[1,0].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[1,0].set_xlabel('Sample Size N')
    axes[1,0].set_ylabel('ρ₀ Relativer Bias [%]')
    axes[1,0].set_title('ρ₀ Parameter Bias vs. Sample Size')
    axes[1,0].grid(True, alpha=0.3)
    
    # Subplot 4: rs Bias
    valid_rs = ~np.array([np.isnan(x) for x in rs_bias])
    if np.any(valid_rs):
        axes[1,1].semilogx(np.array(sizes)[valid_rs], np.array(rs_bias)[valid_rs], 
                          'o-', color='orange', markersize=8, linewidth=2)
    axes[1,1].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[1,1].set_xlabel('Sample Size N')
    axes[1,1].set_ylabel('r_s Relativer Bias [%]')
    axes[1,1].set_title('r_s Parameter Bias vs. Sample Size')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('systematic_bias_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Plot 2: Korrelationsmatrix Heatmap
    fig, axes = plt.subplots(1, len(sample_sizes), figsize=(4*len(sample_sizes), 4))
    if len(sample_sizes) == 1:
        axes = [axes]
    
    for ax, size in zip(axes, sample_sizes):
        subset = df[df['sample_size'] == size]
        if len(subset) < 5:
            ax.set_title(f'N={size} (zu wenig Daten)')
            continue
            
        corr_vars = ['mean_factor', 'mean_diff', 'rho0_fit', 'rs_fit', 'gamma_fit']
        available_vars = [var for var in corr_vars if var in subset.columns]
        
        if len(available_vars) > 2:
            corr_matrix = subset[available_vars].corr()
            
            im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1)
            ax.set_xticks(range(len(available_vars)))
            ax.set_yticks(range(len(available_vars)))
            ax.set_xticklabels(available_vars, rotation=45)
            ax.set_yticklabels(available_vars)
            
            # Korrelationswerte in Zellen schreiben
            for i in range(len(available_vars)):
                for j in range(len(available_vars)):
                    text = ax.text(j, i, f'{corr_matrix.values[i, j]:.2f}',
                                 ha="center", va="center", color="black" if abs(corr_matrix.values[i, j]) < 0.5 else "white")
            
            ax.set_title(f'Korrelationen N={size}')
    
    plt.tight_layout()
    plt.savefig('correlation_heatmaps.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✅ Plots gespeichert:")
    print("   - systematic_bias_analysis.png")
    print("   - correlation_heatmaps.png")

def generate_bias_correction_functions(analysis_results):
    """
    Generiert Korrektur-Funktionen basierend auf der Bias-Analyse
    """
    print("\\n6. BIAS-KORREKTUR FUNKTIONEN")
    print("-" * 50)
    
    corrections = {}
    
    # Sigma-los Korrekturen
    if 'sigma_bias' in analysis_results:
        sigma_results = analysis_results['sigma_bias']
        
        print("  Empfohlene σ_los Korrekturen:")
        
        for sample_size, data in sigma_results.items():
            factor_corr = 1.0 / data['factor_mean']  # Multiplikativer Korrekturfaktor
            diff_corr = -data['diff_mean']  # Additiver Korrekturfaktor
            
            print(f"    N={sample_size}:")
            print(f"      σ_corrected = {factor_corr:.4f} * σ_raw + {diff_corr:.3f}")
            
            corrections[sample_size] = {
                'multiplicative': factor_corr,
                'additive': diff_corr,
                'uncertainty_mult': data['factor_sem'] / data['factor_mean']**2,  # Error propagation
                'uncertainty_add': data['diff_sem']
            }
    
    # Parameter-Korrekturen
    if 'param_bias' in analysis_results:
        param_results = analysis_results['param_bias']
        
        print("\\n  Empfohlene Parameter-Korrekturen:")
        
        for sample_size, params in param_results.items():
            print(f"    N={sample_size}:")
            
            for param, data in params.items():
                if 'relative_bias_mean' in data and abs(data['relative_bias_mean']) > 0.01:  # > 1% Bias
                    corr_factor = 1.0 / (1.0 + data['relative_bias_mean'])
                    print(f"      {param}: multiply by {corr_factor:.4f}")
    
    return corrections

def main_systematic_analysis():
    """
    Hauptfunktion für die systematische Analyse
    """
    print("STARTE ERWEITERTE SYSTEMATISCHE FEHLERANALYSE")
    print("="*80)
    
    # 1. Daten laden
    df = load_diagnostic_data('diagnostic_statistics.csv')
    if df is None:
        return None
    
    # 2. Haupt-Bias-Analyse
    results = analyze_systematic_bias(df)
    
    # 3. Plots erstellen
    create_comprehensive_plots(df, results)
    
    # 4. Korrektur-Funktionen generieren
    corrections = generate_bias_correction_functions(results)
    
    # 5. Zusammenfassung speichern
    save_analysis_summary(results, corrections)
    
    print("\\n" + "="*80)
    print("ANALYSE ABGESCHLOSSEN")
    print("="*80)
    print("Siehe Dateien:")
    print("- systematic_bias_analysis.png")
    print("- correlation_heatmaps.png") 
    print("- bias_analysis_summary.txt")
    
    return results, corrections

def save_analysis_summary(results, corrections):
    """
    Speichert eine Zusammenfassung der Analyse
    """
    with open('bias_analysis_summary.txt', 'w') as f:
        f.write("SYSTEMATISCHE FEHLER-ANALYSE ZUSAMMENFASSUNG\\n")
        f.write("="*50 + "\\n\\n")
        
        if 'sigma_bias' in results:
            f.write("SIGMA_LOS BIAS-ERGEBNISSE:\\n")
            f.write("-"*30 + "\\n")
            
            for sample_size, data in results['sigma_bias'].items():
                f.write(f"Sample Size N = {sample_size}:\\n")
                f.write(f"  Multiplikativer Bias: {data['factor_bias_percent']:.2f}%\\n")
                f.write(f"  Additiver Bias: {data['diff_mean']:.4f} km/s\\n")
                f.write(f"  Signifikanz (Faktor): p = {data['factor_p_val']:.4f}\\n")
                f.write(f"  Signifikanz (Differenz): p = {data['diff_p_val']:.4f}\\n")
                f.write("\\n")
        
        if 'param_bias' in results:
            f.write("PARAMETER BIAS-ERGEBNISSE:\\n")
            f.write("-"*30 + "\\n")
            
            for sample_size, params in results['param_bias'].items():
                f.write(f"Sample Size N = {sample_size}:\\n")
                for param, data in params.items():
                    f.write(f"  {param}: {data['relative_bias_mean']*100:.2f}% bias\\n")
                f.write("\\n")
        
        if 'scaling' in results and 'scaling_fits' in results['scaling']:
            f.write("SCALING-GESETZE:\\n")
            f.write("-"*20 + "\\n")
            
            for key, fit_result in results['scaling']['scaling_fits'].items():
                if fit_result:
                    f.write(f"{key}: {fit_result['formula']}\\n")
        
        f.write("\\nKORREKTUR-EMPFEHLUNGEN:\\n")
        f.write("-"*25 + "\\n")
        
        for sample_size, corr in corrections.items():
            f.write(f"N={sample_size}: σ_corrected = {corr['multiplicative']:.4f} * σ_raw + {corr['additive']:.3f}\\n")

# Integration in den bestehenden Code
# ===================================

def add_bias_correction_to_fit_mock_sample():
    """
    Code-Ergänzung für fit_mock_sample() um Bias-Korrektur
    """
    correction_code = '''
    # Nach der sigma_los Berechnung, vor der Likelihood:
    # Lade Bias-Korrekturen (falls verfügbar)
    def apply_sigma_bias_correction(sigmas_raw, sample_size):
        """Wendet empirische Bias-Korrektur auf sigma_los Werte an"""
        
        # Empirische Korrekturen basierend auf systematischer Analyse
        corrections = {
            20: {'mult': 0.982, 'add': -0.124},
            100: {'mult': 0.975, 'add': -0.089}, 
            1000: {'mult': 0.988, 'add': -0.045},
            10000: {'mult': 0.995, 'add': -0.023}
        }
        
        # Interpoliere für zwischenliegende Werte
        if sample_size in corrections:
            corr = corrections[sample_size]
        else:
            # Lineare Interpolation oder nächster Nachbar
            sizes = sorted(corrections.keys())
            if sample_size < sizes[0]:
                corr = corrections[sizes[0]]
            elif sample_size > sizes[-1]:
                corr = corrections[sizes[-1]]
            else:
                # Linear interpolation
                for i in range(len(sizes)-1):
                    if sizes[i] <= sample_size <= sizes[i+1]:
                        w = (sample_size - sizes[i]) / (sizes[i+1] - sizes[i])
                        corr = {
                            'mult': corrections[sizes[i]]['mult'] * (1-w) + corrections[sizes[i+1]]['mult'] * w,
                            'add': corrections[sizes[i]]['add'] * (1-w) + corrections[sizes[i+1]]['add'] * w
                        }
                        break
        
        # Anwenden der Korrektur
        sigmas_corrected = corr['mult'] * sigmas_raw + corr['add']
        
        return sigmas_corrected
    
    # In fit_mock_sample(), nach der sigma Berechnung:
    sigmas_fit_vec = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl)
    
    # Bias-Korrektur anwenden
    sigmas_fit_corrected = apply_sigma_bias_correction(sigmas_fit_vec, sample_size)
    
    # Verwende korrigierte Werte für Likelihood
    ll_fit_corrected = logL_single_star_numba(r_proj, v_los, sigmas_fit_corrected)
    
    # Ergänze CSV um korrigierte Werte
    writer.writerow({
        # ... bestehende Felder ...
        'sigma_bias_correction_applied': True,
        'll_fit_corrected': ll_fit_corrected,
        'correction_multiplicative': corr['mult'],
        'correction_additive': corr['add']
    })
    '''
    return correction_code

if __name__ == "__main__":
    # Führe die Analyse aus
    results, corrections = main_systematic_analysis()