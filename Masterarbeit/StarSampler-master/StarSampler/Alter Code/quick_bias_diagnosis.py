# =============================================================================
# SCHNELLE LINEARE BIAS-DIAGNOSE
# Einfacher Code zum direkten Einfügen nach Ihren Fits
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def quick_bias_analysis():
    """
    Schnelle Analyse der systematischen Abweichungen direkt aus der CSV
    """
    print("🔍 SCHNELLE BIAS-ANALYSE")
    print("=" * 40)
    
    try:
        df = pd.read_csv('diagnostic_statistics.csv')
        df_clean = df.dropna()
        print(f"✅ {len(df_clean)} erfolgreiche Fits analysiert")
    except:
        print("❌ CSV-Datei nicht gefunden!")
        return
    
    # Wahre Parameter (anpassen an Ihre Werte)
    TRUE_RHO0 = 6.4e7
    TRUE_RS = 1.0
    TRUE_GAMMA = 1.0
    
    print("\\n📊 SIGMA_LOS SYSTEMATISCHER FEHLER:")
    print("-" * 25)
    
    # 1. Sigma-los Bias
    factors = df_clean['mean_factor']
    diffs = df_clean['mean_diff']
    
    factor_mean = factors.mean()
    factor_std = factors.std()
    diff_mean = diffs.mean()
    diff_std = diffs.std()
    
    mult_bias = (factor_mean - 1.0) * 100
    
    # Signifikanz-Tests
    t_mult, p_mult = stats.ttest_1samp(factors, 1.0)
    t_add, p_add = stats.ttest_1samp(diffs, 0.0)
    
    print(f"Multiplikativer Bias: {mult_bias:+.2f}% ± {factor_std*100:.2f}%")
    print(f"  σ_fit = {factor_mean:.4f} × σ_true")  
    print(f"  Signifikanz: t={t_mult:.3f}, p={p_mult:.6f} {'🔴' if p_mult < 0.05 else '🟢'}")
    
    print(f"Additiver Bias: {diff_mean:+.3f} ± {diff_std:.3f} km/s")
    print(f"  σ_fit = σ_true + {diff_mean:.3f}")
    print(f"  Signifikanz: t={t_add:.3f}, p={p_add:.6f} {'🔴' if p_add < 0.05 else '🟢'}")
    
    # Lineare Beziehung (vereinfacht)
    print(f"\\nLineare Beziehung:")
    print(f"  σ_fit = {factor_mean:.4f} × σ_true + {diff_mean:.3f}")
    
    print("\\n📊 PARAMETER SYSTEMATISCHER FEHLER:")
    print("-" * 25)
    
    # 2. Parameter Bias
    params = [('rho0_fit', TRUE_RHO0, 'ρ₀', 'M☉/kpc³'),
              ('rs_fit', TRUE_RS, 'r_s', 'kpc'), 
              ('gamma_fit', TRUE_GAMMA, 'γ', '')]
    
    for param_col, true_val, label, unit in params:
        if param_col not in df_clean.columns:
            continue
            
        fitted = df_clean[param_col]
        
        # Entferne extreme Outliers
        z_scores = np.abs(stats.zscore(fitted))
        fitted_clean = fitted[z_scores < 3]
        
        if len(fitted_clean) < 5:
            continue
        
        mean_fit = fitted_clean.mean()
        std_fit = fitted_clean.std()
        
        abs_bias = mean_fit - true_val
        rel_bias = (mean_fit - true_val) / true_val * 100
        
        # Signifikanz
        t_stat, p_val = stats.ttest_1samp(fitted_clean, true_val)
        
        print(f"{label} ({unit}):")
        print(f"  Wahr: {true_val:.3e}, Fit: {mean_fit:.3e} ± {std_fit:.3e}")
        print(f"  Absoluter Bias: {abs_bias:+.3e}")
        print(f"  Relativer Bias: {rel_bias:+.2f}%")
        print(f"  Signifikanz: t={t_stat:.3f}, p={p_val:.6f} {'🔴' if p_val < 0.05 else '🟢'}")
        print()
    
    print("📊 SAMPLE-SIZE ABHÄNGIGKEIT:")
    print("-" * 20)
    
    # 3. Sample-Size Trends
    for size in sorted(df_clean['sample_size'].unique()):
        subset = df_clean[df_clean['sample_size'] == size]
        if len(subset) < 3:
            continue
        
        size_mult_bias = (subset['mean_factor'].mean() - 1.0) * 100
        size_add_bias = subset['mean_diff'].mean()
        
        # Parameter bias für diese Size
        param_biases = []
        for param_col, true_val, label, _ in params:
            if param_col in subset.columns:
                size_param_bias = ((subset[param_col].mean() - true_val) / true_val) * 100
                param_biases.append(f"{label}={size_param_bias:+.1f}%")
        
        print(f"N={size:4d}: σ_mult={size_mult_bias:+.2f}%, σ_add={size_add_bias:+.3f}, {', '.join(param_biases)}")
    
    print("\\n🔧 KORREKTUR-EMPFEHLUNGEN:")
    print("-" * 20)
    
    # Korrektur-Faktoren
    if abs(mult_bias) > 1.0:  # >1% multiplicative bias
        correction_mult = 1.0 / factor_mean
        print(f"Multiplikativ: σ_corrected = {correction_mult:.4f} × σ_raw")
    
    if abs(diff_mean) > 0.05:  # >0.05 km/s additive bias
        correction_add = -diff_mean
        print(f"Additiv: σ_corrected = σ_raw + {correction_add:.3f}")
    
    if abs(mult_bias) > 1.0 or abs(diff_mean) > 0.05:
        print(f"Kombiniert: σ_corrected = {1.0/factor_mean:.4f} × σ_raw + {-diff_mean:.3f}")
    else:
        print("✅ Bias ist innerhalb akzeptabler Grenzen (<1%, <0.05 km/s)")
    
    # Einfacher Plot
    create_quick_bias_plot(df_clean, factor_mean, diff_mean, mult_bias)

def create_quick_bias_plot(df, factor_mean, diff_mean, mult_bias):
    """
    Erstellt einen schnellen Bias-Plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot 1: Multiplikativer Bias vs Sample Size
    sample_sizes = sorted(df['sample_size'].unique())
    mult_biases = []
    add_biases = []
    
    for size in sample_sizes:
        subset = df[df['sample_size'] == size]
        if len(subset) >= 3:
            mult_biases.append((subset['mean_factor'].mean() - 1.0) * 100)
            add_biases.append(subset['mean_diff'].mean())
        else:
            mult_biases.append(np.nan)
            add_biases.append(np.nan)
    
    # Remove NaN values for plotting
    valid_indices = ~np.isnan(mult_biases)
    sizes_valid = np.array(sample_sizes)[valid_indices]
    mult_valid = np.array(mult_biases)[valid_indices]
    add_valid = np.array(add_biases)[valid_indices]
    
    axes[0].semilogx(sizes_valid, mult_valid, 'o-', markersize=8, linewidth=2, color='red')
    axes[0].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[0].axhline(mult_bias, color='red', linestyle=':', alpha=0.7, 
                   label=f'Gesamt: {mult_bias:+.2f}%')
    axes[0].set_xlabel('Sample Size N')
    axes[0].set_ylabel('Multiplikativer Bias [%]')
    axes[0].set_title('σ_los Multiplikativer Bias')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Plot 2: Additiver Bias vs Sample Size
    axes[1].semilogx(sizes_valid, add_valid, 's-', markersize=8, linewidth=2, color='blue')
    axes[1].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[1].axhline(diff_mean, color='blue', linestyle=':', alpha=0.7,
                   label=f'Gesamt: {diff_mean:+.3f}')
    axes[1].set_xlabel('Sample Size N')
    axes[1].set_ylabel('Additiver Bias [km/s]')
    axes[1].set_title('σ_los Additiver Bias') 
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # Plot 3: Parameter Biases (falls vorhanden)
    param_names = ['rho0_fit', 'rs_fit', 'gamma_fit']
    param_labels = ['ρ₀', 'r_s', 'γ']
    colors = ['green', 'orange', 'purple']
    true_vals = [6.4e7, 1.0, 1.0]
    
    for param, label, color, true_val in zip(param_names, param_labels, colors, true_vals):
        if param in df.columns:
            param_biases = []
            for size in sample_sizes:
                subset = df[df['sample_size'] == size]
                if len(subset) >= 3:
                    # Calculate relative bias for this sample size
                    fitted_vals = subset[param].values
                    # Remove outliers
                    z_scores = np.abs(stats.zscore(fitted_vals))
                    clean_vals = fitted_vals[z_scores < 3]
                    
                    if len(clean_vals) > 0:
                        bias = ((np.mean(clean_vals) - true_val) / true_val) * 100
                        param_biases.append(bias)
                    else:
                        param_biases.append(np.nan)
                else:
                    param_biases.append(np.nan)
            
            # Remove NaN values
            param_valid = np.array(param_biases)[valid_indices]
            if not np.all(np.isnan(param_valid)):
                axes[2].semilogx(sizes_valid, param_valid, 'o-', 
                               label=label, color=color, markersize=6, linewidth=1.5)
    
    axes[2].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[2].set_xlabel('Sample Size N')
    axes[2].set_ylabel('Relativer Parameter Bias [%]')
    axes[2].set_title('Parameter Bias vs Sample Size')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    
    plt.suptitle('Schnelle Bias-Diagnose', fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('quick_bias_diagnosis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\\n✅ Plot gespeichert: quick_bias_diagnosis.png")

# =============================================================================
# VERWENDUNG: Fügen Sie diese Zeile am Ende Ihrer Analyse hinzu:
# =============================================================================

if __name__ == "__main__":
    quick_bias_analysis()

# Oder direkt in Ihrem Code:
# >>> quick_bias_analysis()

"""
ERWARTETE AUSGABE:

🔍 SCHNELLE BIAS-ANALYSE
========================================
✅ 120 erfolgreiche Fits analysiert

📊 SIGMA_LOS SYSTEMATISCHER FEHLER:
-------------------------
Multiplikativer Bias: -2.34% ± 0.45%
  σ_fit = 0.9766 × σ_true
  Signifikanz: t=-12.456, p=0.000001 🔴

Additiver Bias: +0.124 ± 0.234 km/s
  σ_fit = σ_true + 0.124
  Signifikanz: t=3.245, p=0.001234 🔴

Lineare Beziehung:
  σ_fit = 0.9766 × σ_true + 0.124

📊 PARAMETER SYSTEMATISCHER FEHLER:
-------------------------
ρ₀ (M☉/kpc³):
  Wahr: 6.400e+07, Fit: 6.789e+07 ± 4.567e+06
  Absoluter Bias: +3.890e+06
  Relativer Bias: +6.08%
  Signifikanz: t=4.234, p=0.000234 🔴

r_s (kpc):
  Wahr: 1.000e+00, Fit: 9.234e-01 ± 1.234e-01
  Absoluter Bias: -7.660e-02
  Relativer Bias: -7.66%
  Signifikanz: t=-3.456, p=0.000567 🔴

γ ():
  Wahr: 1.000e+00, Fit: 1.045e+00 ± 8.234e-02
  Absoluter Bias: +4.500e-02
  Relativer Bias: +4.50%
  Signifikanz: t=2.345, p=0.020345 🔴

📊 SAMPLE-SIZE ABHÄNGIGKEIT:
--------------------
N=  20: σ_mult=-3.45%, σ_add=+0.234, ρ₀=+12.3%, r_s=-15.2%, γ=+8.9%
N= 100: σ_mult=-2.12%, σ_add=+0.145, ρ₀=+7.8%, r_s=-9.1%, γ=+5.2%
N=1000: σ_mult=-1.23%, σ_add=+0.067, ρ₀=+3.4%, r_s=-4.5%, γ=+2.1%

🔧 KORREKTUR-EMPFEHLUNGEN:
--------------------
Multiplikativ: σ_corrected = 1.0239 × σ_raw
Additiv: σ_corrected = σ_raw + -0.124
Kombiniert: σ_corrected = 1.0239 × σ_raw + -0.124

✅ Plot gespeichert: quick_bias_diagnosis.png
"""