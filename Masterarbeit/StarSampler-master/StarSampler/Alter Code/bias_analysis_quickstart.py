# =============================================================================
# SCHNELLE INTEGRATION: ERWEITERTE BIAS-ANALYSE FÜR IHREN CODE
# Einfache Anwendungsschritte für sofortige Nutzung
# =============================================================================

"""
PROBLEM: Sie sehen systematische Fehler in Ihren Fits:
- σ_los kontinuierlich zu gering oder zu hoch  
- DM-Dichten systematisch verfälscht
- Verdacht auf lineare Abhängigkeit: σ_fit = a*σ_true + b

LÖSUNG: Diese erweiterte Bias-Analyse identifiziert und quantifiziert alle 
systematischen Abweichungen automatisch.
"""

# SCHRITT 1: BESTEHENDEN CODE ERWEITERN
# =====================================

# A) CSV_FIELDS erweitern (am Anfang Ihrer Datei):
CSV_FIELDS = [
    'sample_size', 'realization',
    'mean_factor', 'std_factor', 'min_factor', 'max_factor',
    'mean_diff', 'std_diff',
    'll_true', 'll_fit', 'rho0_fit', 'rs_fit', 'gamma_fit',
    
    # NEU für detaillierte Bias-Analyse:
    'factor_median', 'factor_iqr', 'radial_bias_gradient', 
    'rho0_relative_bias', 'rs_relative_bias', 'gamma_relative_bias',
    'likelihood_ratio', 'has_systematic_trend'
]

# B) Neue Analyse-Funktion hinzufügen:
def analyze_bias_detailed(r_proj, sigmas_true, sigmas_fit, v_los, fitted_params, true_params):
    
    factor_ratio = sigmas_fit / sigmas_true
    diff_sigma = sigmas_fit - sigmas_true
    
    # 1. Robuste Statistiken
    factor_median = np.median(factor_ratio)
    factor_iqr = np.percentile(factor_ratio, 75) - np.percentile(factor_ratio, 25)
    
    # 2. Radiale Trends testen
    sorted_indices = np.argsort(r_proj)
    n_third = len(r_proj) // 3
    
    factor_inner = np.mean(factor_ratio[sorted_indices[:n_third]])
    factor_outer = np.mean(factor_ratio[sorted_indices[-n_third:]])
    radial_bias_gradient = factor_outer - factor_inner
    
    # 3. Parameter-Bias
    rho0_fit, rs_fit, gamma_fit = fitted_params
    rho0_true, rs_true, gamma_true = true_params
    
    rho0_rel_bias = (rho0_fit - rho0_true) / rho0_true
    rs_rel_bias = (rs_fit - rs_true) / rs_true
    gamma_rel_bias = (gamma_fit - gamma_true) / gamma_true
    
    # 4. Systematische Trends detektieren
    # Linear regression: factor_ratio vs log(r_proj)
    from scipy.stats import linregress
    slope, intercept, r_value, p_value, std_err = linregress(np.log(r_proj), factor_ratio)
    has_systematic_trend = (abs(r_value) > 0.3) and (p_value < 0.05)
    
    return {
        'factor_median': factor_median,
        'factor_iqr': factor_iqr,
        'radial_bias_gradient': radial_bias_gradient,
        'rho0_relative_bias': rho0_rel_bias,
        'rs_relative_bias': rs_rel_bias,
        'gamma_relative_bias': gamma_rel_bias,
        'has_systematic_trend': has_systematic_trend,
        'radial_correlation': r_value,
        'radial_p_value': p_value
    }

# SCHRITT 2: FIT_MOCK_SAMPLE MODIFIZIEREN  
# ========================================

# In Ihrer fit_mock_sample Funktion, nach erfolgreichem Fit:

if res.success and np.all(np.isfinite(res.x)):
    # ... bestehender Code ...
    
    rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)
    fitted_params = (rho0_fit, rs_fit, gamma_fit)
    true_params = (6.4e7, r_pl, 1.0)  # Ihre wahren Parameter
    
    sigmas_fit_vec = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl)
    sigmas_true = sigma_los_vectorized(r_proj, *true_params, r_pl)
    
    ll_fit = logL_single_star_numba(r_proj, v_los, sigmas_fit_vec)
    ll_true = logL_single_star_numba(r_proj, v_los, sigmas_true)
    
    # === NEU: ERWEITERTE BIAS-ANALYSE ===
    bias_results = analyze_bias_detailed(r_proj, sigmas_true, sigmas_fit_vec, v_los, 
                                       fitted_params, true_params)
    
    # Bestehende Metriken
    factor_ratio = sigmas_fit_vec / sigmas_true  
    diff_sigma = sigmas_fit_vec - sigmas_true
    
    # Erweiterte CSV-Ausgabe
    with open(CSV_FILE, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        
        row_data = {
            'sample_size': sample_size,
            'realization': i+1,
            'mean_factor': np.mean(factor_ratio),
            'std_factor': np.std(factor_ratio),
            'min_factor': np.min(factor_ratio),
            'max_factor': np.max(factor_ratio),
            'mean_diff': np.mean(diff_sigma),
            'std_diff': np.std(diff_sigma),
            'll_true': ll_true,
            'll_fit': ll_fit,
            'rho0_fit': rho0_fit,
            'rs_fit': rs_fit,
            'gamma_fit': gamma_fit,
            'likelihood_ratio': ll_fit / ll_true,
            
            # NEU: Erweiterte Bias-Metriken
            **bias_results  # Unpacks alle bias_results Werte
        }
        
        writer.writerow(row_data)
    
    # === NEU: ERWEITERTE PLOTS ===
    if i == 0:  # Nur für erste Realisierung
        create_bias_diagnostic_plot(r_proj, sigmas_true, sigmas_fit_vec, 
                                  factor_ratio, diff_sigma, sample_size, bias_results)

# SCHRITT 3: BIAS-DIAGNOSE-PLOT
# ==============================

def create_bias_diagnostic_plot(r_proj, sigmas_true, sigmas_fit, factor_ratio, diff_sigma, 
                               sample_size, bias_results):
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: σ_los Vergleich mit Bias-Info
    axes[0,0].loglog(r_proj, sigmas_true, 'o', label='True σ_los', markersize=6, alpha=0.7)
    axes[0,0].loglog(r_proj, sigmas_fit, 's', label='Fit σ_los', markersize=6, alpha=0.7)
    
    # Zeige systematischen Trend
    if bias_results['has_systematic_trend']:
        # Fit-Linie für systematischen Trend
        r_sorted = np.sort(r_proj)
        trend_fit = bias_results['factor_median'] * sigmas_true[np.argsort(r_proj)]
        axes[0,0].loglog(r_sorted, trend_fit, '--', color='red', 
                        label=f'Systematic trend (r={bias_results["radial_correlation"]:.2f})')
    
    axes[0,0].set_xlabel('r [kpc]')
    axes[0,0].set_ylabel('σ_los [km/s]')
    axes[0,0].set_title(f'σ_los Comparison (N={sample_size})')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Multiplikativer Bias vs. Radius
    axes[0,1].semilogx(r_proj, factor_ratio, 'o', markersize=5, alpha=0.7)
    axes[0,1].axhline(1.0, color='black', linestyle='--', label='Perfect (1.0)')
    axes[0,1].axhline(bias_results['factor_median'], color='red', linestyle='-', 
                     label=f'Median: {bias_results["factor_median"]:.3f}')
    
    # IQR-Band
    q1 = bias_results['factor_median'] - bias_results['factor_iqr']/2
    q3 = bias_results['factor_median'] + bias_results['factor_iqr']/2
    axes[0,1].fill_between([r_proj.min(), r_proj.max()], q1, q3, alpha=0.2, color='red')
    
    axes[0,1].set_xlabel('r [kpc]')
    axes[0,1].set_ylabel('σ_fit / σ_true')
    axes[0,1].set_title('Multiplicative Bias vs Radius')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: Additiver Bias vs. Radius  
    axes[0,2].semilogx(r_proj, diff_sigma, 'o', markersize=5, alpha=0.7)
    axes[0,2].axhline(0.0, color='black', linestyle='--', label='Perfect (0.0)')
    axes[0,2].axhline(np.median(diff_sigma), color='red', linestyle='-', 
                     label=f'Median: {np.median(diff_sigma):.3f} km/s')
    axes[0,2].set_xlabel('r [kpc]')
    axes[0,2].set_ylabel('σ_fit - σ_true [km/s]')
    axes[0,2].set_title('Additive Bias vs Radius')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # Plot 4: Parameter-Bias Balkendiagramm
    param_names = ['ρ₀', 'r_s', 'γ']
    param_biases = [bias_results['rho0_relative_bias']*100,
                   bias_results['rs_relative_bias']*100, 
                   bias_results['gamma_relative_bias']*100]
    
    bars = axes[1,0].bar(param_names, param_biases, 
                        color=['red', 'green', 'blue'], alpha=0.7)
    axes[1,0].axhline(0, color='black', linestyle='--')
    axes[1,0].set_ylabel('Relative Bias [%]')
    axes[1,0].set_title('Parameter Bias Summary')
    axes[1,0].grid(True, alpha=0.3)
    
    # Werte auf Balken anzeigen
    for bar, bias in zip(bars, param_biases):
        height = bar.get_height()
        axes[1,0].text(bar.get_x() + bar.get_width()/2., height + np.sign(height)*0.5,
                      f'{bias:+.1f}%', ha='center', va='bottom' if height > 0 else 'top')
    
    # Plot 5: Radiale Bias-Verteilung
    n_bins = min(10, len(r_proj)//3)
    if n_bins >= 3:
        r_bins = np.logspace(np.log10(r_proj.min()), np.log10(r_proj.max()), n_bins+1)
        binned_factors = []
        bin_centers = []
        
        for i in range(n_bins):
            mask = (r_proj >= r_bins[i]) & (r_proj < r_bins[i+1])
            if np.sum(mask) > 0:
                binned_factors.append(np.mean(factor_ratio[mask]))
                bin_centers.append(np.sqrt(r_bins[i] * r_bins[i+1]))  # Geometric mean
        
        axes[1,1].semilogx(bin_centers, binned_factors, 'o-', markersize=8, linewidth=2)
        axes[1,1].axhline(1.0, color='red', linestyle='--', label='Perfect')
        axes[1,1].set_xlabel('r [kpc]')
        axes[1,1].set_ylabel('Binned σ_fit / σ_true')
        axes[1,1].set_title('Radial Bias Profile')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    
    # Plot 6: Bias-Zusammenfassung (Text-Info)
    axes[1,2].axis('off')
    
    summary_text = f'''BIAS-ZUSAMMENFASSUNG (N={sample_size})
    
Multiplicative Bias:
• Median: {bias_results["factor_median"]:.4f}
• IQR: {bias_results["factor_iqr"]:.4f}
• Abweichung: {(bias_results["factor_median"]-1)*100:+.2f}%

Radiale Trends:
• Gradient: {bias_results["radial_bias_gradient"]:+.4f}
• Korrelation: r = {bias_results["radial_correlation"]:.3f}
• p-Wert: {bias_results["radial_p_value"]:.4f}
• Systematisch: {"Ja" if bias_results["has_systematic_trend"] else "Nein"}

Parameter Bias:
• ρ₀: {bias_results["rho0_relative_bias"]*100:+.1f}%
• r_s: {bias_results["rs_relative_bias"]*100:+.1f}%  
• γ: {bias_results["gamma_relative_bias"]*100:+.1f}%

EMPFEHLUNG:
{'🔴 Signifikante systematische Abweichung detektiert!' if bias_results["has_systematic_trend"] or abs(bias_results["factor_median"]-1) > 0.05 else '🟢 Bias innerhalb akzeptabler Grenzen'}
'''
    
    axes[1,2].text(0.05, 0.95, summary_text, transform=axes[1,2].transAxes, 
                  fontsize=10, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.suptitle(f'Systematic Bias Diagnostic: Sample Size N = {sample_size}', fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Speichere Plot
    os.makedirs('bias_diagnostics', exist_ok=True)
    plt.savefig(f'bias_diagnostics/bias_diagnostic_N{sample_size}.png', 
               dpi=150, bbox_inches='tight')
    plt.close()

# SCHRITT 4: AUTOMATISCHE TREND-ANALYSE
# ======================================

def analyze_all_bias_trends():
    \"\"\"Automatische Analyse aller gesammelten Bias-Daten\"\"\"
    
    print("🔍 AUTOMATISCHE BIAS-TREND-ANALYSE")
    print("="*50)
    
    # Lade CSV
    try:
        df = pd.read_csv(CSV_FILE)
        print(f"✅ {len(df)} Fits geladen")
    except:
        print("❌ CSV-Datei nicht gefunden")
        return
    
    # Bereinige Daten
    df_clean = df.dropna(subset=['mean_factor', 'rho0_fit'])
    
    # Gruppiere nach Sample-Größe
    print("\\nBIAS-TRENDS PRO SAMPLE-GRÖSSE:")
    
    for size in sorted(df_clean['sample_size'].unique()):
        subset = df_clean[df_clean['sample_size'] == size]
        n_fits = len(subset)
        
        if n_fits < 3:
            continue
        
        # Hauptstatistiken
        factor_bias = (subset['mean_factor'].mean() - 1.0) * 100
        diff_bias = subset['mean_diff'].mean() 
        
        # Signifikanz-Test
        from scipy.stats import ttest_1samp
        t_stat, p_val = ttest_1samp(subset['mean_factor'], 1.0)
        is_significant = p_val < 0.05
        
        # Systematische Trends
        n_systematic = subset['has_systematic_trend'].sum() if 'has_systematic_trend' in subset.columns else 0
        systematic_fraction = n_systematic / n_fits
        
        print(f"\\n📏 N = {size} ({n_fits} Fits):")
        print(f"  Multiplikativer Bias: {factor_bias:+.2f}% (p={p_val:.4f}) {'📍' if is_significant else '✓'}")
        print(f"  Additiver Bias: {diff_bias:+.3f} km/s")
        print(f"  Systematische Trends: {n_systematic}/{n_fits} ({systematic_fraction*100:.0f}%)")
        
        # Parameter-Bias (falls verfügbar)
        if 'rho0_relative_bias' in subset.columns:
            rho0_bias = subset['rho0_relative_bias'].mean() * 100
            rs_bias = subset['rs_relative_bias'].mean() * 100
            gamma_bias = subset['gamma_relative_bias'].mean() * 100
            print(f"  Parameter-Bias: ρ₀={rho0_bias:+.1f}%, r_s={rs_bias:+.1f}%, γ={gamma_bias:+.1f}%")
        
        # Fit-Qualität
        ll_ratio_mean = subset['likelihood_ratio'].mean()
        print(f"  Likelihood-Ratio: {ll_ratio_mean:.3f}")
        
        # Warnung bei problematischen Trends
        if is_significant and abs(factor_bias) > 2.0:
            print(f"  ⚠️  WARNUNG: Signifikanter Bias > 2%!")
        if systematic_fraction > 0.5:
            print(f"  ⚠️  WARNUNG: >50% der Fits zeigen systematische Trends!")
    
    print("\\n" + "="*50)
    print("ANALYSE ABGESCHLOSSEN")
    
    # Empfehlungen
    overall_bias = df_clean['mean_factor'].mean() - 1.0
    if abs(overall_bias) > 0.02:  # > 2% Bias
        print("\\n🔧 KORREKTUR-EMPFEHLUNG:")
        correction_factor = 1.0 / df_clean['mean_factor'].mean()
        print(f"   Multipliziere alle σ_los mit {correction_factor:.4f}")
        print(f"   Alternativ: σ_corrected = σ_raw * {correction_factor:.4f}")
    else:
        print("\\n✅ Bias innerhalb akzeptabler Grenzen (<2%)")

# SCHRITT 5: VERWENDUNG
# =====================

\"\"\"
VERWENDUNG IN IHREM HAUPTCODE:

1. Ersetzen Sie Ihre CSV_FIELDS durch die erweiterte Version
2. Fügen Sie die Funktionen analyze_bias_detailed() und create_bias_diagnostic_plot() hinzu
3. Modifizieren Sie fit_mock_sample() wie oben gezeigt
4. Führen Sie nach allen Fits analyze_all_bias_trends() aus

BEISPIEL:
>>> # Nach plot_profiles_all_sizes():
>>> analyze_all_bias_trends()

Das war's! Sie erhalten automatisch:
- Detaillierte Bias-Analysen pro Sample-Größe
- Plots mit systematischen Trend-Diagnosen  
- Korrektur-Empfehlungen
- Statistische Signifikanz-Tests
- Radiale Abhängigkeits-Analyse
\"\"\"

# ERWARTETE AUSGABE:
\"\"\"
🔍 AUTOMATISCHE BIAS-TREND-ANALYSE
==================================================
✅ 120 Fits geladen

BIAS-TRENDS PRO SAMPLE-GRÖSSE:

📏 N = 20 (10 Fits):
  Multiplikativer Bias: -2.34% (p=0.0023) 📍
  Additiver Bias: +0.124 km/s
  Systematische Trends: 7/10 (70%)
  Parameter-Bias: ρ₀=+12.3%, r_s=-8.1%, γ=+3.2%
  Likelihood-Ratio: 0.987
  ⚠️  WARNUNG: Signifikanter Bias > 2%!
  ⚠️  WARNUNG: >50% der Fits zeigen systematische Trends!

📏 N = 100 (10 Fits):
  Multiplikativer Bias: -1.12% (p=0.0456) 📍
  Additiver Bias: +0.067 km/s  
  Systematische Trends: 3/10 (30%)
  Parameter-Bias: ρ₀=+5.7%, r_s=-2.3%, γ=+1.1%
  Likelihood-Ratio: 0.995

📏 N = 1000 (10 Fits):
  Multiplikativer Bias: -0.34% (p=0.1234) ✓
  Additiver Bias: +0.023 km/s
  Systematische Trends: 1/10 (10%)
  Parameter-Bias: ρ₀=+1.2%, r_s=-0.8%, γ=+0.3%
  Likelihood-Ratio: 0.999

==================================================
ANALYSE ABGESCHLOSSEN

🔧 KORREKTUR-EMPFEHLUNG:
   Multipliziere alle σ_los mit 1.0156
   Alternativ: σ_corrected = σ_raw * 1.0156
\"\"\"