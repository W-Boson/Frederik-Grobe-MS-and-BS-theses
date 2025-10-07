# =============================================================================
# INTEGRATION DER BIAS-ANALYSE IN IHREN BESTEHENDEN CODE
# Ergänzungen für Bandzusammen_eigenes_Modell-Gamma.py
# =============================================================================

# NEUE CSV-FELDER FÜR ERWEITERTE ANALYSE
# ======================================

# Erweitere die CSV_FIELDS um zusätzliche Bias-Analyse Felder:
CSV_FIELDS = [
    'sample_size', 'realization',
    'mean_factor', 'std_factor', 'min_factor', 'max_factor',
    'mean_diff', 'std_diff',
    'll_true', 'll_fit', 'rho0_fit', 'rs_fit', 'gamma_fit',
    
    # NEU: Detaillierte sigma_los Analyse
    'factor_median', 'factor_iqr', 'factor_skewness',
    'diff_median', 'diff_iqr', 'diff_skewness', 
    
    # NEU: Radiale Abhängigkeit
    'factor_inner_third', 'factor_middle_third', 'factor_outer_third',
    'diff_inner_third', 'diff_middle_third', 'diff_outer_third',
    
    # NEU: Parameter-spezifische Bias
    'rho0_relative_bias', 'rs_relative_bias', 'gamma_relative_bias',
    'rho0_log_bias', 'rs_log_bias',
    
    # NEU: Fit-Qualität
    'fit_convergence_iterations', 'fit_runtime_seconds',
    'likelihood_ratio', 'chi2_goodness_of_fit',
    
    # NEU: Systematische Checks
    'has_outlier_sigmas', 'fraction_negative_residuals', 
    'max_relative_residual', 'residual_autocorrelation'
]

# ERWEITERTE BIAS-ANALYSE FUNKTIONEN
# ==================================

def compute_enhanced_bias_metrics(r_proj, sigmas_true, sigmas_fit, v_los):
    """
    Berechnet erweiterte Bias-Metriken für detaillierte Analyse
    """
    factor_ratio = sigmas_fit / sigmas_true
    diff_sigma = sigmas_fit - sigmas_true
    
    # 1. Robust statistics
    factor_median = np.median(factor_ratio)
    factor_iqr = np.percentile(factor_ratio, 75) - np.percentile(factor_ratio, 25)
    factor_skewness = stats.skew(factor_ratio)
    
    diff_median = np.median(diff_sigma)
    diff_iqr = np.percentile(diff_sigma, 75) - np.percentile(diff_sigma, 25)
    diff_skewness = stats.skew(diff_sigma)
    
    # 2. Radiale Abhängigkeit (Drittel-Analyse)
    n_stars = len(r_proj)
    sorted_indices = np.argsort(r_proj)
    
    n_third = n_stars // 3
    inner_indices = sorted_indices[:n_third]
    middle_indices = sorted_indices[n_third:2*n_third]  
    outer_indices = sorted_indices[2*n_third:]
    
    factor_inner = np.mean(factor_ratio[inner_indices]) if len(inner_indices) > 0 else np.nan
    factor_middle = np.mean(factor_ratio[middle_indices]) if len(middle_indices) > 0 else np.nan
    factor_outer = np.mean(factor_ratio[outer_indices]) if len(outer_indices) > 0 else np.nan
    
    diff_inner = np.mean(diff_sigma[inner_indices]) if len(inner_indices) > 0 else np.nan
    diff_middle = np.mean(diff_sigma[middle_indices]) if len(middle_indices) > 0 else np.nan
    diff_outer = np.mean(diff_sigma[outer_indices]) if len(outer_indices) > 0 else np.nan
    
    # 3. Outlier Detection
    factor_z_scores = np.abs(stats.zscore(factor_ratio))
    has_outlier_sigmas = np.any(factor_z_scores > 3.0)  # 3-sigma outliers
    
    # 4. Residual Analysis
    residuals = (v_los - 0) / sigmas_fit  # Normalized residuals (mean v_los ≈ 0)
    fraction_negative_residuals = np.sum(residuals < 0) / len(residuals)
    max_relative_residual = np.max(np.abs(residuals))
    
    # 5. Autocorrelation of residuals (radial ordering)
    residuals_sorted = residuals[sorted_indices]
    if len(residuals_sorted) > 3:
        autocorr = np.corrcoef(residuals_sorted[:-1], residuals_sorted[1:])[0, 1]
        residual_autocorrelation = autocorr if not np.isnan(autocorr) else 0.0
    else:
        residual_autocorrelation = 0.0
    
    return {
        'factor_median': factor_median,
        'factor_iqr': factor_iqr, 
        'factor_skewness': factor_skewness,
        'diff_median': diff_median,
        'diff_iqr': diff_iqr,
        'diff_skewness': diff_skewness,
        'factor_inner_third': factor_inner,
        'factor_middle_third': factor_middle,
        'factor_outer_third': factor_outer,
        'diff_inner_third': diff_inner,
        'diff_middle_third': diff_middle,
        'diff_outer_third': diff_outer,
        'has_outlier_sigmas': has_outlier_sigmas,
        'fraction_negative_residuals': fraction_negative_residuals,
        'max_relative_residual': max_relative_residual,
        'residual_autocorrelation': residual_autocorrelation
    }

def compute_parameter_bias_metrics(fitted_params, true_params):
    """
    Berechnet Parameter-spezifische Bias-Metriken
    """
    rho0_fit, rs_fit, gamma_fit = fitted_params
    rho0_true, rs_true, gamma_true = true_params
    
    # Relative bias
    rho0_rel_bias = (rho0_fit - rho0_true) / rho0_true
    rs_rel_bias = (rs_fit - rs_true) / rs_true  
    gamma_rel_bias = (gamma_fit - gamma_true) / gamma_true
    
    # Log bias (für positive Parameter)
    rho0_log_bias = np.log10(rho0_fit) - np.log10(rho0_true)
    rs_log_bias = np.log10(rs_fit) - np.log10(rs_true) if rs_fit > 0 and rs_true > 0 else np.nan
    
    return {
        'rho0_relative_bias': rho0_rel_bias,
        'rs_relative_bias': rs_rel_bias,
        'gamma_relative_bias': gamma_rel_bias,
        'rho0_log_bias': rho0_log_bias,
        'rs_log_bias': rs_log_bias
    }

def compute_fit_quality_metrics(res, start_time, end_time, ll_true, ll_fit, r_proj, v_los, sigmas_fit):
    """
    Berechnet Fit-Qualitäts-Metriken
    """
    # Fit convergence info
    fit_iterations = getattr(res, 'nit', np.nan)
    fit_runtime = end_time - start_time
    
    # Likelihood ratio
    likelihood_ratio = ll_fit / ll_true if ll_true != 0 else np.nan
    
    # Chi-square goodness of fit approximation
    # Verwende |v_los| als beobachtete Werte, sigmas_fit als erwartete "Streuung"
    residuals_norm = v_los / sigmas_fit
    chi2_approx = np.sum(residuals_norm**2)
    dof = len(r_proj) - 3  # 3 fitted parameters
    chi2_goodness = chi2_approx / dof if dof > 0 else np.nan
    
    return {
        'fit_convergence_iterations': fit_iterations,
        'fit_runtime_seconds': fit_runtime,
        'likelihood_ratio': likelihood_ratio,
        'chi2_goodness_of_fit': chi2_goodness
    }

# MODIFIKATION DER FIT_MOCK_SAMPLE FUNKTION  
# ==========================================

def fit_mock_sample_enhanced(sample_size, num_samples=10, r_pl=1.0):
    """
    Erweiterte Version der fit_mock_sample Funktion mit detaillierter Bias-Analyse
    """
    
    # ... [Bestehender Code bis zum erfolgreichen Fit] ...
    
    if res.success and np.all(np.isfinite(res.x)):
        
        # Fit-Parameter extrahieren
        rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)
        fitted_params = (rho0_fit, rs_fit, gamma_fit)
        true_params = (6.4e7, r_pl, 1.0)  # Ihre true Parameter
        
        # Sigma-los Berechnungen
        sigmas_fit_vec = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl)
        sigmas_true = sigma_los_vectorized(r_proj, *true_params, r_pl)
        
        # Likelihood-Berechnungen
        ll_fit = logL_single_star_numba(r_proj, v_los, sigmas_fit_vec)
        ll_true = logL_single_star_numba(r_proj, v_los, sigmas_true)
        
        # === NEUE ERWEITERTE ANALYSEN ===
        
        # 1. Erweiterte Bias-Metriken
        bias_metrics = compute_enhanced_bias_metrics(r_proj, sigmas_true, sigmas_fit_vec, v_los)
        
        # 2. Parameter-Bias-Metriken  
        param_metrics = compute_parameter_bias_metrics(fitted_params, true_params)
        
        # 3. Fit-Qualitäts-Metriken
        fit_metrics = compute_fit_quality_metrics(res, start, end, ll_true, ll_fit, r_proj, v_los, sigmas_fit_vec)
        
        # 4. Bestehende Metriken (Kompatibilität)
        factor_ratio = sigmas_fit_vec / sigmas_true
        diff_sigma = sigmas_fit_vec - sigmas_true
        
        # === ERWEITERTE CSV-AUSGABE ===
        
        with open(CSV_FILE, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            
            # Kombiniere alle Metriken
            row_data = {
                # Bestehende Felder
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
            }
            
            # Erweiterte Felder
            row_data.update(bias_metrics)
            row_data.update(param_metrics)  
            row_data.update(fit_metrics)
            
            writer.writerow(row_data)
        
        # === ERWEITERTE PLOTS ===
        
        # Plot mit radialer Bias-Analyse
        create_enhanced_diagnostic_plot(r_proj, sigmas_true, sigmas_fit_vec, v_los, 
                                      sample_size, i+1, bias_metrics)
    
    # ... [Rest der bestehenden Funktion] ...

def create_enhanced_diagnostic_plot(r_proj, sigmas_true, sigmas_fit, v_los, sample_size, realization, bias_metrics):
    """
    Erstellt erweiterte diagnostische Plots
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    factor_ratio = sigmas_fit / sigmas_true
    diff_sigma = sigmas_fit - sigmas_true
    residuals = v_los / sigmas_fit
    
    # Plot 1: Klassischer Vergleich
    axes[0,0].plot(r_proj, sigmas_true, '.', label='True model', markersize=8, alpha=0.7)
    axes[0,0].plot(r_proj, sigmas_fit, '*', label='Fit model', markersize=8, alpha=0.7)
    axes[0,0].set_xlabel('r [kpc]')
    axes[0,0].set_ylabel('σ_los [km/s]')
    axes[0,0].legend()
    axes[0,0].set_title('True vs Fit σ_los')
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Faktor-Ratio vs Radius
    axes[0,1].semilogx(r_proj, factor_ratio, 'o', alpha=0.7, markersize=4)
    axes[0,1].axhline(1.0, color='red', linestyle='--', label='Perfect agreement')
    axes[0,1].axhline(bias_metrics['factor_median'], color='green', linestyle='-', 
                     label=f'Median: {bias_metrics["factor_median"]:.3f}')
    axes[0,1].fill_between([np.min(r_proj), np.max(r_proj)], 
                          bias_metrics['factor_median'] - bias_metrics['factor_iqr']/2,
                          bias_metrics['factor_median'] + bias_metrics['factor_iqr']/2, 
                          alpha=0.2, color='green', label='IQR')
    axes[0,1].set_xlabel('r [kpc]')
    axes[0,1].set_ylabel('σ_fit / σ_true')
    axes[0,1].set_title('Multiplicative Bias vs Radius')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: Differenz vs Radius
    axes[0,2].semilogx(r_proj, diff_sigma, 'o', alpha=0.7, markersize=4)
    axes[0,2].axhline(0.0, color='red', linestyle='--', label='Perfect agreement')
    axes[0,2].axhline(bias_metrics['diff_median'], color='green', linestyle='-',
                     label=f'Median: {bias_metrics["diff_median"]:.3f}')
    axes[0,2].set_xlabel('r [kpc]')
    axes[0,2].set_ylabel('σ_fit - σ_true [km/s]')
    axes[0,2].set_title('Additive Bias vs Radius')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # Plot 4: Radiale Bias-Profile (Drittel-Analyse)
    thirds = ['Inner', 'Middle', 'Outer']
    factor_thirds = [bias_metrics['factor_inner_third'], bias_metrics['factor_middle_third'], bias_metrics['factor_outer_third']]
    diff_thirds = [bias_metrics['diff_inner_third'], bias_metrics['diff_middle_third'], bias_metrics['diff_outer_third']]
    
    x_pos = np.arange(len(thirds))
    axes[1,0].bar(x_pos - 0.2, np.array(factor_thirds) - 1.0, 0.4, label='Multiplicative bias', alpha=0.7)
    axes[1,0].bar(x_pos + 0.2, diff_thirds, 0.4, label='Additive bias [km/s]', alpha=0.7)
    axes[1,0].set_xticks(x_pos)
    axes[1,0].set_xticklabels(thirds)
    axes[1,0].axhline(0, color='black', linestyle='--', alpha=0.7)
    axes[1,0].set_ylabel('Bias')
    axes[1,0].set_title('Radial Dependence of Bias')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Plot 5: Residual-Analyse  
    axes[1,1].hist(residuals, bins=min(20, len(residuals)//3), alpha=0.7, density=True, label='Residuals')
    x_norm = np.linspace(-3, 3, 100)
    y_norm = stats.norm.pdf(x_norm, 0, 1)
    axes[1,1].plot(x_norm, y_norm, 'r--', label='Standard Normal')
    axes[1,1].set_xlabel('Normalized Residuals (v_los / σ_fit)')
    axes[1,1].set_ylabel('Density')
    axes[1,1].set_title('Residual Distribution')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # Plot 6: QQ-Plot für Normalität
    sorted_residuals = np.sort(residuals)
    n = len(sorted_residuals)
    theoretical_quantiles = stats.norm.ppf(np.arange(1, n+1) / (n+1))
    axes[1,2].plot(theoretical_quantiles, sorted_residuals, 'o', alpha=0.7, markersize=3)
    axes[1,2].plot([-3, 3], [-3, 3], 'r--', label='Perfect Normal')
    axes[1,2].set_xlabel('Theoretical Quantiles')
    axes[1,2].set_ylabel('Sample Quantiles')
    axes[1,2].set_title('Q-Q Plot (Normality Check)')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    plt.suptitle(f'Enhanced Diagnostic Analysis: N={sample_size}, Realization={realization}', fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    filename = f'enhanced_diagnostics/enhanced_sample{sample_size}_real{realization}.png'
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

# AUTOMATISIERTE BIAS-TREND ANALYSE
# =================================

def analyze_bias_trends_automatically():
    """
    Führt automatische Analyse der Bias-Trends durch, nachdem alle Fits abgeschlossen sind
    """
    print("\\n🔍 STARTE AUTOMATISCHE BIAS-TREND-ANALYSE...")
    
    # Lade die erweiterten Daten
    try:
        df = pd.read_csv(CSV_FILE)
        print(f"✅ {len(df)} Einträge geladen")
    except:
        print("❌ Konnte CSV-Datei nicht laden")
        return
    
    # Entferne fehlgeschlagene Fits
    df_clean = df.dropna(subset=['mean_factor', 'rho0_fit', 'rs_fit', 'gamma_fit'])
    n_successful = len(df_clean)
    n_total = len(df)
    
    print(f"📊 {n_successful}/{n_total} erfolgreiche Fits ({100*n_successful/n_total:.1f}%)")
    
    # Gruppiere nach Sample-Größe
    sample_sizes = sorted(df_clean['sample_size'].unique())
    
    print("\\n📈 BIAS-TRENDS PRO SAMPLE-GRÖSSE:")
    
    bias_summary = []
    
    for size in sample_sizes:
        subset = df_clean[df_clean['sample_size'] == size]
        n_fits = len(subset)
        
        if n_fits < 3:
            print(f"⚠️  N={size}: Nur {n_fits} Fits - überspringe")
            continue
        
        # Sigma-los Bias-Analyse
        factor_mean = subset['mean_factor'].mean()
        factor_std = subset['std_factor'].mean()  # Mittlere Streuung
        diff_mean = subset['mean_diff'].mean()
        diff_std = subset['std_diff'].mean()
        
        # Parameter Bias
        if 'rho0_relative_bias' in subset.columns:
            rho0_bias = subset['rho0_relative_bias'].mean() * 100  # Prozent
            rs_bias = subset['rs_relative_bias'].mean() * 100
            gamma_bias = subset['gamma_relative_bias'].mean() * 100
        else:
            # Fallback Berechnung
            rho0_bias = ((subset['rho0_fit'].mean() - 6.4e7) / 6.4e7) * 100
            rs_bias = ((subset['rs_fit'].mean() - 1.0) / 1.0) * 100  
            gamma_bias = ((subset['gamma_fit'].mean() - 1.0) / 1.0) * 100
        
        # Radiale Trends (falls verfügbar)
        if 'factor_inner_third' in subset.columns:
            radial_gradient = (subset['factor_outer_third'].mean() - subset['factor_inner_third'].mean())
        else:
            radial_gradient = np.nan
        
        # Fit-Qualität
        if 'likelihood_ratio' in subset.columns:
            avg_ll_ratio = subset['likelihood_ratio'].mean()
            avg_runtime = subset['fit_runtime_seconds'].mean()
        else:
            avg_ll_ratio = subset['ll_fit'].mean() / subset['ll_true'].mean()
            avg_runtime = np.nan
        
        print(f"\\n  📏 N = {size} ({n_fits} Fits):")
        print(f"    σ_los Multiplikativer Bias: {(factor_mean-1)*100:+.2f}%")
        print(f"    σ_los Additiver Bias: {diff_mean:+.3f} km/s")
        print(f"    ρ₀ Bias: {rho0_bias:+.1f}%")
        print(f"    r_s Bias: {rs_bias:+.1f}%")
        print(f"    γ Bias: {gamma_bias:+.1f}%")
        print(f"    Likelihood Ratio: {avg_ll_ratio:.3f}")
        
        if not np.isnan(radial_gradient):
            print(f"    Radialer Gradient: {radial_gradient:+.4f}")
        if not np.isnan(avg_runtime):
            print(f"    Ø Laufzeit: {avg_runtime:.1f}s")
        
        # Sammle für Scaling-Analyse
        bias_summary.append({
            'sample_size': size,
            'n_fits': n_fits,
            'factor_bias': (factor_mean-1)*100,
            'diff_bias': diff_mean,
            'rho0_bias': rho0_bias,
            'rs_bias': rs_bias,
            'gamma_bias': gamma_bias,
            'll_ratio': avg_ll_ratio,
            'radial_gradient': radial_gradient
        })
    
    # Scaling-Analyse
    if len(bias_summary) >= 3:
        print("\\n🔬 SCALING-GESETZE:")
        
        summary_df = pd.DataFrame(bias_summary)
        
        # Fit power-laws für verschiedene Bias-Arten
        try:
            # Sigma multiplicative bias vs N
            def power_law(N, a, b):
                return a * N**b
            
            N_vals = summary_df['sample_size'].values
            factor_bias_vals = np.abs(summary_df['factor_bias'].values)
            
            from scipy.optimize import curve_fit
            popt_factor, _ = curve_fit(power_law, N_vals, factor_bias_vals)
            print(f"  Multiplikativer σ-Bias ∝ N^{popt_factor[1]:.3f}")
            
            # Parameter bias scaling
            for param in ['rho0_bias', 'rs_bias', 'gamma_bias']:
                param_vals = np.abs(summary_df[param].values)
                if np.all(np.isfinite(param_vals)) and np.any(param_vals > 0.1):
                    popt_param, _ = curve_fit(power_law, N_vals, param_vals)
                    print(f"  {param.replace('_bias', '')} Bias ∝ N^{popt_param[1]:.3f}")
            
        except Exception as e:
            print(f"  ⚠️ Scaling-Fit fehlgeschlagen: {e}")
    
    # Speichere Zusammenfassung
    summary_df = pd.DataFrame(bias_summary)
    summary_df.to_csv('bias_trends_summary.csv', index=False)
    print("\\n💾 Bias-Trend-Analyse gespeichert in: bias_trends_summary.csv")
    
    return summary_df

# INTEGRATION IN DEN HAUPTCODE
# ============================

def main_enhanced():
    """
    Modifizierte Hauptfunktion mit automatischer Bias-Analyse
    """
    
    # Führe die ursprünglichen Fits durch
    plot_profiles_all_sizes()  # Ihre bestehende Funktion
    
    # Danach: Automatische Bias-Analyse
    bias_summary = analyze_bias_trends_automatically()
    
    if bias_summary is not None:
        # Erstelle zusätzliche Plots
        create_bias_scaling_plots(bias_summary)
    
    print("\\n✅ ENHANCED ANALYSE ABGESCHLOSSEN")
    print("Siehe Dateien:")
    print("- diagnostic_statistics.csv (erweitert)")
    print("- bias_trends_summary.csv")
    print("- enhanced_diagnostics/ (Ordner mit detaillierten Plots)")
    print("- bias_scaling_plots.png")

def create_bias_scaling_plots(summary_df):
    """
    Erstellt Plots für Bias-Scaling-Gesetze
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    N_vals = summary_df['sample_size'].values
    
    # Plot 1: Multiplikativer Bias
    axes[0,0].loglog(N_vals, np.abs(summary_df['factor_bias']), 'o-', markersize=8, linewidth=2)
    axes[0,0].set_xlabel('Sample Size N')
    axes[0,0].set_ylabel('|Multiplicative σ Bias| [%]')
    axes[0,0].set_title('Multiplicative Bias Scaling')
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Additiver Bias
    axes[0,1].loglog(N_vals, np.abs(summary_df['diff_bias']), 'o-', markersize=8, linewidth=2, color='orange')
    axes[0,1].set_xlabel('Sample Size N')
    axes[0,1].set_ylabel('|Additive σ Bias| [km/s]')
    axes[0,1].set_title('Additive Bias Scaling')
    axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: Parameter Bias
    for param, color in zip(['rho0_bias', 'rs_bias', 'gamma_bias'], ['red', 'green', 'blue']):
        param_vals = np.abs(summary_df[param])
        valid_mask = np.isfinite(param_vals) & (param_vals > 0.01)  # Nur sinnvolle Werte
        if np.any(valid_mask):
            axes[1,0].loglog(N_vals[valid_mask], param_vals[valid_mask], 
                           'o-', label=param.replace('_bias', ''), color=color, markersize=6, linewidth=1.5)
    
    axes[1,0].set_xlabel('Sample Size N')
    axes[1,0].set_ylabel('|Parameter Bias| [%]')
    axes[1,0].set_title('Parameter Bias Scaling')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Plot 4: Likelihood Ratio
    axes[1,1].semilogx(N_vals, summary_df['ll_ratio'], 'o-', markersize=8, linewidth=2, color='purple')
    axes[1,1].axhline(1.0, color='black', linestyle='--', label='Perfect Fit')
    axes[1,1].set_xlabel('Sample Size N')
    axes[1,1].set_ylabel('Likelihood Ratio (Fit/True)')
    axes[1,1].set_title('Fit Quality vs Sample Size')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.suptitle('Systematic Bias Scaling Laws', fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('bias_scaling_plots.png', dpi=150, bbox_inches='tight')
    plt.show()

# ============================================================================
# VERWENDUNG: Ersetzen Sie in Ihrem Code die fit_mock_sample Funktion durch
# fit_mock_sample_enhanced und fügen Sie am Ende main_enhanced() hinzu
# ============================================================================