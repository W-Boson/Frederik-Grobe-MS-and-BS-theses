# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 17:58:25 2025

@author: micro
"""

# =============================================================================
# VOLLSTÄNDIGE BIAS-ANALYSE UND KORREKTUR-PLOTS
# Analysiert ALLE Größen: Parameter, sigma_los, DM-Dichte + Bias-korrigierte Plots
# =============================================================================


def comprehensive_bias_analysis_and_plots(sample_size):
    # Lade Daten für diese Sample-Size
    try:
        df = pd.read_csv(CSV_FILE)
        subset = df[(df['sample_size'] == sample_size) & df['mean_factor'].notna()]
    except Exception as e:
        logger.info(f"❌ Fehler beim Laden: {e}")
        return None
    
    # Wahre Parameter
    TRUE_RHO0 = rho_0_glob
    TRUE_RS = r_s_glob 
    TRUE_GAMMA = gamma_glob
    r_pl = r_p_glob

    
    # =========================
    # 1. PARAMETER BIAS-ANALYSE
    # =========================
    
    param_results = {}
    param_data = [
        ('rho0_fit', TRUE_RHO0, 'ρ₀', 'M☉/kpc³'),
        ('rs_fit', TRUE_RS, 'r_s', 'kpc'),
        ('gamma_fit', TRUE_GAMMA, 'γ', '')
    ]
    
    for param_col, true_val, label, unit in param_data:
        if param_col not in subset.columns:
            continue
            
        fitted_vals = subset[param_col].values
        
        
        if len(fitted_vals) < 3:
            continue
        
        # Statistiken
        fitted_mean = np.mean(fitted_vals)
        fitted_std = np.std(fitted_vals)
        abs_bias = fitted_mean - true_val
        rel_bias = (fitted_mean - true_val) / true_val
        
        # Lineare Beziehung: fitted = a * true + b
        linear_slope = fitted_mean / true_val  # Da true_val konstant
        linear_intercept = fitted_mean - linear_slope * true_val
        
        # Signifikanz
        t_stat, p_val = stats.ttest_1samp(fitted_vals, true_val)
        
        # Korrektur-Faktoren
        mult_correction = true_val / fitted_mean
        add_correction = true_val - fitted_mean
        
        logger.info(f"  {label} ({unit}):")
        logger.info(f"    Wahr: {true_val:.3e}, Fit: {fitted_mean:.3e} ± {fitted_std:.3e}")
        logger.info(f"    Linearer Fehler: {label}_fit = {linear_slope:.4f} × {label}_true + {linear_intercept:.3e}")
        logger.info(f"    Absoluter Bias: {abs_bias:+.3e}")
        logger.info(f"    Relativer Bias: {rel_bias*100:+.2f}%")
        logger.info(f"    Signifikanz: t={t_stat:.3f}, p={p_val:.6f}")
        logger.info(f"    Korrektur: {label}_corrected = {mult_correction:.4f} × {label}_fit + {add_correction:.3e}")
        
        param_results[param_col] = {
            'true_val': true_val,
            'fitted_mean': fitted_mean,
            'fitted_std': fitted_std,
            'linear_slope': linear_slope,
            'linear_intercept': linear_intercept,
            'mult_correction': mult_correction,
            'add_correction': add_correction,
            'rel_bias': rel_bias
        }
    
    # =========================
    # 2. SIGMA_LOS BIAS-ANALYSE
    # =========================
    
    r_grid = np.logspace(-2, 0.5, 50)
    
    # CSV-Daten laden
    df = pd.read_csv(CSV_FILE)
    subset = df[(df['sample_size'] == sample_size) & 
                df['rho0_fit'].notna() & 
                df['rs_fit'].notna() & 
                df['gamma_fit'].notna()]
    
    if len(subset) == 0:
        logger.info("Keine erfolgreichen Fits gefunden.")
        return None
    
    # Wahre Parameter
    rho0_true = rho_0_glob
    rs_true = r_s_glob
    gamma_true = gamma_glob
    beta_true = beta_glob
    r_pl_true = r_p_glob
    
    # Wahres Sigma-Profil
    sigma_true = sigma_los_vectorized_anisotropic(r_proj, rho0_true, rs_true, gamma_true, r_pl_true, beta_true)
    
    # Arrays für alle Fit-Profile sammeln
    all_sigma_true = []
    all_sigma_fit = []
    
    for idx, row in subset.iterrows():
        rho0_fit = row['rho0_fit']
        rs_fit = row['rs_fit'] 
        gamma_fit = row['gamma_fit']
        
        sigma_fit = sigma_los_vectorized_anisotropic(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl, beta)
        
        # Für jeden Radius-Punkt sammeln
        all_sigma_true.extend(sigma_true)
        all_sigma_fit.extend(sigma_fit)
    
    # Lineare Regression: sigma_fit = a * sigma_true + b
    all_sigma_true = np.array(all_sigma_true)
    all_sigma_fit = np.array(all_sigma_fit)
    
    # Methode 1: scipy.stats.linregress (einfachste)
    slope, intercept, r_value, p_value, std_err = stats.linregress(all_sigma_true, all_sigma_fit)
    
    # Methode 2: numpy.polyfit (Alternative)
    # coeffs = np.polyfit(all_sigma_true, all_sigma_fit, 1)
    # slope, intercept = coeffs
    
    # Statistiken
    r_squared = r_value**2
    
    logger.info(f"Lineare Bias-Korrektur für Sample-Size {sample_size}:")
    logger.info(f"sigma_fit = {slope:.4f} * sigma_true + {intercept:.3e}")
    logger.info(f"R² = {r_squared:.4f}, p-Wert = {p_value:.2e}")
    logger.info(f"Standardfehler der Steigung = {std_err:.4f}")
    
    # Bias-korrigierte Version: sigma_corrected = (sigma_fit - b) / a
    def apply_bias_correction(sigma_fit_values):
        return (sigma_fit_values - intercept) / slope
    
    bias_results={
        'slope': slope,
        'intercept': intercept, 
        'r_squared': r_squared,
        'p_value': p_value,
        'std_err': std_err,
        'correction_function': apply_bias_correction}

    os.makedirs("bias_analysis", exist_ok=True)

    r_grid = np.logspace(-2, 0.5, 50)
    
    all_sigma_true = []
    all_sigma_fit = []
    
    for idx, row in subset.iterrows():
        sigma_fit = sigma_los_vectorized(r_grid, row['rho0_fit'], row['rs_fit'], row['gamma_fit'], r_pl)
        all_sigma_true.extend(sigma_true)
        all_sigma_fit.extend(sigma_fit)
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot mit Regression
    ax1.scatter(all_sigma_true, all_sigma_fit, alpha=0.6, s=1)
    
    # Regressionslinie
    x_line = np.linspace(min(all_sigma_true), max(all_sigma_true), 100)
    y_line = bias_results['slope'] * x_line + bias_results['intercept']
    ax1.plot(x_line, y_line, 'r-', linewidth=2, 
             label=f'Fit: y = {bias_results["slope"]:.3f}x + {bias_results["intercept"]:.2e}')
    
    # Ideale 1:1 Linie
    ax1.plot(x_line, x_line, 'k--', alpha=0.7, label='Ideal (1:1)')
    
    ax1.set_xlabel('σ_true [km/s]')
    ax1.set_ylabel('σ_fit [km/s]') 
    ax1.set_title(f'Linear Bias Analysis (N={len(subset)})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuen-Plot
    residuals = np.array(all_sigma_fit) - (bias_results['slope'] * np.array(all_sigma_true) + bias_results['intercept'])
    ax2.scatter(all_sigma_true, residuals, alpha=0.6, s=1)
    ax2.axhline(0, color='red', linestyle='--')
    ax2.set_xlabel('σ_true [km/s]')
    ax2.set_ylabel('Residuals [km/s]')
    ax2.set_title('Residuals')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join("bias_analysis", f"linear_bias_analysis_{sample_size}.png"), dpi=150)
    plt.close()
    
    # =========================
    # 3. DM-DICHTE BIAS-ANALYSE
    # =========================
    
    logger.info("📊 DM-DICHTE BIAS-ANALYSE:")
    logger.info("-" * 25)
    
    # Berechne DM-Dichte-Profile für repräsentativen Radius-Bereich
    r_test = np.logspace(-2, 1, 20)  # 0.01 bis 10 kpc
    
    # Wahre DM-Dichte
    rho_true = gnfw_density_vectorized(r_test, TRUE_RHO0, TRUE_RS, TRUE_GAMMA)
    
    # Mittlere gefittete Parameter für DM-Dichte
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        rho0_fit_mean = param_results['rho0_fit']['fitted_mean']
        rs_fit_mean = param_results['rs_fit']['fitted_mean']  
        gamma_fit_mean = param_results['gamma_fit']['fitted_mean']
        
        # Gefittete DM-Dichte
        rho_fit_profile = gnfw_density_vectorized(r_test, rho0_fit_mean, rs_fit_mean, gamma_fit_mean)
        
        # Bias-korrigierte DM-Dichte
        rho0_corrected = rho0_fit_mean * param_results['rho0_fit']['mult_correction']
        rs_corrected = rs_fit_mean * param_results['rs_fit']['mult_correction']  
        gamma_corrected = gamma_fit_mean * param_results['gamma_fit']['mult_correction']
        
        rho_corrected_profile = gnfw_density_vectorized(r_test, rho0_corrected, rs_corrected, gamma_corrected)
        
        # DM-Dichte Bias-Statistiken
        rho_rel_diff = (rho_fit_profile - rho_true) / rho_true
        rho_mean_bias = np.mean(rho_rel_diff) * 100
        rho_std_bias = np.std(rho_rel_diff) * 100
        
        logger.info(f"  Mittlerer relativer Bias: {rho_mean_bias:+.2f}% ± {rho_std_bias:.2f}%")
        logger.info(f"  Bias-Range: {np.min(rho_rel_diff)*100:+.1f}% bis {np.max(rho_rel_diff)*100:+.1f}%")
        
        density_results = {
            'r_test': r_test,
            'rho_true': rho_true,
            'rho_fit': rho_fit_profile,
            'rho_corrected': rho_corrected_profile,
            'mean_bias_percent': rho_mean_bias
        }
    else:
        logger.info("  ⚠️  Nicht genügend Parameter-Daten für DM-Dichte-Analyse")
        density_results = None
    
    # =========================
    # 4. ERSTELLE KORREKTUR-PLOTS
    # =========================
    
    r_grid = np.logspace(-2, 0.5, 50)
    r_density = np.logspace(-2, 1, 20)
    
    # Wahre Profile
    
    logger.info(f"Erstelle {len(subset)} individuelle Fit-Plots...")
    
    for idx, row in subset.iterrows():
        # Fit-Profile
        sigma_fit = sigma_los_vectorized(r_grid, row['rho0_fit'], row['rs_fit'], row['gamma_fit'], r_pl)
        rho_fit = gnfw_density_vectorized(r_density, row['rho0_fit'], row['rs_fit'], row['gamma_fit'])
        
        # Linear bias-korrigierte Profile
        sigma_corrected = bias_results['correction_function'](sigma_fit)
        # Für Dichte: analoge Korrektur (falls gewünscht, separate Analyse nötig)
        
        # Plot erstellen
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Sigma_los
        ax1.loglog(r_grid, sigma_true, 'k-', linewidth=2, label='True')
        ax1.loglog(r_grid, sigma_fit, 'r--', linewidth=2, label='Fit')
        ax1.loglog(r_grid, sigma_corrected, 'g-', linewidth=2, label='Linear Bias-korrigiert')
        ax1.set_xlabel('Radius [kpc]')
        ax1.set_ylabel('σ_los [km/s]')
        ax1.set_title(f'σ_los - Realization {int(row["realization"])}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # DM-Dichte
        ax2.loglog(r_density, rho_true, 'k-', linewidth=2, label='True')
        ax2.loglog(r_density, rho_fit, 'r--', linewidth=2, label='Fit')
        ax2.set_xlabel('Radius [kpc]')
        ax2.set_ylabel('ρ [M☉/kpc³]')
        ax2.set_title(f'DM-Dichte - Realization {int(row["realization"])}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = f"profile_fit_{sample_size}_{int(row['realization']):03d}.png"
        plt.savefig(os.path.join("bias_analysis", filename), dpi=150, bbox_inches='tight')
        plt.close()
        
    logger.info("Plots gespeichert in: bias_analysis")
    
    return {
        'sample_size': sample_size,
        'n_fits': len(subset),
        'parameters': param_results,
        'sigma': bias_results,
        'density': density_results
    }

def gnfw_density_vectorized(r, rho_0, r_s, gamma):
    """
    Berechnet gNFW Dichte-Profil (vektorisiert)
    """
    x = r / r_s
    return rho_0 / (x**gamma * (1 + x)**(3 - gamma))


def create_bias_correction_plots(sample_size, param_results, sigma_results, density_results, r_pl):
    
    fig = plt.figure(figsize=(20, 15))
    
    # =========================
    # Plot 1: Parameter Bias (2x2 Grid oben links)
    # =========================
    
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # Parameter Bias Balkendiagramm
    ax1 = fig.add_subplot(gs[0, 0])
    
    param_names = []
    rel_biases = []
    colors = ['red', 'green', 'blue']
    
    for i, (param_col, data) in enumerate(param_results.items()):
        param_name = param_col.replace('_fit', '')
        param_names.append(param_name)
        rel_biases.append(data['rel_bias'] * 100)
    
    bars = ax1.bar(param_names, rel_biases, color=colors[:len(param_names)], alpha=0.7)
    ax1.axhline(0, color='black', linestyle='--', alpha=0.7)
    ax1.set_ylabel('Relativer Bias [%]')
    ax1.set_title(f'Parameter Bias (N={sample_size})')
    ax1.grid(True, alpha=0.3)
    
    # Werte auf Balken anzeigen
    for bar, bias in zip(bars, rel_biases):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + np.sign(height)*0.5,
                f'{bias:+.1f}%', ha='center', va='bottom' if height > 0 else 'top')
    
    # =========================
    # Plot 2: Sigma_los Profile
    # =========================
    
    ax2 = fig.add_subplot(gs[0, 1:3])
    
    # Erstelle Radius-Grid für Sigma-Profile
    r_sigma = np.logspace(-2, 0.5, 50)  # 0.01 bis ~3 kpc
    
    # Wahre Parameter für Sigma-Berechnung
    TRUE_RHO0 = rho_0_glob
    TRUE_RS = r_s_glob
    TRUE_GAMMA = gamma_glob
    
    # Berechne Sigma-Profile
    sigma_true = sigma_los_vectorized(r_sigma, TRUE_RHO0, TRUE_RS, TRUE_GAMMA, r_pl)
    
    # Gefittete Parameter (Mittelwerte)
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        rho0_fit = param_results['rho0_fit']['fitted_mean']
        rs_fit = param_results['rs_fit']['fitted_mean']
        gamma_fit = param_results['gamma_fit']['fitted_mean']
        
        sigma_fit = sigma_los_vectorized(r_sigma, rho0_fit, rs_fit, gamma_fit, r_pl)
        
        # Bias-korrigierte Parameter
        rho0_corrected = rho0_fit * param_results['rho0_fit']['mult_correction']
        rs_corrected = rs_fit * param_results['rs_fit']['mult_correction']
        gamma_corrected = gamma_fit * param_results['gamma_fit']['mult_correction']
        
        sigma_param_corrected = sigma_los_vectorized(r_sigma, rho0_corrected, rs_corrected, gamma_corrected, r_pl)
        
        # Sigma-direkt-korrigiert
        sigma_direct_corrected = sigma_fit * sigma_results['mult_correction'] + sigma_results['add_correction']
        
        # Plots
        ax2.loglog(r_sigma, sigma_true, 'k-', linewidth=3, label='True Profile', alpha=0.8)
        ax2.loglog(r_sigma, sigma_fit, 'r--', linewidth=2, label=f'Fit Profile (Bias: {sigma_results["mult_bias_percent"]:+.1f}%)')
        ax2.loglog(r_sigma, sigma_param_corrected, 'g:', linewidth=2, label='Parameter-corrected')
        ax2.loglog(r_sigma, sigma_direct_corrected, 'b:', linewidth=2, label='σ-direct-corrected')
        
    else:
        # Nur wahres Profil falls Parameter fehlen
        ax2.loglog(r_sigma, sigma_true, 'k-', linewidth=3, label='True Profile')
        ax2.text(0.5, 0.5, 'Parameter fehlen\\nfür Fit-Profile', 
                transform=ax2.transAxes, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    ax2.set_xlabel('Projected Radius r [kpc]')
    ax2.set_ylabel('σ_los [km/s]')
    ax2.set_title(f'σ_los Profile Comparison (N={sample_size})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # =========================
    # Plot 3: DM-Dichte Profile
    # =========================
    
    ax3 = fig.add_subplot(gs[0, 3])
    
    if density_results is not None:
        r_test = density_results['r_test']
        rho_true = density_results['rho_true']
        rho_fit = density_results['rho_fit'] 
        rho_corrected = density_results['rho_corrected']
        
        ax3.loglog(r_test, rho_true, 'k-', linewidth=3, label='True Density', alpha=0.8)
        ax3.loglog(r_test, rho_fit, 'r--', linewidth=2, 
                  label=f'Fit Density (Bias: {density_results["mean_bias_percent"]:+.1f}%)')
        ax3.loglog(r_test, rho_corrected, 'g:', linewidth=2, label='Bias-corrected')
        
        ax3.set_xlabel('Radius r [kpc]')
        ax3.set_ylabel('ρ(r) [M☉/kpc³]')
        ax3.set_title('DM Density Profile')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'DM-Dichte\\nAnalyse nicht\\nmöglich', 
                transform=ax3.transAxes, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        ax3.set_title('DM Density (N/A)')
    
    # =========================
    # Plot 4: Bias-Trends (untere Reihe)
    # =========================
    
    # Sigma Bias vs Radius
    ax4 = fig.add_subplot(gs[1, :2])
    
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        factor_ratio = sigma_fit / sigma_true
        diff_ratio = sigma_fit - sigma_true
        
        ax4.semilogx(r_sigma, factor_ratio, 'o-', markersize=3, alpha=0.7, label='σ_fit / σ_true')
        ax4.axhline(1.0, color='black', linestyle='--', alpha=0.7, label='Perfect (1.0)')
        ax4.axhline(sigma_results['factor_mean'], color='red', linestyle=':', 
                   label=f'Mean: {sigma_results["factor_mean"]:.3f}')
        
        ax4_twin = ax4.twinx()
        ax4_twin.semilogx(r_sigma, diff_ratio, 's-', markersize=3, alpha=0.7, color='orange', label='σ_fit - σ_true')
        ax4_twin.axhline(0.0, color='gray', linestyle='--', alpha=0.7)
        ax4_twin.axhline(sigma_results['diff_mean'], color='orange', linestyle=':', 
                        label=f'Mean: {sigma_results["diff_mean"]:.2f}')
        
        ax4.set_xlabel('Radius r [kpc]')
        ax4.set_ylabel('Multiplicative Bias', color='blue')
        ax4_twin.set_ylabel('Additive Bias [km/s]', color='orange')
        ax4.set_title('Sigma Bias vs Radius')
        ax4.legend(loc='upper left')
        ax4_twin.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)
    
    # DM-Dichte Bias vs Radius  
    ax5 = fig.add_subplot(gs[1, 2:])
    
    if density_results is not None:
        rho_rel_diff = (rho_fit - rho_true) / rho_true * 100
        
        ax5.semilogx(r_test, rho_rel_diff, 'o-', markersize=4, color='purple', alpha=0.7)
        ax5.axhline(0, color='black', linestyle='--', alpha=0.7)
        ax5.axhline(density_results['mean_bias_percent'], color='red', linestyle=':', 
                   label=f'Mean: {density_results["mean_bias_percent"]:+.1f}%')
        
        ax5.set_xlabel('Radius r [kpc]')
        ax5.set_ylabel('Density Relative Bias [%]')
        ax5.set_title('DM Density Bias vs Radius')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # =========================
    # Plot 5: Korrektur-Zusammenfassung (Textbox)
    # =========================
    
    ax6 = fig.add_subplot(gs[2, :])
    ax6.axis('off')
    
    # Erstelle Zusammenfassungstext
    correction_text = f"""BIAS-KORREKTUR-ZUSAMMENFASSUNG für N = {sample_size}

📊 PARAMETER-KORREKTUREN:"""
    
    for param_col, data in param_results.items():
        param_name = param_col.replace('_fit', '')
        correction_text += f"\\n   {param_name}_c = {data['mult_correction']:.4f} × {param_name}_fit"
        if abs(data['add_correction']) > 1e-10:
            correction_text += f" + {data['add_correction']:.3e}"
    
    correction_text += f"""

📊 SIGMA_LOS-KORREKTUREN:
   σ_cor = {sigma_results['mult_correction']:.4f} × σ_fit + {sigma_results['add_correction']:.3f}
   Multiplikativer Bias: {sigma_results['mult_bias_percent']:+.2f}%

"""
    
    ax6.text(0.05, 0.95, correction_text, transform=ax6.transAxes, 
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    # Speichere Plot
    plt.suptitle(f'Comprehensive Bias Analysis and Correction - Sample Size N = {sample_size}', 
                fontsize=16, y=0.98)
    
    filename = f'bias_analysis_N{sample_size}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f"✅ Plot gespeichert: {filename}")

# =========================
# HAUPT-ANALYSE-FUNKTION
# =========================

def run_comprehensive_bias_analysis(sample_sizes_to_analyze=None):
    """
    Führt vollständige Bias-Analyse für gewünschte Sample-Sizes durch
    """
    
    if sample_sizes_to_analyze is None:
        # Automatisch alle verfügbaren Sample-Sizes aus CSV
        try:
            df = pd.read_csv(CSV_FILE)
            sample_sizes_to_analyze = sorted(df['sample_size'].unique())
            logger.info(f"Analysiere alle verfügbaren Sample-Sizes: {sample_sizes_to_analyze}")
        except:
            logger.info("❌ CSV-Datei nicht gefunden! Verwende Default-Sizes.")
            sample_sizes_to_analyze = [20, 100, 1000,10000]
    
    logger.info("\\n STARTE VOLLSTÄNDIGE BIAS-ANALYSE")
    logger.info("=" * 50)
    
    all_results = []
    
    for sample_size in sample_sizes_to_analyze:
        results = comprehensive_bias_analysis_and_plots(sample_size)
        if results:
            all_results.append(results)
    
    logger.info("\\n✅ VOLLSTÄNDIGE BIAS-ANALYSE ABGESCHLOSSEN")
    logger.info("=" * 50)
    logger.info("Generierte Dateien:")
    for size in sample_sizes_to_analyze:
        logger.info(f"  - bias_analysis_N{size}.png")
    
    return all_results 

   
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
# =============================================================================
# VOLLSTÄNDIGE BIAS-ANALYSE UND KORREKTUR-PLOTS
# Analysiert ALLE Größen: Parameter, sigma_los, DM-Dichte + Bias-korrigierte Plots
# =============================================================================


def comprehensive_bias_analysis_and_plots(sample_size):
    # Lade Daten für diese Sample-Size
    try:
        df = pd.read_csv(CSV_FILE)
        subset = df[(df['sample_size'] == sample_size) & df['mean_factor'].notna()]
    except Exception as e:
        logger.info(f"Fehler beim Laden: {e}")
        return None
    
    # Wahre Parameter
    TRUE_RHO0 = rho_0_glob
    TRUE_RS = r_s_glob 
    TRUE_GAMMA = gamma_glob
    r_pl = r_p_glob

    
    # =========================
    # 1. PARAMETER BIAS-ANALYSE
    # =========================
    
    param_results = {}
    param_data = [
        ('rho0_fit', TRUE_RHO0, 'ρ₀', 'M☉/kpc³'),
        ('rs_fit', TRUE_RS, 'r_s', 'kpc'),
        ('gamma_fit', TRUE_GAMMA, 'γ', '')
    ]
    
    for param_col, true_val, label, unit in param_data:
        if param_col not in subset.columns:
            continue
            
        fitted_vals = subset[param_col].values
        
        
        if len(fitted_vals) < 3:
            continue
        
        # Statistiken
        fitted_mean = np.mean(fitted_vals)
        fitted_std = np.std(fitted_vals)
        abs_bias = fitted_mean - true_val
        rel_bias = (fitted_mean - true_val) / true_val
        
        # Lineare Beziehung: fitted = a * true + b
        linear_slope = fitted_mean / true_val  # Da true_val konstant
        linear_intercept = fitted_mean - linear_slope * true_val
        
        # Signifikanz
        t_stat, p_val = stats.ttest_1samp(fitted_vals, true_val)
        
        # Korrektur-Faktoren
        mult_correction = true_val / fitted_mean
        add_correction = true_val - fitted_mean
        
        logger.info(f"  {label} ({unit}):")
        logger.info(f"    Wahr: {true_val:.3e}, Fit: {fitted_mean:.3e} ± {fitted_std:.3e}")
        logger.info(f"    Linearer Fehler: {label}_fit = {linear_slope:.4f} × {label}_true + {linear_intercept:.3e}")
        logger.info(f"    Absoluter Bias: {abs_bias:+.3e}")
        logger.info(f"    Relativer Bias: {rel_bias*100:+.2f}%")
        logger.info(f"    Signifikanz: t={t_stat:.3f}, p={p_val:.6f}")
        logger.info(f"    Korrektur: {label}_corrected = {mult_correction:.4f} × {label}_fit + {add_correction:.3e}")
        
        param_results[param_col] = {
            'true_val': true_val,
            'fitted_mean': fitted_mean,
            'fitted_std': fitted_std,
            'linear_slope': linear_slope,
            'linear_intercept': linear_intercept,
            'mult_correction': mult_correction,
            'add_correction': add_correction,
            'rel_bias': rel_bias
        }
    
    # =========================
    # 2. SIGMA_LOS BIAS-ANALYSE
    # =========================
    
    r_grid = np.logspace(-2, 0.5, 50)
    
    # CSV-Daten laden
    df = pd.read_csv(CSV_FILE)
    subset = df[(df['sample_size'] == sample_size) & 
                df['rho0_fit'].notna() & 
                df['rs_fit'].notna() & 
                df['gamma_fit'].notna()]
    
    if len(subset) == 0:
        logger.info("Keine erfolgreichen Fits gefunden.")
        return None
    
    # Wahre Parameter
    rho0_true = rho_0_glob
    rs_true = r_s_glob
    gamma_true = gamma_glob
    
    # Wahres Sigma-Profil
    sigma_true = sigma_los_vectorized(r_grid, rho0_true, rs_true, gamma_true, r_pl)
    
    # Arrays für alle Fit-Profile sammeln
    all_sigma_true = []
    all_sigma_fit = []
    
    for idx, row in subset.iterrows():
        rho0_fit = row['rho0_fit']
        rs_fit = row['rs_fit'] 
        gamma_fit = row['gamma_fit']
        
        sigma_fit = sigma_los_vectorized(r_grid, rho0_fit, rs_fit, gamma_fit, r_pl)
        
        # Für jeden Radius-Punkt sammeln
        all_sigma_true.extend(sigma_true)
        all_sigma_fit.extend(sigma_fit)
    
    # Lineare Regression: sigma_fit = a * sigma_true + b
    all_sigma_true = np.array(all_sigma_true)
    all_sigma_fit = np.array(all_sigma_fit)
    
    # Methode 1: scipy.stats.linregress (einfachste)
    slope, intercept, r_value, p_value, std_err = stats.linregress(all_sigma_true, all_sigma_fit)
    
    # Methode 2: numpy.polyfit (Alternative)
    # coeffs = np.polyfit(all_sigma_true, all_sigma_fit, 1)
    # slope, intercept = coeffs
    
    # Statistiken
    r_squared = r_value**2
    
    logger.info(f"Lineare Bias-Korrektur für Sample-Size {sample_size}:")
    logger.info(f"sigma_fit = {slope:.4f} * sigma_true + {intercept:.3e}")
    logger.info(f"R² = {r_squared:.4f}, p-Wert = {p_value:.2e}")
    logger.info(f"Standardfehler der Steigung = {std_err:.4f}")
    
    # Bias-korrigierte Version: sigma_corrected = (sigma_fit - b) / a
    def apply_bias_correction(sigma_fit_values):
        return (sigma_fit_values - intercept) / slope
    
    bias_results={
        'slope': slope,
        'intercept': intercept, 
        'r_squared': r_squared,
        'p_value': p_value,
        'std_err': std_err,
        'correction_function': apply_bias_correction}

    os.makedirs("bias_analysis", exist_ok=True)

    r_grid = np.logspace(-2, 0.5, 50)
    
    all_sigma_true = []
    all_sigma_fit = []
    
    for idx, row in subset.iterrows():
        sigma_fit = sigma_los_vectorized(r_grid, row['rho0_fit'], row['rs_fit'], row['gamma_fit'], r_pl)
        all_sigma_true.extend(sigma_true)
        all_sigma_fit.extend(sigma_fit)
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot mit Regression
    ax1.scatter(all_sigma_true, all_sigma_fit, alpha=0.6, s=1)
    
    # Regressionslinie
    x_line = np.linspace(min(all_sigma_true), max(all_sigma_true), 100)
    y_line = bias_results['slope'] * x_line + bias_results['intercept']
    ax1.plot(x_line, y_line, 'r-', linewidth=2, 
             label=f'Fit: y = {bias_results["slope"]:.3f}x + {bias_results["intercept"]:.2e}')
    
    # Ideale 1:1 Linie
    ax1.plot(x_line, x_line, 'k--', alpha=0.7, label='Ideal (1:1)')
    
    ax1.set_xlabel('σ_true [km/s]')
    ax1.set_ylabel('σ_fit [km/s]') 
    ax1.set_title(f'Linear Bias Analysis (N={len(subset)})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuen-Plot
    residuals = np.array(all_sigma_fit) - (bias_results['slope'] * np.array(all_sigma_true) + bias_results['intercept'])
    ax2.scatter(all_sigma_true, residuals, alpha=0.6, s=1)
    ax2.axhline(0, color='red', linestyle='--')
    ax2.set_xlabel('σ_true [km/s]')
    ax2.set_ylabel('Residuals [km/s]')
    ax2.set_title('Residuals')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join("bias_analysis", f"linear_bias_analysis_{sample_size}.png"), dpi=150)
    plt.close()
    
    # =========================
    # 3. DM-DICHTE BIAS-ANALYSE
    # =========================
    
    logger.info(" DM-DICHTE BIAS-ANALYSE:")
    logger.info("-" * 25)
    
    # Berechne DM-Dichte-Profile für repräsentativen Radius-Bereich
    r_test = np.logspace(-2, 1, 20)  # 0.01 bis 10 kpc
    
    # Wahre DM-Dichte
    rho_true = gnfw_density_vectorized(r_test, TRUE_RHO0, TRUE_RS, TRUE_GAMMA)
    
    # Mittlere gefittete Parameter für DM-Dichte
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        rho0_fit_mean = param_results['rho0_fit']['fitted_mean']
        rs_fit_mean = param_results['rs_fit']['fitted_mean']  
        gamma_fit_mean = param_results['gamma_fit']['fitted_mean']
        
        # Gefittete DM-Dichte
        rho_fit_profile = gnfw_density_vectorized(r_test, rho0_fit_mean, rs_fit_mean, gamma_fit_mean)
        
        # Bias-korrigierte DM-Dichte
        rho0_corrected = rho0_fit_mean * param_results['rho0_fit']['mult_correction']
        rs_corrected = rs_fit_mean * param_results['rs_fit']['mult_correction']  
        gamma_corrected = gamma_fit_mean * param_results['gamma_fit']['mult_correction']
        
        rho_corrected_profile = gnfw_density_vectorized(r_test, rho0_corrected, rs_corrected, gamma_corrected)
        
        # DM-Dichte Bias-Statistiken
        rho_rel_diff = (rho_fit_profile - rho_true) / rho_true
        rho_mean_bias = np.mean(rho_rel_diff) * 100
        rho_std_bias = np.std(rho_rel_diff) * 100
        
        logger.info(f"  Mittlerer relativer Bias: {rho_mean_bias:+.2f}% ± {rho_std_bias:.2f}%")
        logger.info(f"  Bias-Range: {np.min(rho_rel_diff)*100:+.1f}% bis {np.max(rho_rel_diff)*100:+.1f}%")
        
        density_results = {
            'r_test': r_test,
            'rho_true': rho_true,
            'rho_fit': rho_fit_profile,
            'rho_corrected': rho_corrected_profile,
            'mean_bias_percent': rho_mean_bias
        }
    else:
        logger.info("  Nicht genügend Parameter-Daten für DM-Dichte-Analyse")
        density_results = None
    
    # =========================
    # 4. ERSTELLE KORREKTUR-PLOTS
    # =========================
    
    r_grid = np.logspace(-2, 0.5, 50)
    r_density = np.logspace(-2, 1, 20)
    
    # Wahre Profile
    
    logger.info(f"Erstelle {len(subset)} individuelle Fit-Plots...")
    
    for idx, row in subset.iterrows():
        # Fit-Profile
        sigma_fit = sigma_los_vectorized(r_grid, row['rho0_fit'], row['rs_fit'], row['gamma_fit'], r_pl)
        rho_fit = gnfw_density_vectorized(r_density, row['rho0_fit'], row['rs_fit'], row['gamma_fit'])
        
        # Linear bias-korrigierte Profile
        sigma_corrected = bias_results['correction_function'](sigma_fit)
        # Für Dichte: analoge Korrektur (falls gewünscht, separate Analyse nötig)
        
        # Plot erstellen
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Sigma_los
        ax1.loglog(r_grid, sigma_true, 'k-', linewidth=2, label='True')
        ax1.loglog(r_grid, sigma_fit, 'r--', linewidth=2, label='Fit')
        ax1.loglog(r_grid, sigma_corrected, 'g-', linewidth=2, label='Linear Bias-korrigiert')
        ax1.set_xlabel('Radius [kpc]')
        ax1.set_ylabel('σ_los [km/s]')
        ax1.set_title(f'σ_los - Realization {int(row["realization"])}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # DM-Dichte
        ax2.loglog(r_density, rho_true, 'k-', linewidth=2, label='True')
        ax2.loglog(r_density, rho_fit, 'r--', linewidth=2, label='Fit')
        ax2.set_xlabel('Radius [kpc]')
        ax2.set_ylabel('ρ [M☉/kpc³]')
        ax2.set_title(f'DM-Dichte - Realization {int(row["realization"])}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = f"profile_fit_{sample_size}_{int(row['realization']):03d}.png"
        plt.savefig(os.path.join("bias_analysis", filename), dpi=150, bbox_inches='tight')
        plt.close()
        
    logger.info("Plots gespeichert in: bias_analysis")
    
    return {
        'sample_size': sample_size,
        'n_fits': len(subset),
        'parameters': param_results,
        'sigma': bias_results,
        'density': density_results
    }

def gnfw_density_vectorized(r, rho_0, r_s, gamma):
    """
    Berechnet gNFW Dichte-Profil (vektorisiert)
    """
    x = r / r_s
    return rho_0 / (x**gamma * (1 + x)**(3 - gamma))


def create_bias_correction_plots(sample_size, param_results, sigma_results, density_results, r_pl):
    
    fig = plt.figure(figsize=(20, 15))
    
    # =========================
    # Plot 1: Parameter Bias (2x2 Grid oben links)
    # =========================
    
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # Parameter Bias Balkendiagramm
    ax1 = fig.add_subplot(gs[0, 0])
    
    param_names = []
    rel_biases = []
    colors = ['red', 'green', 'blue']
    
    for i, (param_col, data) in enumerate(param_results.items()):
        param_name = param_col.replace('_fit', '')
        param_names.append(param_name)
        rel_biases.append(data['rel_bias'] * 100)
    
    bars = ax1.bar(param_names, rel_biases, color=colors[:len(param_names)], alpha=0.7)
    ax1.axhline(0, color='black', linestyle='--', alpha=0.7)
    ax1.set_ylabel('Relativer Bias [%]')
    ax1.set_title(f'Parameter Bias (N={sample_size})')
    ax1.grid(True, alpha=0.3)
    
    # Werte auf Balken anzeigen
    for bar, bias in zip(bars, rel_biases):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + np.sign(height)*0.5,
                f'{bias:+.1f}%', ha='center', va='bottom' if height > 0 else 'top')
    
    # =========================
    # Plot 2: Sigma_los Profile
    # =========================
    
    ax2 = fig.add_subplot(gs[0, 1:3])
    
    # Erstelle Radius-Grid für Sigma-Profile
    r_sigma = np.logspace(-2, 0.5, 50)  # 0.01 bis ~3 kpc
    
    # Wahre Parameter für Sigma-Berechnung
    TRUE_RHO0 = rho_0_glob
    TRUE_RS = r_s_glob
    TRUE_GAMMA = gamma_glob
    
    # Berechne Sigma-Profile
    sigma_true = sigma_los_vectorized(r_sigma, TRUE_RHO0, TRUE_RS, TRUE_GAMMA, r_pl)
    
    # Gefittete Parameter (Mittelwerte)
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        rho0_fit = param_results['rho0_fit']['fitted_mean']
        rs_fit = param_results['rs_fit']['fitted_mean']
        gamma_fit = param_results['gamma_fit']['fitted_mean']
        
        sigma_fit = sigma_los_vectorized(r_sigma, rho0_fit, rs_fit, gamma_fit, r_pl)
        
        # Bias-korrigierte Parameter
        rho0_corrected = rho0_fit * param_results['rho0_fit']['mult_correction']
        rs_corrected = rs_fit * param_results['rs_fit']['mult_correction']
        gamma_corrected = gamma_fit * param_results['gamma_fit']['mult_correction']
        
        sigma_param_corrected = sigma_los_vectorized(r_sigma, rho0_corrected, rs_corrected, gamma_corrected, r_pl)
        
        # Sigma-direkt-korrigiert
        sigma_direct_corrected = sigma_fit * sigma_results['mult_correction'] + sigma_results['add_correction']
        
        # Plots
        ax2.loglog(r_sigma, sigma_true, 'k-', linewidth=3, label='True Profile', alpha=0.8)
        ax2.loglog(r_sigma, sigma_fit, 'r--', linewidth=2, label=f'Fit Profile (Bias: {sigma_results["mult_bias_percent"]:+.1f}%)')
        ax2.loglog(r_sigma, sigma_param_corrected, 'g:', linewidth=2, label='Parameter-corrected')
        ax2.loglog(r_sigma, sigma_direct_corrected, 'b:', linewidth=2, label='σ-direct-corrected')
        
    else:
        # Nur wahres Profil falls Parameter fehlen
        ax2.loglog(r_sigma, sigma_true, 'k-', linewidth=3, label='True Profile')
        ax2.text(0.5, 0.5, 'Parameter fehlen\\nfür Fit-Profile', 
                transform=ax2.transAxes, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    ax2.set_xlabel('Projected Radius r [kpc]')
    ax2.set_ylabel('σ_los [km/s]')
    ax2.set_title(f'σ_los Profile Comparison (N={sample_size})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # =========================
    # Plot 3: DM-Dichte Profile
    # =========================
    
    ax3 = fig.add_subplot(gs[0, 3])
    
    if density_results is not None:
        r_test = density_results['r_test']
        rho_true = density_results['rho_true']
        rho_fit = density_results['rho_fit'] 
        rho_corrected = density_results['rho_corrected']
        
        ax3.loglog(r_test, rho_true, 'k-', linewidth=3, label='True Density', alpha=0.8)
        ax3.loglog(r_test, rho_fit, 'r--', linewidth=2, 
                  label=f'Fit Density (Bias: {density_results["mean_bias_percent"]:+.1f}%)')
        ax3.loglog(r_test, rho_corrected, 'g:', linewidth=2, label='Bias-corrected')
        
        ax3.set_xlabel('Radius r [kpc]')
        ax3.set_ylabel('ρ(r) [M☉/kpc³]')
        ax3.set_title('DM Density Profile')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'DM-Dichte\\nAnalyse nicht\\nmöglich', 
                transform=ax3.transAxes, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        ax3.set_title('DM Density (N/A)')
    
    # =========================
    # Plot 4: Bias-Trends (untere Reihe)
    # =========================
    
    # Sigma Bias vs Radius
    ax4 = fig.add_subplot(gs[1, :2])
    
    if all(key in param_results for key in ['rho0_fit', 'rs_fit', 'gamma_fit']):
        factor_ratio = sigma_fit / sigma_true
        diff_ratio = sigma_fit - sigma_true
        
        ax4.semilogx(r_sigma, factor_ratio, 'o-', markersize=3, alpha=0.7, label='σ_fit / σ_true')
        ax4.axhline(1.0, color='black', linestyle='--', alpha=0.7, label='Perfect (1.0)')
        ax4.axhline(sigma_results['factor_mean'], color='red', linestyle=':', 
                   label=f'Mean: {sigma_results["factor_mean"]:.3f}')
        
        ax4_twin = ax4.twinx()
        ax4_twin.semilogx(r_sigma, diff_ratio, 's-', markersize=3, alpha=0.7, color='orange', label='σ_fit - σ_true')
        ax4_twin.axhline(0.0, color='gray', linestyle='--', alpha=0.7)
        ax4_twin.axhline(sigma_results['diff_mean'], color='orange', linestyle=':', 
                        label=f'Mean: {sigma_results["diff_mean"]:.2f}')
        
        ax4.set_xlabel('Radius r [kpc]')
        ax4.set_ylabel('Multiplicative Bias', color='blue')
        ax4_twin.set_ylabel('Additive Bias [km/s]', color='orange')
        ax4.set_title('Sigma Bias vs Radius')
        ax4.legend(loc='upper left')
        ax4_twin.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)
    
    # DM-Dichte Bias vs Radius  
    ax5 = fig.add_subplot(gs[1, 2:])
    
    if density_results is not None:
        rho_rel_diff = (rho_fit - rho_true) / rho_true * 100
        
        ax5.semilogx(r_test, rho_rel_diff, 'o-', markersize=4, color='purple', alpha=0.7)
        ax5.axhline(0, color='black', linestyle='--', alpha=0.7)
        ax5.axhline(density_results['mean_bias_percent'], color='red', linestyle=':', 
                   label=f'Mean: {density_results["mean_bias_percent"]:+.1f}%')
        
        ax5.set_xlabel('Radius r [kpc]')
        ax5.set_ylabel('Density Relative Bias [%]')
        ax5.set_title('DM Density Bias vs Radius')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # =========================
    # Plot 5: Korrektur-Zusammenfassung (Textbox)
    # =========================
    
    ax6 = fig.add_subplot(gs[2, :])
    ax6.axis('off')
    
    # Erstelle Zusammenfassungstext
    correction_text = f"""BIAS-KORREKTUR-ZUSAMMENFASSUNG für N = {sample_size}

 PARAMETER-KORREKTUREN:"""
    
    for param_col, data in param_results.items():
        param_name = param_col.replace('_fit', '')
        correction_text += f"\\n   {param_name}_c = {data['mult_correction']:.4f} × {param_name}_fit"
        if abs(data['add_correction']) > 1e-10:
            correction_text += f" + {data['add_correction']:.3e}"
    
    correction_text += f"""

 SIGMA_LOS-KORREKTUREN:
   σ_cor = {sigma_results['mult_correction']:.4f} × σ_fit + {sigma_results['add_correction']:.3f}
   Multiplikativer Bias: {sigma_results['mult_bias_percent']:+.2f}%

"""
    
    ax6.text(0.05, 0.95, correction_text, transform=ax6.transAxes, 
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    # Speichere Plot
    plt.suptitle(f'Comprehensive Bias Analysis and Correction - Sample Size N = {sample_size}', 
                fontsize=16, y=0.98)
    
    filename = f'bias_analysis_N{sample_size}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f" Plot gespeichert: {filename}")

# =========================
# HAUPT-ANALYSE-FUNKTION
# =========================

def run_comprehensive_bias_analysis(sample_sizes_to_analyze=None):
    """
    Führt vollständige Bias-Analyse für gewünschte Sample-Sizes durch
    """
    
    if sample_sizes_to_analyze is None:
        # Automatisch alle verfügbaren Sample-Sizes aus CSV
        try:
            df = pd.read_csv(CSV_FILE)
            sample_sizes_to_analyze = sorted(df['sample_size'].unique())
            logger.info(f"Analysiere alle verfügbaren Sample-Sizes: {sample_sizes_to_analyze}")
        except:
            logger.info(" CSV-Datei nicht gefunden! Verwende Default-Sizes.")
            sample_sizes_to_analyze = [20, 100, 1000, 10000]
    
    logger.info("\\n STARTE VOLLSTÄNDIGE BIAS-ANALYSE")
    logger.info("=" * 50)
    
    all_results = []
    
    for sample_size in sample_sizes_to_analyze:
        results = comprehensive_bias_analysis_and_plots(sample_size)
        if results:
            all_results.append(results)
    
    logger.info("\\n VOLLSTÄNDIGE BIAS-ANALYSE ABGESCHLOSSEN")
    logger.info("=" * 50)
    logger.info("Generierte Dateien:")
    for size in sample_sizes_to_analyze:
        logger.info(f"  - bias_analysis_N{size}.png")
    
    return all_results 
    
    
    
    
    
    
    













