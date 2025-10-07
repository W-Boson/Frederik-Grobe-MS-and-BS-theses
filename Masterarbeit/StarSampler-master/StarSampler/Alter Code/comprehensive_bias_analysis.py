# =============================================================================
# VOLLSTÄNDIGE BIAS-ANALYSE UND KORREKTUR-PLOTS
# Analysiert ALLE Größen: Parameter, sigma_los, DM-Dichte + Bias-korrigierte Plots
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

def comprehensive_bias_analysis_and_plots(sample_size):
    """
    Vollständige Bias-Analyse für alle Größen mit korrigierten Profil-Plots
    """
    
    # Lade Daten für diese Sample-Size
    try:
        df = pd.read_csv(CSV_FILE)
        subset = df[(df['sample_size'] == sample_size) & df['mean_factor'].notna()]
        
        if len(subset) < 3:
            print(f"⚠️  N={sample_size}: Zu wenige Fits ({len(subset)})")
            return None
            
    except Exception as e:
        print(f"❌ Fehler beim Laden: {e}")
        return None
    
    # Wahre Parameter
    TRUE_RHO0 = 6.4e7
    TRUE_RS = 1.0  # Anpassen an r_pl falls nötig
    TRUE_GAMMA = 1.0
    r_pl = TRUE_RS  # Plummer radius
    
    print(f"\\n🔍 VOLLSTÄNDIGE BIAS-ANALYSE für N = {sample_size} ({len(subset)} Fits)")
    print("=" * 70)
    
    # =========================
    # 1. PARAMETER BIAS-ANALYSE
    # =========================
    
    print("\\n📊 PARAMETER BIAS-ANALYSE:")
    print("-" * 30)
    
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
        
        # Entferne extreme Outliers
        z_scores = np.abs(stats.zscore(fitted_vals))
        fitted_clean = fitted_vals[z_scores < 3.0]
        
        if len(fitted_clean) < 3:
            continue
        
        # Statistiken
        fitted_mean = np.mean(fitted_clean)
        fitted_std = np.std(fitted_clean)
        abs_bias = fitted_mean - true_val
        rel_bias = (fitted_mean - true_val) / true_val
        
        # Lineare Beziehung: fitted = a * true + b
        linear_slope = fitted_mean / true_val  # Da true_val konstant
        linear_intercept = fitted_mean - linear_slope * true_val
        
        # Signifikanz
        t_stat, p_val = stats.ttest_1samp(fitted_clean, true_val)
        
        # Korrektur-Faktoren
        mult_correction = true_val / fitted_mean
        add_correction = true_val - fitted_mean
        
        print(f"  {label} ({unit}):")
        print(f"    Wahr: {true_val:.3e}, Fit: {fitted_mean:.3e} ± {fitted_std:.3e}")
        print(f"    Linearer Fehler: {label}_fit = {linear_slope:.4f} × {label}_true + {linear_intercept:.3e}")
        print(f"    Absoluter Bias: {abs_bias:+.3e}")
        print(f"    Relativer Bias: {rel_bias*100:+.2f}%")
        print(f"    Signifikanz: t={t_stat:.3f}, p={p_val:.6f}")
        print(f"    Korrektur: {label}_corrected = {mult_correction:.4f} × {label}_fit + {add_correction:.3e}")
        print()
        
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
    
    print("📊 SIGMA_LOS BIAS-ANALYSE:")
    print("-" * 25)
    
    factors = subset['mean_factor'].values
    diffs = subset['mean_diff'].values
    
    factor_mean = np.mean(factors)
    factor_std = np.std(factors)
    diff_mean = np.mean(diffs)
    diff_std = np.std(diffs)
    
    mult_bias_percent = (factor_mean - 1.0) * 100
    
    # Signifikanz
    t_mult, p_mult = stats.ttest_1samp(factors, 1.0)
    t_add, p_add = stats.ttest_1samp(diffs, 0.0)
    
    # Sigma Korrektur-Faktoren
    sigma_mult_correction = 1.0 / factor_mean
    sigma_add_correction = -diff_mean
    
    print(f"  Multiplikativer Bias: {mult_bias_percent:+.2f}% ± {factor_std*100:.2f}%")
    print(f"  Additiver Bias: {diff_mean:+.3f} ± {diff_std:.3f} km/s")
    print(f"  Lineare Beziehung: σ_fit = {factor_mean:.4f} × σ_true + {diff_mean:.3f}")
    print(f"  Signifikanz: mult p={p_mult:.6f}, add p={p_add:.6f}")
    print(f"  Korrektur: σ_corrected = {sigma_mult_correction:.4f} × σ_fit + {sigma_add_correction:.3f}")
    print()
    
    sigma_results = {
        'factor_mean': factor_mean,
        'diff_mean': diff_mean,
        'mult_correction': sigma_mult_correction,
        'add_correction': sigma_add_correction,
        'mult_bias_percent': mult_bias_percent
    }
    
    # =========================
    # 3. DM-DICHTE BIAS-ANALYSE
    # =========================
    
    print("📊 DM-DICHTE BIAS-ANALYSE:")
    print("-" * 25)
    
    # Berechne DM-Dichte-Profile für repräsentativen Radius-Bereich
    r_test = np.logspace(-2, 1, 20)  # 0.01 bis 10 kpc
    
    # Wahre DM-Dichte
    rho_true_profile = gnfw_density_vectorized(r_test, TRUE_RHO0, TRUE_RS, TRUE_GAMMA)
    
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
        rho_rel_diff = (rho_fit_profile - rho_true_profile) / rho_true_profile
        rho_mean_bias = np.mean(rho_rel_diff) * 100
        rho_std_bias = np.std(rho_rel_diff) * 100
        
        print(f"  Mittlerer relativer Bias: {rho_mean_bias:+.2f}% ± {rho_std_bias:.2f}%")
        print(f"  Bias-Range: {np.min(rho_rel_diff)*100:+.1f}% bis {np.max(rho_rel_diff)*100:+.1f}%")
        print()
        
        density_results = {
            'r_test': r_test,
            'rho_true': rho_true_profile,
            'rho_fit': rho_fit_profile,
            'rho_corrected': rho_corrected_profile,
            'mean_bias_percent': rho_mean_bias
        }
    else:
        print("  ⚠️  Nicht genügend Parameter-Daten für DM-Dichte-Analyse")
        density_results = None
    
    # =========================
    # 4. ERSTELLE KORREKTUR-PLOTS
    # =========================
    
    create_bias_correction_plots(sample_size, param_results, sigma_results, density_results, r_pl)
    
    return {
        'sample_size': sample_size,
        'n_fits': len(subset),
        'parameters': param_results,
        'sigma': sigma_results,
        'density': density_results
    }

def gnfw_density_vectorized(r, rho_0, r_s, gamma):
    """
    Berechnet gNFW Dichte-Profil (vektorisiert)
    """
    x = r / r_s
    return rho_0 / (x**gamma * (1 + x)**(3 - gamma))

def create_bias_correction_plots(sample_size, param_results, sigma_results, density_results, r_pl):
    """
    Erstellt umfassende Bias-Korrektur-Plots
    """
    
    print("📈 ERSTELLE BIAS-KORREKTUR-PLOTS...")
    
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
    TRUE_RHO0 = 6.4e7
    TRUE_RS = 1.0
    TRUE_GAMMA = 1.0
    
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
        correction_text += f"\\n   {param_name}_corrected = {data['mult_correction']:.4f} × {param_name}_fit"
        if abs(data['add_correction']) > 1e-10:
            correction_text += f" + {data['add_correction']:.3e}"
    
    correction_text += f"""

📊 SIGMA_LOS-KORREKTUREN:
   σ_corrected = {sigma_results['mult_correction']:.4f} × σ_fit + {sigma_results['add_correction']:.3f}
   Multiplikativer Bias: {sigma_results['mult_bias_percent']:+.2f}%

🔧 EMPFEHLUNG:"""
    
    if abs(sigma_results['mult_bias_percent']) > 2.0:
        correction_text += "\\n   ❌ SIGNIFIKANTER Sigma-Bias - Korrektur empfohlen!"
    else:
        correction_text += "\\n   ✅ Sigma-Bias innerhalb akzeptabler Grenzen"
        
    significant_param_bias = any(abs(data['rel_bias']) > 0.05 for data in param_results.values())
    if significant_param_bias:
        correction_text += "\\n   ❌ SIGNIFIKANTER Parameter-Bias - Korrektur empfohlen!"
    else:
        correction_text += "\\n   ✅ Parameter-Bias innerhalb akzeptabler Grenzen"
    
    ax6.text(0.05, 0.95, correction_text, transform=ax6.transAxes, 
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    # Speichere Plot
    plt.suptitle(f'Comprehensive Bias Analysis and Correction - Sample Size N = {sample_size}', 
                fontsize=16, y=0.98)
    
    filename = f'bias_analysis_N{sample_size}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print(f"✅ Plot gespeichert: {filename}")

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
            print(f"Analysiere alle verfügbaren Sample-Sizes: {sample_sizes_to_analyze}")
        except:
            print("❌ CSV-Datei nicht gefunden! Verwende Default-Sizes.")
            sample_sizes_to_analyze = [20, 100, 1000]
    
    print("\\n🚀 STARTE VOLLSTÄNDIGE BIAS-ANALYSE")
    print("=" * 50)
    
    all_results = []
    
    for sample_size in sample_sizes_to_analyze:
        results = comprehensive_bias_analysis_and_plots(sample_size)
        if results:
            all_results.append(results)
    
    print("\\n✅ VOLLSTÄNDIGE BIAS-ANALYSE ABGESCHLOSSEN")
    print("=" * 50)
    print("Generierte Dateien:")
    for size in sample_sizes_to_analyze:
        print(f"  - bias_analysis_N{size}.png")
    
    return all_results

# =========================
# EINFÜGEN IN IHREN CODE
# =========================

# Option 1: Nach allen Fits
def plot_profiles_all_sizes():
    # ... Ihr bestehender Code ...
    
    # Am Ende:
    run_comprehensive_bias_analysis()  # Analysiert alle Sample-Sizes

# Option 2: Pro Sample-Size  
def plot_profiles_all_sizes():
    sample_sizes = [20, 100, 1000]
    for sample_size in sample_sizes:
        fit_mock_sample(sample_size, num_samples=10, r_pl=r_pl)
        
        # Bias-Analyse für diese Sample-Size
        comprehensive_bias_analysis_and_plots(sample_size)

# Option 3: Nur spezifische Sizes
# run_comprehensive_bias_analysis([100, 1000])

if __name__ == "__main__":
    # Test mit allen verfügbaren Sample-Sizes
    run_comprehensive_bias_analysis()