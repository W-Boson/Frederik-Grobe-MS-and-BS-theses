# =============================================================================
# EINFACHE BIAS-ANALYSE + PLOTS ZUM DIREKTEN EINFÜGEN
# Kompakte Version für sofortige Verwendung
# =============================================================================

def quick_comprehensive_analysis(sample_size):
    """Kompakte Bias-Analyse + Plots - direkt einfügbar"""
    
    try:
        df = pd.read_csv(CSV_FILE)
        subset = df[(df['sample_size'] == sample_size) & df['mean_factor'].notna()]
        if len(subset) < 3:
            print(f"N={sample_size}: Zu wenige Fits")
            return
    except:
        print(f"N={sample_size}: CSV-Fehler")
        return
    
    # Wahre Parameter (ANPASSEN!)
    TRUE_RHO0, TRUE_RS, TRUE_GAMMA = 6.4e7, 1.0, 1.0
    r_pl = TRUE_RS
    
    print(f"\\n🔍 BIAS-ANALYSE N={sample_size} ({len(subset)} Fits)")
    print("="*50)
    
    # 1. PARAMETER BIAS
    params = [('rho0_fit', TRUE_RHO0, 'ρ₀'), ('rs_fit', TRUE_RS, 'r_s'), ('gamma_fit', TRUE_GAMMA, 'γ')]
    param_corrections = {}
    
    for col, true_val, name in params:
        if col not in subset.columns: continue
        fitted = subset[col].values
        fitted = fitted[np.abs(stats.zscore(fitted)) < 3]  # Remove outliers
        if len(fitted) < 3: continue
        
        mean_fit = np.mean(fitted)
        rel_bias = (mean_fit - true_val) / true_val * 100
        correction = true_val / mean_fit
        param_corrections[col] = {'mean': mean_fit, 'correction': correction}
        
        print(f"  {name}: {mean_fit:.3e} vs {true_val:.3e} → {rel_bias:+.1f}% (Korr: ×{correction:.4f})")
    
    # 2. SIGMA_LOS BIAS
    factor_mean = subset['mean_factor'].mean()
    diff_mean = subset['mean_diff'].mean()
    mult_bias = (factor_mean - 1.0) * 100
    sigma_mult_corr = 1.0 / factor_mean
    sigma_add_corr = -diff_mean
    
    print(f"  σ_los: Mult.Bias {mult_bias:+.2f}%, Add.Bias {diff_mean:+.3f} km/s")
    print(f"  σ_corr = {sigma_mult_corr:.4f} × σ_fit + {sigma_add_corr:.3f}")
    
    # 3. ERSTELLE PLOTS
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Plot 1: Parameter Bias
    param_names = [name for _, _, name in params if f'{name.replace("ρ₀","rho0").replace("r_s","rs").replace("γ","gamma")}_fit' in param_corrections]
    biases = []
    for _, _, name in params:
        col = f'{name.replace("ρ₀","rho0").replace("r_s","rs").replace("γ","gamma")}_fit'
        if col in param_corrections:
            true_val = next(tv for c, tv, n in params if n == name)
            bias = (param_corrections[col]['mean'] - true_val) / true_val * 100
            biases.append(bias)
    
    if param_names and biases:
        bars = axes[0,0].bar(param_names, biases, color=['red','green','blue'][:len(biases)], alpha=0.7)
        axes[0,0].axhline(0, color='black', linestyle='--')
        axes[0,0].set_ylabel('Relativer Bias [%]')
        axes[0,0].set_title(f'Parameter Bias N={sample_size}')
        for bar, bias in zip(bars, biases):
            axes[0,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + np.sign(bar.get_height())*1,
                          f'{bias:+.1f}%', ha='center', va='bottom' if bias > 0 else 'top')
    
    # Plot 2+3: Sigma_los Profile
    r_range = np.logspace(-2, 0.5, 30)
    
    # Wahres Profil
    sigma_true = sigma_los_vectorized(r_range, TRUE_RHO0, TRUE_RS, TRUE_GAMMA, r_pl)
    axes[0,1].loglog(r_range, sigma_true, 'k-', linewidth=3, label='True', alpha=0.8)
    
    # Gefittetes Profil (falls Parameter verfügbar)
    if all(f'{p}_fit' in param_corrections for p in ['rho0', 'rs', 'gamma']):
        rho0_fit = param_corrections['rho0_fit']['mean']
        rs_fit = param_corrections['rs_fit']['mean'] 
        gamma_fit = param_corrections['gamma_fit']['mean']
        
        sigma_fit = sigma_los_vectorized(r_range, rho0_fit, rs_fit, gamma_fit, r_pl)
        axes[0,1].loglog(r_range, sigma_fit, 'r--', linewidth=2, label=f'Fit ({mult_bias:+.1f}%)')
        
        # Bias-korrigiert (Parameter)
        rho0_corr = rho0_fit * param_corrections['rho0_fit']['correction']
        rs_corr = rs_fit * param_corrections['rs_fit']['correction']
        gamma_corr = gamma_fit * param_corrections['gamma_fit']['correction']
        sigma_param_corr = sigma_los_vectorized(r_range, rho0_corr, rs_corr, gamma_corr, r_pl)
        axes[0,1].loglog(r_range, sigma_param_corr, 'g:', linewidth=2, label='Param-corrected')
        
        # Bias-korrigiert (Sigma direkt)
        sigma_direct_corr = sigma_fit * sigma_mult_corr + sigma_add_corr
        axes[0,1].loglog(r_range, sigma_direct_corr, 'b:', linewidth=2, label='σ-direct-corrected')
        
        # Bias vs Radius
        factor_ratio = sigma_fit / sigma_true
        axes[0,2].semilogx(r_range, factor_ratio, 'o-', markersize=3, alpha=0.7)
        axes[0,2].axhline(1.0, color='black', linestyle='--')
        axes[0,2].axhline(factor_mean, color='red', linestyle=':', label=f'Mean: {factor_mean:.3f}')
        axes[0,2].set_xlabel('Radius [kpc]')
        axes[0,2].set_ylabel('σ_fit / σ_true')
        axes[0,2].set_title('Sigma Bias vs Radius')
        axes[0,2].legend()
        
    axes[0,1].set_xlabel('Radius [kpc]')
    axes[0,1].set_ylabel('σ_los [km/s]')
    axes[0,1].set_title('σ_los Profiles')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Plot 4+5+6: DM Density
    if all(f'{p}_fit' in param_corrections for p in ['rho0', 'rs', 'gamma']):
        r_dens = np.logspace(-2, 1, 30)
        
        # True density
        rho_true = TRUE_RHO0 / ((r_dens/TRUE_RS)**TRUE_GAMMA * (1 + r_dens/TRUE_RS)**(3-TRUE_GAMMA))
        axes[1,0].loglog(r_dens, rho_true, 'k-', linewidth=3, label='True')
        
        # Fit density  
        rho_fit = rho0_fit / ((r_dens/rs_fit)**gamma_fit * (1 + r_dens/rs_fit)**(3-gamma_fit))
        axes[1,0].loglog(r_dens, rho_fit, 'r--', linewidth=2, label='Fit')
        
        # Corrected density
        rho_corr = rho0_corr / ((r_dens/rs_corr)**gamma_corr * (1 + r_dens/rs_corr)**(3-gamma_corr))
        axes[1,0].loglog(r_dens, rho_corr, 'g:', linewidth=2, label='Corrected')
        
        axes[1,0].set_xlabel('Radius [kpc]')
        axes[1,0].set_ylabel('ρ [M☉/kpc³]')
        axes[1,0].set_title('DM Density')
        axes[1,0].legend()
        
        # Density bias
        rho_rel_bias = (rho_fit - rho_true) / rho_true * 100
        axes[1,1].semilogx(r_dens, rho_rel_bias, 'o-', markersize=3, color='purple', alpha=0.7)
        axes[1,1].axhline(0, color='black', linestyle='--')
        axes[1,1].set_xlabel('Radius [kpc]')
        axes[1,1].set_ylabel('Density Bias [%]')
        axes[1,1].set_title('Density Bias vs Radius')
    
    # Plot 6: Korrektur-Summary
    axes[1,2].axis('off')
    summary_text = f"""KORREKTUR-ZUSAMMENFASSUNG
N = {sample_size}

PARAMETER:"""
    for col, data in param_corrections.items():
        name = col.replace('_fit', '')
        summary_text += f"\\n{name} × {data['correction']:.4f}"
    
    summary_text += f"""

SIGMA_LOS:
σ × {sigma_mult_corr:.4f} + {sigma_add_corr:.3f}
Mult.Bias: {mult_bias:+.1f}%

STATUS:"""
    if abs(mult_bias) > 2:
        summary_text += "\\n❌ SIGNIFIKANT"
    else:
        summary_text += "\\n✅ OK"
        
    axes[1,2].text(0.05, 0.95, summary_text, transform=axes[1,2].transAxes, 
                  fontsize=10, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle="round,pad=0.5", facecolor="lightcyan", alpha=0.8))
    
    plt.suptitle(f'Comprehensive Bias Analysis - N = {sample_size}', fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    filename = f'quick_bias_N{sample_size}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Plot: {filename}")

# EINFÜGEN IN IHREN CODE:

def plot_profiles_all_sizes():
    # ... Ihr bestehender Code ...
    
    sample_sizes = [20, 100, 1000]
    for sample_size in sample_sizes:
        fit_mock_sample(sample_size, num_samples=10, r_pl=r_pl)
        
        # NEU: Vollständige Bias-Analyse + Plots
        quick_comprehensive_analysis(sample_size)

# ODER nach allen Fits:
def plot_profiles_all_sizes():
    # ... bestehender Code für alle Fits ...
    
    # Am Ende:
    try:
        df = pd.read_csv(CSV_FILE)
        sample_sizes = sorted(df['sample_size'].unique())
        for size in sample_sizes:
            quick_comprehensive_analysis(size)
    except:
        print("Keine CSV für Bias-Analyse gefunden")

# ODER einzeln testen:
# quick_comprehensive_analysis(100)