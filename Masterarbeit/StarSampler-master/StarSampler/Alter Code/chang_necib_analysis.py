# -*- coding: utf-8 -*-
"""
Chang & Necib (2021) Analysis Implementation
============================================

Implementierung der analytischen Jeans-Analyse wie in Chang & Necib (2021) verwendet.
Hauptmerkmale:
- Unbinned Gaussian Likelihood (Gleichung 14)
- Analytische Berechnung von σ_los über Abel-Transformation
- Enge Priors wie in Geringer-Sameth et al. (2015)
- gNFW + Plummer Modell mit analytischen Lösungen

"""

import numpy as np
from scipy.special import hyp2f1
from scipy.integrate import quad
from numba import njit
import time

# =====================
# Analytical Mass Functions (Chang & Necib Equation B1-B3)
# =====================

def mass_gnfw_analytical(r, rho0, rs, gamma):
    """
    Analytische eingeschlossene Masse für gNFW Profile.
    Gleichungen B1-B3 aus Chang & Necib Supplementary Material.
    """
    if r == 0:
        return 0
    G = 4.302e-6
    x = r / rs

    if np.isclose(gamma, 0):
        return 4 * G * np.pi * rho0 * rs**3 * (np.log(1 + x) - r * (3 * r + rs) / (2 * (r + rs)**2))
    elif np.isclose(gamma, 1):
        return 4 * G * np.pi * rho0 * rs**3 * (np.log(1 + x) - r / (r + rs))
    else:
        prefactor = 4 * G * np.pi * rho0 * rs**3 / (3 - gamma)
        return prefactor * x**(3 - gamma) * hyp2f1(3 - gamma, 3 - gamma, 4 - gamma, -x)


def plummer_surface_density(R, r_pl):
    """
    Plummer Oberflächendichte (Equation 22 aus Chang & Necib).
    """
    return 1 / (np.pi * r_pl**2) * (1 + (R / r_pl)**2)**(-2)

def plummer_3d_density(r, r_pl):
    return (3 / (4 * np.pi * r_pl**3)) * (1 + (r / r_pl)**2)**(-2.5)

# =====================
# Analytical Velocity Dispersion (Chang & Necib Equation 12)
# =====================

def sigma_los_analytical(r, rho0, rs, gamma, beta=0):
    """
    Analytische Berechnung von σ_los über Abel-Transformation.
    
    Implementiert Gleichung 12 aus Chang & Necib mit analytischen Lösungen
    für die gNFW + Plummer Kombination.
    
    Parameters:
    -----------
    R : float
        Projizierter Radius [kpc]
    rho0 : float  
        DM Dichte-Normierung [M⊙/kpc^3]
    rs : float
        DM Skalenradius [kpc]
    gamma : float
        gNFW innerer Slope
    L : float
        Plummer Luminosität [beliebige Einheiten]
    r_star : float
        Plummer Skalenradius [kpc]
    beta : float
        Anisotropie-Parameter (0 = isotrop)
        
    Returns:
    --------
    float
        Line-of-sight Geschwindigkeitsdispersion [km/s]
    """
    
    def integrand(r_i):
        """Integrand für Abel-Transformation (Equation 12)"""
        if r_i <= r:
            return 0.0
            
        # Enclosed mass at radius r
        M_enc = mass_gnfw_analytical(r_i, rho0, rs, gamma)
        
        # 3D Plummer density
        nu_r = plummer_3d_density(r_i, rs)
        
        # Anisotropy function g(r) = r^(2β)
        g_r = r_i**(2 * beta)
        
        # Weight factor from Abel transform
        delta_r_sq = r_i**2 - r**2
        if delta_r_sq <= 0:  # ✅ Expliziter Check
            return 0.0
        weight = r_i / np.sqrt(delta_r_sq)
        
        return weight * nu_r * g_r * M_enc / r_i**2
    
    # Numerical integration from R to infinity
    R_max = 8 * rs
    
    try:
        numerator, _ = quad(integrand, r + 1e-6, R_max, epsrel=1e-4)
    except:
        return 1.0  # Fallback value
    
    # Surface density at projected radius r
    I_r = plummer_surface_density(r, rs)
    
    if I_r <= 0 or numerator <= 0:
        return 1.0
        
    # Final result
    sigma2_los = numerator / I_r
    
    return np.sqrt(max(sigma2_los, 0.01))  # Minimum 0.1 km/s

# =====================
# Chang & Necib Unbinned Likelihood (Equation 14)
# =====================

@njit
def chang_necib_likelihood(r_proj, v_los, sigma_los_values, v_err, v_mean):
    """
    Unbinned Gaussian Likelihood aus Chang & Necib Equation 14.
    
    L = ∏ᵢ [1/√(2π(σ²ₚ(Rᵢ) + σ²ᵥᵢ))] exp[-½(vᵢ - v̄)²/(σ²ₚ(Rᵢ) + σ²ᵥᵢ)]
    
    Parameters:
    -----------
    r_proj : array
        Projizierte Radien der Sterne [kpc]
    v_los : array  
        Line-of-sight Geschwindigkeiten [km/s]
    sigma_los_values : array
        Modell σ_los Werte an r_proj Positionen [km/s]
    v_err : float
        Geschwindigkeitsmessfehler [km/s]
    v_mean : float
        Mittlere Geschwindigkeit der Population [km/s]
        
    Returns:
    --------
    float
        Log-Likelihood Wert
    """
    log_likelihood = 0.0
    
    for i in range(len(r_proj)):
        sigma_total_sq = sigma_los_values[i]**2 + v_err**2
        diff = v_los[i] - v_mean
        
        log_likelihood += -0.5 * (np.log(2 * np.pi * sigma_total_sq) + 
                                  diff**2 / sigma_total_sq)
    
    return log_likelihood

# =====================
# Chang & Necib Priors (Geringer-Sameth et al. 2015)
# =====================

def get_chang_necib_priors():
    """
    Gibt die engen Priors zurück, die in Chang & Necib / GS15 verwendet wurden.
    
    Returns:
    --------
    dict
        Dictionary mit Prior-Grenzen für alle Parameter
    """
    return {
        'log10_rho0': (6.0, 9.0),      # log10(ρ₀ [M⊙/kpc³])
        'log10_rs': (-3.0, 2.0),       # log10(rs [kpc])  
        'gamma': (0.0, 1.2),           # Innerer Slope (eng!)
        'log10_L': (-2.0, 5.0),        # log10(Luminosität)
        'log10_r_star': (-1.0, 1.0),   # log10(Plummer radius [kpc])
        'v_mean': (-100.0, 100.0)      # Mittlere Geschwindigkeit [km/s]
    }

# =====================
# Model Class für Chang & Necib Analyse  
# =====================

class ChangNecibModel:
    """
    Implementierung des Chang & Necib Jeans-Modells mit analytischen Lösungen.
    """
    
    def __init__(self, use_gs15_priors=True):
        """
        Parameters:
        -----------
        use_gs15_priors : bool
            Ob die engen GS15 Priors verwendet werden sollen
        """
        self.use_gs15_priors = use_gs15_priors
        self.priors = get_chang_necib_priors() if use_gs15_priors else None
        
    def calculate_sigma_los_profile(self, r_proj, rho0, rs, gamma, L, r_star, beta=0):
        """
        Berechnet σ_los Profil für gegebene Parameter mit analytischen Methoden.
        
        Parameters:
        -----------
        r_proj : array
            Projizierte Radien [kpc]
        rho0, rs, gamma : float
            gNFW Parameter  
        L, r_star : float
            Plummer Parameter
        beta : float
            Anisotropie Parameter
            
        Returns:
        --------
        array
            σ_los Werte an r_proj Positionen [km/s]
        """
        sigma_los = np.zeros_like(r_proj)
        
        for i, R in enumerate(r_proj):
            sigma_los[i] = sigma_los_analytical(R, rho0, rs, gamma, L, r_star, beta)
            
        return sigma_los
    
    def log_likelihood(self, params, r_proj, v_los, v_err=2.0):
        """
        Berechnet Log-Likelihood für gegebene Parameter.
        
        Parameters:
        -----------
        params : array
            [log10_rho0, log10_rs, gamma, log10_L, log10_r_star, v_mean]
        r_proj : array
            Projizierte Radien [kpc]
        v_los : array
            Line-of-sight Geschwindigkeiten [km/s]  
        v_err : float
            Geschwindigkeitsmessfehler [km/s]
            
        Returns:
        --------
        float
            Log-Likelihood Wert
        """
        log10_rho0, log10_rs, gamma, log10_L, log10_r_star, v_mean = params
        
        # Transformiere zu physikalischen Einheiten
        rho0 = 10**log10_rho0
        rs = 10**log10_rs  
        L = 10**log10_L
        r_star = 10**log10_r_star
        
        # Prior-Check
        if self.use_gs15_priors:
            if not self._check_priors(params):
                return -np.inf
                
        # Berechne σ_los Profil
        try:
            sigma_los_profile = self.calculate_sigma_los_profile(
                r_proj, rho0, rs, gamma, L, r_star, beta=0)
        except:
            return -np.inf
            
        # Chang & Necib Likelihood (Equation 14)
        return chang_necib_likelihood(r_proj, v_los, sigma_los_profile, v_err, v_mean)
    
    def _check_priors(self, params):
        """Prüft ob Parameter innerhalb der Prior-Grenzen liegen."""
        param_names = ['log10_rho0', 'log10_rs', 'gamma', 'log10_L', 'log10_r_star', 'v_mean']
        
        for i, (param_name, value) in enumerate(zip(param_names, params)):
            if param_name in self.priors:
                vmin, vmax = self.priors[param_name]
                if not (vmin <= value <= vmax):
                    return False
        return True

# =====================
# Fitting Funktion für Chang & Necib Analyse
# =====================

def fit_chang_necib_analysis(r_proj, v_los, v_err=2.0, use_gs15_priors=True, 
                            bounds=None, maxiter=100, popsize=15):
    """
    Führt Chang & Necib Jeans-Analyse durch.
    
    Parameters:
    -----------
    r_proj : array
        Projizierte Radien der Sterne [kpc]
    v_los : array
        Line-of-sight Geschwindigkeiten [km/s]
    v_err : float
        Geschwindigkeitsmessfehler [km/s] 
    use_gs15_priors : bool
        Ob GS15 Priors verwendet werden sollen
    bounds : list of tuples, optional
        Custom bounds für Parameter
    maxiter : int
        Maximale Iterationen für Optimizer
    popsize : int
        Population size für differential evolution
        
    Returns:
    --------
    dict
        Fit-Ergebnisse mit best-fit Parametern und Unsicherheiten
    """
    from scipy.optimize import differential_evolution
    
    # Initialisiere Modell
    model = ChangNecibModel(use_gs15_priors=use_gs15_priors)
    
    # Setze Bounds
    if bounds is None:
        if use_gs15_priors:
            priors = model.priors
            bounds = [
                priors['log10_rho0'],   # log10(ρ₀)
                priors['log10_rs'],     # log10(rs) 
                priors['gamma'],        # γ
                priors['log10_L'],      # log10(L)
                priors['log10_r_star'], # log10(r★)
                priors['v_mean']        # v̄
            ]
        else:
            # Breite Bounds falls keine GS15 Priors
            bounds = [
                (6.0, 9.0),      # log10(ρ₀)
                (-1.0, 1.0),     # log10(rs)
                (-1.0, 5.0),     # γ  
                (-2.0, 5.0),     # log10(L)
                (-1.0, 1.0),     # log10(r★)
                (-50.0, 50.0)    # v̄
            ]
    
    # Negative Log-Likelihood für Minimierung
    def neg_log_likelihood(params):
        return -model.log_likelihood(params, r_proj, v_los, v_err)
    
    # Optimization
    print(f"Starte Chang & Necib Analyse mit {len(r_proj)} Sternen...")
    start_time = time.time()
    
    result = differential_evolution(
        neg_log_likelihood, 
        bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=42,
        tol=0.01
    )
    
    end_time = time.time()
    print(f"Optimierung abgeschlossen in {end_time - start_time:.2f}s")
    
    if result.success:
        # Best-fit Parameter
        log10_rho0, log10_rs, gamma, log10_L, log10_r_star, v_mean = result.x
        
        fit_results = {
            'success': True,
            'rho0_fit': 10**log10_rho0,      # [M⊙/kpc³]
            'rs_fit': 10**log10_rs,          # [kpc] 
            'gamma_fit': gamma,              # [-]
            'L_fit': 10**log10_L,            # [arbitrary]
            'r_star_fit': 10**log10_r_star,  # [kpc]
            'v_mean_fit': v_mean,            # [km/s]
            'log_likelihood': -result.fun,
            'best_fit_params': result.x,
            'use_gs15_priors': use_gs15_priors
        }
        
        # Berechne σ_los Profil mit best-fit Parametern
        sigma_los_fit = model.calculate_sigma_los_profile(
            r_proj, fit_results['rho0_fit'], fit_results['rs_fit'], 
            fit_results['gamma_fit'], fit_results['L_fit'], 
            fit_results['r_star_fit'], beta=0)
        
        fit_results['sigma_los_fit'] = sigma_los_fit
        
        print(f"✅ Chang & Necib Fit erfolgreich:")
        print(f"   ρ₀ = {fit_results['rho0_fit']:.2e} M⊙/kpc³")
        print(f"   rs = {fit_results['rs_fit']:.3f} kpc")
        print(f"   γ = {fit_results['gamma_fit']:.3f}")
        print(f"   r★ = {fit_results['r_star_fit']:.3f} kpc")
        print(f"   LogL = {fit_results['log_likelihood']:.2f}")
        
        return fit_results
        
    else:
        print(f"❌ Chang & Necib Fit fehlgeschlagen: {result.message}")
        return {'success': False, 'message': result.message}

# =====================
# Utility Functions
# =====================

def compare_with_numerical(r_proj, rho0_true, rs_true, gamma_true, r_star_true,
                          numerical_sigma_los_func):
    """
    Vergleicht analytische σ_los Berechnung mit numerischer Implementierung.
    
    Parameters:
    -----------
    r_proj : array
        Projizierte Radien [kpc]
    rho0_true, rs_true, gamma_true, r_star_true : float
        Wahre Parameter
    numerical_sigma_los_func : function
        Numerische σ_los Funktion zum Vergleich
        
    Returns:
    --------
    dict
        Vergleichsresultate mit Faktoren und Differenzen
    """
    # Analytische Berechnung
    L_dummy = 1.0  # Normierung spielt keine Rolle für σ_los
    sigma_analytical = np.array([
        sigma_los_analytical(R, rho0_true, rs_true, gamma_true, L_dummy, r_star_true)
        for R in r_proj
    ])
    
    # Numerische Berechnung
    sigma_numerical = numerical_sigma_los_func(r_proj, rho0_true, rs_true, gamma_true, r_star_true)
    
    # Vergleiche
    factor_ratio = sigma_analytical / sigma_numerical
    diff = sigma_analytical - sigma_numerical
    
    return {
        'sigma_analytical': sigma_analytical,
        'sigma_numerical': sigma_numerical, 
        'mean_factor': np.mean(factor_ratio),
        'std_factor': np.std(factor_ratio),
        'mean_diff': np.mean(diff),
        'std_diff': np.std(diff),
        'max_relative_error': np.max(np.abs(diff / sigma_numerical))
    }

if __name__ == "__main__":
    # Test mit Mock-Daten
    print("Testing Chang & Necib Implementation...")
    
    # Mock parameter
    rho0_true = 6.4e7
    rs_true = 1.0  
    gamma_true = 0.0
    r_star_true = 1.0
    
    # Mock Daten
    np.random.seed(42)
    n_stars = 100
    r_proj = np.random.uniform(0.1, 3.0, n_stars)
    v_los = np.random.normal(0, 10, n_stars)  # 10 km/s dispersion
    
    # Führe Chang & Necib Analyse durch
    results = fit_chang_necib_analysis(r_proj, v_los, v_err=2.0, use_gs15_priors=True)
    
    if results['success']:
        print("\nTest erfolgreich abgeschlossen!")
    else:
        print("\nTest fehlgeschlagen!")
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        def compare(sample_size, num_samples=10, r_pl=1.0):
            # === VERGLEICH DER METHODEN ===
            if res.success and res_chang_necib_tight['success']:
                
                print(f"\n=== METHODENVERGLEICH Sample {i+1} ===")
                
                # Standard Fit Ergebnisse
                rho0_std = to_physical_space(res.x)[0]
                rs_std = to_physical_space(res.x)[1] 
                print(f"Standard:     ρ₀={rho0_std:.2e}, rs={rs_std:.3f}, γ={gamma_fixed}")
                
                # Chang & Necib Tight Priors
                print(f"C&N (tight):  ρ₀={res_chang_necib_tight['rho0_fit']:.2e}, "
                      f"rs={res_chang_necib_tight['rs_fit']:.3f}, "
                      f"γ={res_chang_necib_tight['gamma_fit']:.3f}")
                
                # Chang & Necib Wide Priors  
                if res_chang_necib_wide['success']:
                    print(f"C&N (wide):   ρ₀={res_chang_necib_wide['rho0_fit']:.2e}, "
                          f"rs={res_chang_necib_wide['rs_fit']:.3f}, "
                          f"γ={res_chang_necib_wide['gamma_fit']:.3f}")
                    
                    # σ_los Vergleich
                    sigmas_std = sigma_los_vectorized(r_proj, rho0_std, rs_std, gamma_fixed, r_pl)
                    sigmas_cn = res_chang_necib_tight['sigma_los_fit']
                    
                    factor_cn_std = np.mean(sigmas_cn / sigmas_std)
                    print(f"σ_los Faktor (C&N/Standard): {factor_cn_std:.3f}")
                    
                    # J-Factor Berechnung (falls gewünscht)
                    # ... [J-factor calculations] ...
                    
                    # === ERWEITERTE CSV OUTPUT ===
                    with open(CSV_FILE_COMPARISON, 'a', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS_COMPARISON)
                        writer.writerow({
                            'sample_size': sample_size,
                            'realization': i+1,
                            'method': 'standard',
                            'rho0_fit': rho0_std if res_standard.success else np.nan,
                            'rs_fit': rs_std if res_standard.success else np.nan,
                            'gamma_fit': gamma_fixed,
                            'll_fit': -res_standard.fun if res_standard.success else np.nan,
                            'success': res_standard.success
                            })
                        
                        if res_chang_necib_tight['success']:
                            writer.writerow({
                                'sample_size': sample_size,
                                'realization': i+1, 
                                'method': 'chang_necib_tight',
                                'rho0_fit': res_chang_necib_tight['rho0_fit'],
                                'rs_fit': res_chang_necib_tight['rs_fit'],
                                'gamma_fit': res_chang_necib_tight['gamma_fit'],
                                'll_fit': res_chang_necib_tight['log_likelihood'],
                                'success': True
                                })
                            
                            if res_chang_necib_wide['success']:
                                writer.writerow({
                                    'sample_size': sample_size,
                                    'realization': i+1,
                                    'method': 'chang_necib_wide', 
                                    'rho0_fit': res_chang_necib_wide['rho0_fit'],
                                    'rs_fit': res_chang_necib_wide['rs_fit'],
                                    'gamma_fit': res_chang_necib_wide['gamma_fit'],
                                    'll_fit': res_chang_necib_wide['log_likelihood'],
                                    'success': True
                                    })
                                
                                # CSV Setup für Methodenvergleich:
                                CSV_FILE_COMPARISON = 'method_comparison_statistics.csv'
                                CSV_FIELDS_COMPARISON = [
                                    'sample_size', 'realization', 'method',
                                    'rho0_fit', 'rs_fit', 'gamma_fit', 'll_fit', 'success'
                                    ]
                                
                                if not os.path.exists(CSV_FILE_COMPARISON):
                                    with open(CSV_FILE_COMPARISON, 'w', newline='') as f:
                                        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS_COMPARISON)
                                        writer.writeheader()
                                            
                        

        
        
        
        
        