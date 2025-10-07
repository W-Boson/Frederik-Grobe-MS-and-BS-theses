
import numpy as np
from numba import njit, prange
from scipy import integrate
import astropy.units as u
from astropy.constants import c, kpc, M_sun
import time

# =============================================================================
# J-FAKTOR BERECHNUNG FÜR DARK MATTER ANNIHILATION
# =============================================================================

@njit(fastmath=True, cache=True)
def j_factor_integrand_3d(r, theta, phi, rho_0, r_s, gamma):
    """
    3D Integrand für J-Faktor: ρ²(r)

    Parameters:
    -----------
    r : float
        3D radius [kpc]
    theta, phi : float  
        Sphärische Koordinaten (nicht verwendet in sphärisch symmetrischen Fall)
    rho_0, r_s, gamma : float
        gNFW Parameter

    Returns:
    --------
    float : ρ²(r) in [M☉²/kpc⁶]
    """
    rho = gnfw_density(r, rho_0, r_s, gamma)
    return rho * rho

@njit(fastmath=True, cache=True)
def j_factor_los_integrand(s, R, rho_0, r_s, gamma):
    """
    Line-of-sight Integrand für J-Faktor: ρ²(√(s² + R²))

    Parameters:
    -----------
    s : float
        Line-of-sight distance [kpc]
    R : float
        Projected radius [kpc]  
    rho_0, r_s, gamma : float
        gNFW Parameter

    Returns:
    --------
    float : ρ²(r) in [M☉²/kpc⁶]
    """
    r_3d = np.sqrt(s*s + R*R)
    rho = gnfw_density(r_3d, rho_0, r_s, gamma)
    return rho * rho

@njit(fastmath=True, cache=True, parallel=True)
def compute_j_factor_profile(R_array, rho_0, r_s, gamma, s_max=10.0, N_s=200):
    """
    Berechnet J-Faktor Profil J(R) für Array von projizierten Radien

    Parameters:
    -----------
    R_array : array
        Projected radii [kpc]
    rho_0, r_s, gamma : float
        gNFW Parameter
    s_max : float
        Maximale line-of-sight Integration [kpc] 
    N_s : int
        Anzahl Integrationspunkte entlang line-of-sight

    Returns:
    --------
    array : J(R) in [M☉²/kpc⁵]
    """
    J_profile = np.empty(len(R_array))

    for i in prange(len(R_array)):
        R = R_array[i]

        # Line-of-sight Integration von -s_max bis +s_max
        s_points = np.linspace(-s_max, s_max, N_s)
        integrand = np.empty(N_s)

        for j in range(N_s):
            integrand[j] = j_factor_los_integrand(s_points[j], R, rho_0, r_s, gamma)

        # Numerische Integration (Trapez-Regel)
        J_profile[i] = np.trapz(integrand, s_points)

    return J_profile

def compute_j_factor_angular(R_max, rho_0, r_s, gamma, alpha_max, distance_kpc, 
                           N_R=100, N_s=200, integration_method='adaptive'):
    """
    Berechnet J-Faktor für Winkelintegration J(< α)

    Parameters:
    -----------
    R_max : float
        Maximaler projizierter Radius [kpc]
    rho_0, r_s, gamma : float
        gNFW Parameter  
    alpha_max : float
        Integrationswinkel [degrees]
    distance_kpc : float
        Distanz zur Zwerggalaxie [kpc]
    N_R, N_s : int
        Anzahl Integrationspunkte
    integration_method : str
        'adaptive' oder 'fixed'

    Returns:
    --------
    dict : {'J_factor': J-Wert [GeV²/cm⁵], 'R_max_used': R_max [kpc]}
    """

    # Konvertiere Winkel zu projiziertem Radius
    alpha_rad = np.radians(alpha_max)
    R_max_angle = distance_kpc * np.tan(alpha_rad)
    R_effective = min(R_max, R_max_angle)

    if integration_method == 'adaptive':
        # Adaptive Integration mit scipy
        from scipy.integrate import dblquad

        def integrand_2d(R, phi):
            # phi Integration ist trivial (2π für Rotationssymmetrie)
            J_R = compute_j_factor_profile(np.array([R]), rho_0, r_s, gamma, 
                                         s_max=5*r_s, N_s=N_s)[0]
            return R * J_R  # Jacobian für Polarkoordinaten

        J_integrated, _ = dblquad(integrand_2d, 0, 2*np.pi, 
                                lambda phi: 0, lambda phi: R_effective)

    else:
        # Fixed Grid Integration
        R_points = np.linspace(0.001, R_effective, N_R)  # Avoid R=0
        J_profile = compute_j_factor_profile(R_points, rho_0, r_s, gamma, 
                                           s_max=5*r_s, N_s=N_s)

        # Integration über Ringe: ∫₀^R_max J(R') * R' dR' * 2π
        integrand_R = J_profile * R_points
        J_integrated = 2 * np.pi * np.trapz(integrand_R, R_points)

    # Konvertiere Einheiten: [M☉²/kpc⁵] → [GeV²/cm⁵]
    # 1 M☉ = 1.989e30 kg = 1.115e57 GeV/c²
    # 1 kpc = 3.086e21 cm

    M_sun_GeV = 1.115e57  # GeV/c²
    kpc_cm = 3.086e21     # cm

    conversion_factor = (M_sun_GeV**2) / (kpc_cm**5)
    J_GeV_cm5 = J_integrated * conversion_factor

    return {
        'J_factor': J_GeV_cm5,
        'log10_J': np.log10(J_GeV_cm5),
        'R_max_used': R_effective,
        'alpha_max': alpha_max,
        'distance_kpc': distance_kpc
    }

def j_factor_uncertainty_propagation(r_proj, v_los, r_pl, bounds, 
                                   alpha_max=0.5, distance_kpc=76,
                                   n_bootstrap=1000, fit_kwargs={}):
    """
    Propagiert Parameter-Unsicherheiten auf J-Faktor via Bootstrap/MCMC

    Parameters:
    -----------
    r_proj, v_los : array
        Kinematische Daten
    r_pl : float
        Plummer radius [kpc]
    bounds : tuple
        Parameter bounds für Fitting
    alpha_max : float  
        Integration angle [degrees]
    distance_kpc : float
        Distance to dwarf [kpc]
    n_bootstrap : int
        Anzahl Bootstrap samples
    fit_kwargs : dict
        Zusätzliche Argumente für fit_dark_matter

    Returns:
    --------
    dict : J-factor statistics
    """

    print(f"Führe {n_bootstrap} Bootstrap-Samples für J-Faktor Unsicherheit durch...")

    J_factors = []
    successful_fits = 0

    start_time = time.time()

    for i in range(n_bootstrap):
        if (i + 1) % 100 == 0:
            elapsed = time.time() - start_time
            print(f"Bootstrap {i+1}/{n_bootstrap} ({elapsed:.1f}s)")

        try:
            # Bootstrap Resampling
            n_stars = len(r_proj)
            indices = np.random.choice(n_stars, size=n_stars, replace=True)
            r_boot = r_proj[indices]
            v_boot = v_los[indices]

            # Fit Dark Matter Profile
            res = fit_dark_matter(r_boot, v_boot, r_pl, bounds, 
                                r_boot.min(), r_boot.max(), **fit_kwargs)

            if res.success:
                rho_0_fit, r_s_fit, gamma_fit = to_physical_space(res.x)

                # Berechne J-Faktor für gefittete Parameter
                j_result = compute_j_factor_angular(
                    R_max=2.0,  # kpc
                    rho_0=rho_0_fit, 
                    r_s=r_s_fit, 
                    gamma=gamma_fit,
                    alpha_max=alpha_max,
                    distance_kpc=distance_kpc,
                    integration_method='fixed'
                )

                J_factors.append(j_result['log10_J'])
                successful_fits += 1

        except Exception as e:
            # Skip fehlgeschlagene Fits
            continue

    if successful_fits < 10:
        print(f"⚠️  Nur {successful_fits}/{n_bootstrap} erfolgreiche Fits!")
        return None

    J_factors = np.array(J_factors)

    # Statistiken berechnen
    stats = {
        'log10_J_median': np.median(J_factors),
        'log10_J_mean': np.mean(J_factors),
        'log10_J_std': np.std(J_factors),
        'log10_J_16_percentile': np.percentile(J_factors, 16),
        'log10_J_84_percentile': np.percentile(J_factors, 84), 
        'log10_J_2.5_percentile': np.percentile(J_factors, 2.5),
        'log10_J_97.5_percentile': np.percentile(J_factors, 97.5),
        'successful_fits': successful_fits,
        'total_bootstrap': n_bootstrap,
        'success_rate': successful_fits / n_bootstrap
    }

    # 68% Konfidenzintervall
    stats['log10_J_68_lower'] = stats['log10_J_median'] - stats['log10_J_16_percentile']
    stats['log10_J_68_upper'] = stats['log10_J_84_percentile'] - stats['log10_J_median']

    print(f"✅ J-Faktor Statistiken:")
    print(f"   log₁₀(J) = {stats['log10_J_median']:.2f} +{stats['log10_J_68_upper']:.2f}/-{stats['log10_J_68_lower']:.2f}")
    print(f"   Erfolgreiche Fits: {successful_fits}/{n_bootstrap} ({100*stats['success_rate']:.1f}%)")

    return stats

# =============================================================================
# INTEGRATION IN BESTEHENDEN CODE
# =============================================================================

def analyze_dwarf_with_j_factor(r_proj, v_los, r_pl, bounds, dwarf_name="Unknown",
                               distance_kpc=76, alpha_integration=0.5,
                               save_plots=True, n_bootstrap=500):
    """
    Komplette Analyse einer Zwerggalaxie inklusive J-Faktor

    Parameters:
    -----------
    r_proj, v_los : array
        Kinematische Daten  
    r_pl : float
        Plummer radius [kpc]
    bounds : tuple
        Parameter bounds
    dwarf_name : str
        Name der Zwerggalaxie
    distance_kpc : float
        Distanz [kpc]
    alpha_integration : float
        Integration angle [degrees]
    save_plots : bool
        Ob Plots gespeichert werden sollen
    n_bootstrap : int
        Bootstrap samples für Unsicherheiten

    Returns:
    --------
    dict : Vollständige Analyse-Ergebnisse
    """

    print(f"\n{'='*60}")
    print(f"VOLLSTÄNDIGE ANALYSE: {dwarf_name}")
    print(f"{'='*60}")
    print(f"Daten: {len(r_proj)} Sterne")
    print(f"Distanz: {distance_kpc} kpc") 
    print(f"Integration angle: {alpha_integration}°")

    # 1. Standard Dark Matter Fit
    print("\n1. DARK MATTER PROFIL FIT...")
    start_time = time.time()

    res = fit_dark_matter(r_proj, v_los, r_pl, bounds, 
                         r_proj.min(), r_proj.max(),
                         maxiter=50, popsize=10)

    fit_time = time.time() - start_time

    if not res.success:
        print("❌ Fit fehlgeschlagen!")
        return None

    rho_0_fit, r_s_fit, gamma_fit = to_physical_space(res.x)

    print(f"✅ Fit erfolgreich ({fit_time:.1f}s)")
    print(f"   ρ₀ = {rho_0_fit:.2e} M☉/kpc³")
    print(f"   r_s = {r_s_fit:.3f} kpc")
    print(f"   γ = {gamma_fit:.3f}")

    # 2. J-Faktor Berechnung (Punkt-Schätzer)
    print("\n2. J-FAKTOR BERECHNUNG...")

    j_result = compute_j_factor_angular(
        R_max=3.0,  # kpc
        rho_0=rho_0_fit,
        r_s=r_s_fit, 
        gamma=gamma_fit,
        alpha_max=alpha_integration,
        distance_kpc=distance_kpc,
        N_R=150,
        N_s=300,
        integration_method='fixed'
    )

    print(f"✅ J-Faktor berechnet:")
    print(f"   log₁₀(J) = {j_result['log10_J']:.2f} [GeV²/cm⁵]")
    print(f"   J = {j_result['J_factor']:.2e} [GeV²/cm⁵]")

    # 3. Unsicherheits-Propagation  
    print("\n3. UNSICHERHEITS-PROPAGATION...")

    j_stats = j_factor_uncertainty_propagation(
        r_proj, v_los, r_pl, bounds,
        alpha_max=alpha_integration,
        distance_kpc=distance_kpc,
        n_bootstrap=n_bootstrap,
        fit_kwargs={'maxiter': 30, 'popsize': 8}
    )

    # 4. Zusammenfassung
    results = {
        'dwarf_name': dwarf_name,
        'n_stars': len(r_proj),
        'distance_kpc': distance_kpc,
        'fit_success': res.success,
        'fit_time': fit_time,
        'dm_parameters': {
            'rho_0': rho_0_fit,
            'r_s': r_s_fit, 
            'gamma': gamma_fit
        },
        'j_factor_point': j_result,
        'j_factor_stats': j_stats,
        'fit_result': res
    }

    print("\n" + "="*60)
    print("FINALE ERGEBNISSE:")
    print("="*60)

    if j_stats:
        print(f"🎯 J-FAKTOR (mit Unsicherheiten):")
        print(f"   log₁₀(J) = {j_stats['log10_J_median']:.2f} +{j_stats['log10_J_68_upper']:.2f}/-{j_stats['log10_J_68_lower']:.2f}")
        print(f"   Erfolgsrate: {100*j_stats['success_rate']:.1f}%")

    print(f"\n📊 DARK MATTER PROFIL:")
    print(f"   ρ₀ = {rho_0_fit:.2e} M☉/kpc³")
    print(f"   r_s = {r_s_fit:.3f} kpc") 
    print(f"   γ = {gamma_fit:.3f}")

    return results

# Beispiel-Verwendung für Ihren Ursa Minor Code:
def ursa_minor_j_factor_analysis():
    """
    Beispiel-Integration in Ihren Ursa Minor Code
    """

    # Diese Werte würden aus Ihrem DataFrame kommen:
    # r_proj = deltaarcmin * 0.03  # kpc conversion
    # v_los = df.loc[members, 'vlos'].values
    # bounds = (4e6, 1e9, 0.3, 3, 0, 1.2)
    # r_pl = 0.5  # kpc

    # Vollständige Analyse inklusive J-Faktor:
    # results = analyze_dwarf_with_j_factor(
    #     r_proj=r_proj,
    #     v_los=v_los, 
    #     r_pl=r_pl,
    #     bounds=bounds,
    #     dwarf_name="Ursa Minor",
    #     distance_kpc=76,  # kpc
    #     alpha_integration=0.5,  # degrees
    #     n_bootstrap=500
    # )

    # Ergebnis-Dictionary enthält alle Informationen für weitere Analyse
    # oder Export für Indirect Detection Studies

    pass

