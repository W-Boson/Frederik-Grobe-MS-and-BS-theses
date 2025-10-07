# J-FAKTOR BERECHNUNG FÜR DARK MATTER ANNIHILATION
# THEORETISCHE GRUNDLAGEN UND PRAKTISCHE IMPLEMENTIERUNG
# 
# Basierend auf Chang & Necib (2021) "Dark matter density profiles in dwarf galaxies"
# =============================================================================

## PHYSIKALISCHE GRUNDLAGEN

### 1. Der astrophysikalische J-Faktor

Der J-Faktor quantifiziert die erwartete Stärke des Dark Matter Annihilation-Signals aus einer Zwerggalaxie:

```
J = ∫∫ ρ²(l) dΩ dl
```

Wobei:
- ρ(l) = Dark Matter Dichte entlang der Sichtlinie l
- dΩ = Raumwinkelelement
- Integration über Sichtlinie und Raumwinkel

### 2. Koordinatensystem und Geometrie

Für sphärisch symmetrische DM-Profile in Zwerggalaxien:

```
r = √(s² + R²)
```

Wobei:
- r = 3D Galactocentric radius
- s = Line-of-sight coordinate  
- R = Projected radius

### 3. J-Faktor Integral in Zylinderkoordinaten

```
J(< α) = ∫₀^(α) ∫₀^(2π) ∫₋∞^∞ ρ²(√(s² + R²)) ds R dR dφ
```

Vereinfachung für Rotationssymmetrie:
```
J(< R_max) = 2π ∫₀^(R_max) R ∫₋∞^∞ ρ²(√(s² + R²)) ds dR
```

### 4. Generalized NFW (gNFW) Profil

Das verwendete Dark Matter Dichteprofil:

```
ρ(r) = ρ₀ / [(r/r_s)^γ (1 + r/r_s)^(3-γ)]
```

Parameter:
- ρ₀ = Normalization density [M☉/kpc³]
- r_s = Scale radius [kpc]  
- γ = Inner slope parameter (0=cored, 1=NFW)

### 5. Einheitenkonversion

Von astrophysikalischen zu Teilchenphysik-Einheiten:

```
1 M☉ = 1.115 × 10⁵⁷ GeV/c²
1 kpc = 3.086 × 10²¹ cm
```

J-Faktor Einheiten: [GeV²/cm⁵]

## NUMERISCHE IMPLEMENTIERUNG

### 1. Line-of-sight Integration

```python
@njit(fastmath=True, cache=True)
def j_factor_los_integrand(s, R, rho_0, r_s, gamma):
    r_3d = np.sqrt(s*s + R*R)
    rho = gnfw_density(r_3d, rho_0, r_s, gamma)
    return rho * rho

def integrate_los(R, rho_0, r_s, gamma, s_max=10.0, N_s=200):
    s_points = np.linspace(-s_max, s_max, N_s)
    integrand = [j_factor_los_integrand(s, R, rho_0, r_s, gamma) for s in s_points]
    return np.trapz(integrand, s_points)
```

### 2. Radiale Integration

```python
def compute_j_factor_angular(R_max, rho_0, r_s, gamma, distance_kpc, alpha_max):
    # Konvertiere Winkel zu projiziertem Radius
    R_effective = min(R_max, distance_kpc * np.tan(np.radians(alpha_max)))
    
    # Radiales Grid
    R_points = np.linspace(0.001, R_effective, N_R)
    
    # Berechne J(R) für jedes R
    J_profile = []
    for R in R_points:
        J_R = integrate_los(R, rho_0, r_s, gamma)
        J_profile.append(J_R)
    
    # Integriere über Ringe: 2π ∫ J(R') R' dR'
    integrand_R = np.array(J_profile) * R_points
    J_total = 2 * np.pi * np.trapz(integrand_R, R_points)
    
    return J_total
```

### 3. Optimierte Numba-Version

```python
@njit(fastmath=True, cache=True, parallel=True)
def compute_j_factor_profile_fast(R_array, rho_0, r_s, gamma, s_max=10.0, N_s=200):
    J_profile = np.empty(len(R_array))
    
    for i in prange(len(R_array)):
        R = R_array[i]
        
        # Line-of-sight Integration
        s_points = np.linspace(-s_max, s_max, N_s)
        integrand = np.empty(N_s)
        
        for j in range(N_s):
            r_3d = np.sqrt(s_points[j]**2 + R**2)
            rho = rho_0 / ((r_3d/r_s)**gamma * (1 + r_3d/r_s)**(3-gamma))
            integrand[j] = rho * rho
            
        J_profile[i] = np.trapz(integrand, s_points)
    
    return J_profile
```

## UNSICHERHEITSPROPAGATION

### 1. Bootstrap Resampling

```python
def j_factor_uncertainty_propagation(r_proj, v_los, bounds, n_bootstrap=1000):
    J_factors = []
    
    for i in range(n_bootstrap):
        # Bootstrap sample
        indices = np.random.choice(len(r_proj), size=len(r_proj), replace=True)
        r_boot = r_proj[indices] 
        v_boot = v_los[indices]
        
        # Fit DM parameters
        res = fit_dark_matter(r_boot, v_boot, bounds)
        
        if res.success:
            rho_0, r_s, gamma = to_physical_space(res.x)
            
            # Compute J-factor
            J = compute_j_factor_angular(rho_0, r_s, gamma, ...)
            J_factors.append(np.log10(J))
    
    return {
        'log10_J_median': np.median(J_factors),
        'log10_J_std': np.std(J_factors), 
        'log10_J_16_percentile': np.percentile(J_factors, 16),
        'log10_J_84_percentile': np.percentile(J_factors, 84)
    }
```

### 2. Konfidenzintervalle

```python
# 68% Konfidenzintervall (1σ)
uncertainty_lower = median - percentile_16
uncertainty_upper = percentile_84 - median

# 95% Konfidenzintervall (2σ)  
uncertainty_95_lower = median - percentile_2_5
uncertainty_95_upper = percentile_97_5 - median
```

## LITERATURVERGLEICH

### Chang & Necib (2021) Referenzwerte

Wichtige Zwerggalaxien für Indirect Detection:

| Dwarf        | log₁₀(J) [GeV²/cm⁵] | Uncertainty | N_stars |
|--------------|---------------------|-------------|---------|
| Ursa Major II| 19.42              | +0.44/-0.42 | 20      |
| Segue 1      | 19.36              | +0.32/-0.35 | 70      |
| Ursa Minor   | 18.93              | +0.19/-0.27 | 313     |
| Draco        | 18.84              | +0.13/-0.12 | 292     |
| Sculptor     | 18.54              | +0.05/-0.06 | 1365    |

### Vergleichsmetriken

```python
def compare_with_literature(our_log10_J, lit_log10_J, our_uncertainty, lit_uncertainty):
    difference = our_log10_J - lit_log10_J
    
    # Kombinierte Unsicherheit
    combined_uncertainty = np.sqrt(our_uncertainty**2 + lit_uncertainty**2)
    
    # Z-Score für statistische Signifikanz
    z_score = abs(difference) / combined_uncertainty
    
    if z_score < 1:
        agreement = "Ausgezeichnet"
    elif z_score < 2:  
        agreement = "Gut"
    elif z_score < 3:
        agreement = "Moderat"
    else:
        agreement = "Signifikante Abweichung"
        
    return difference, z_score, agreement
```

## INTEGRATION IN BESTEHENDE CODES

### 1. Mock-Data Analyse

```python
# In fit_mock_sample() nach erfolgreichem Fit:
if res.success:
    rho_0_fit, r_s_fit, gamma_fit = to_physical_space(res.x)
    
    # J-factor calculation
    j_result = compute_j_factor_angular(
        R_max=3.0, rho_0=rho_0_fit, r_s=r_s_fit, gamma=gamma_fit,
        alpha_max=0.5, distance_kpc=50
    )
    
    # Add to CSV output
    csv_row.update({
        'log10_J_point': j_result['log10_J'],
        'J_factor_GeV2_cm5': j_result['J_factor']
    })
```

### 2. Ursa Minor Analyse

```python
# Nach DM profile fit:
if res.success:
    # Ursa Minor parameters
    distance_kpc = 76  # Literature value
    integration_angle = 0.5  # degrees
    
    # Full J-factor analysis with uncertainties
    j_results = analyze_dwarf_with_j_factor(
        r_proj, v_los, r_pl, bounds,
        dwarf_name="Ursa Minor",
        distance_kpc=distance_kpc,
        alpha_integration=integration_angle,
        n_bootstrap=500
    )
    
    # Compare with Chang & Necib
    literature_log10_J = 18.93
    our_log10_J = j_results['j_factor_stats']['log10_J_median']
    
    print(f"Literature: {literature_log10_J:.2f}")
    print(f"Our result: {our_log10_J:.2f}")
    print(f"Difference: {our_log10_J - literature_log10_J:.2f}")
```

## PERFORMANCE-OPTIMIERUNG

### 1. Adaptive Integration

```python
def adaptive_integration_limits(r_s, gamma):
    # Optimize integration limits based on profile parameters
    if gamma < 0.5:  # Cored profiles
        s_max = 8 * r_s
        N_s = 150
    else:  # Cuspy profiles  
        s_max = 12 * r_s
        N_s = 200
    return s_max, N_s
```

### 2. Parallel Processing

```python
@njit(parallel=True)
def compute_j_factors_batch(parameter_array):
    results = np.empty(len(parameter_array))
    
    for i in prange(len(parameter_array)):
        rho_0, r_s, gamma = parameter_array[i]
        results[i] = compute_j_factor_angular(rho_0, r_s, gamma, ...)
    
    return results
```

### 3. Caching für wiederholte Berechnungen

```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_j_factor_computation(rho_0, r_s, gamma, R_max, distance):
    return compute_j_factor_angular(rho_0, r_s, gamma, R_max, distance)
```

## VALIDIERUNG UND TESTS

### 1. Analytische Test-Cases

```python
def test_nfw_profile():
    # NFW profile (gamma=1) analytical check
    rho_0, r_s, gamma = 1e7, 1.0, 1.0
    
    # Numerical integration
    J_numerical = compute_j_factor_angular(rho_0, r_s, gamma, ...)
    
    # Compare with known analytical results for NFW
    # (wenn verfügbar)
```

### 2. Konvergenz-Tests

```python
def convergence_test(rho_0, r_s, gamma):
    N_s_values = [50, 100, 200, 400]
    J_values = []
    
    for N_s in N_s_values:
        J = compute_j_factor_angular(..., N_s=N_s)
        J_values.append(J)
    
    # Check convergence
    relative_change = abs(J_values[-1] - J_values[-2]) / J_values[-1]
    print(f"Convergence: {relative_change:.4f}")
```

## ANWENDUNG AUF INDIRECT DETECTION

### 1. Constraint Berechnung

Die Limits auf Dark Matter Annihilation cross-section:

```
<σv> < (8πM²_DM)⁻¹ × Φ_γ^UL / J × (dN_γ/dE)⁻¹
```

Wobei:
- Φ_γ^UL = Upper limit auf gamma-ray flux
- J = Astrophysikalischer J-Faktor  
- dN_γ/dE = Gamma-ray spectrum pro Annihilation

### 2. Sensitivität verschiedener Zwerggalaxien

```python
def compute_sensitivity(J_factor, background_level, observation_time):
    # Simplified sensitivity estimate
    signal_to_noise = J_factor / np.sqrt(background_level * observation_time)
    return signal_to_noise

def rank_dwarfs_by_sensitivity(dwarf_j_factors):
    sensitivities = {}
    for dwarf, J in dwarf_j_factors.items():
        sensitivity = compute_sensitivity(J, background=1e-12, time=100)
        sensitivities[dwarf] = sensitivity
    
    return sorted(sensitivities.items(), key=lambda x: x[1], reverse=True)
```

## FAZIT UND AUSBLICK

Die J-Faktor Berechnung ist essentiell für:

1. **Indirect Detection Constraints**: Quantifizierung der erwarteten DM-Signalstärke
2. **Literaturvergleich**: Validierung der Jeans-Modelling Ergebnisse  
3. **Target Selection**: Identifizierung der vielversprechendsten Zwerggalaxien
4. **Systematische Studien**: Verständnis der Abhängigkeit von Modellannahmen

Die Implementation ermöglicht:
- Robuste Unsicherheitspropagation
- Vergleich mit etablierten Referenzwerten
- Integration in bestehende Analyse-Pipelines
- Performance-optimierte Berechnungen

**Nächste Schritte:**
- Anwendung auf vollständige Mock-Kataloge  
- Vergleichsstudien verschiedener DM-Profile
- Integration in gamma-ray Datenanalyse
- Entwicklung adaptiver Integrationsmethoden