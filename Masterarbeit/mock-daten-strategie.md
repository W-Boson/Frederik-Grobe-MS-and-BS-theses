# Mock-Daten Kreierung für Zwerggalaxien: Komplette Strategie

## 🎯 Übersicht: Welche Parameter brauchst du?

### Tier 1: ESSENTIELL (Aus Papers)
| Parameter | Symbol | Quelle | Einheit | Effekt auf Mock-Daten |
|-----------|--------|--------|---------|----------------------|
| **Entfernung** | d | Trigonometrisch/Spektroskopie | kpc | Projizierte Größe, echte kpc-Skalen |
| **Halbmassradius** | R_h | Photometrie | arcmin / kpc | Räumliche Verteilung der Sterne |
| **Elliptizität** | ε | Photometrie | - | Flattening der Sternverteilung |
| **Positionswinkel** | PA | Photometrie | deg | Orientierung |
| **Zentrum (RA, Dec)** | α, δ | Astrometrie | deg | Wo die Sterne sind |
| **Systemic velocity** | v_sys | Spektroskopie | km/s | Mittlere Radialgeschwindigkeit |
| **Velocity dispersion** | σ_los | Spektroskopie | km/s | Breite der v_los Verteilung |
| **Metallizität [Fe/H]** | [Fe/H] | Spektroskopie | dex | Teilweise separate Populationen |
| **Alter der Sterne** | Age | CMD analyse | Gyr | Massenverteilung der Sterne |

### Tier 2: SEHR NÜTZLICH (Advanced)
| Parameter | Nutzen | Quelle |
|-----------|--------|--------|
| **Oberflächenhelligkeit-Profil** | Best-fit Plummer/King r_pl | Photometrie |
| **Metallizitäts-Gradient** | [Fe/H](r) - trennt Populationen | IFU Spektroskopie / einzelne Sterne |
| **Age-Metallicity Relation** | Ältere Sterne ≈ ärmer | Star Formation History |
| **Proper motions** | Echte 3D Kinematik (Gaia) | Gaia DR2/3 |
| **Radial velocity profile** | σ_los(R) - kennt DM Profil | Spektroskopie nach Radius |
| **Multipopulationen** | 2+ chemodynamic Komponenten | Battaglia et al., Walker et al. |

### Tier 3: OPTIONAL (Details)
| Parameter | Nutzen |
|-----------|--------|
| **Binary fraction** | Künstliche Verdoppelung von σ_los |
| **Kinematic substructure** | Rotation, Subgruppen |
| **X-ray data** | Hot DM tracers? (ultra-faint) |

---

## 📊 PRAKTISCHE UMSETZUNG: Schritt-für-Schritt

### **SCHRITT 1: Sammle Galaxie-Parameter**

Erstelle eine **Referenztabelle** mit bekannten Werten:

```python
import pandas as pd
import numpy as np

# Galaxien-Datenbank
galaxies = pd.DataFrame({
    'Galaxy': ['Ursa Minor', 'Draco', 'Carina', 'Fornax', 'Sculptor', 'Sextans'],
    
    # Strukturelle Parameter
    'd_kpc': [76, 76, 105, 147, 86, 86],  # Entfernung [kpc]
    'R_h_arcmin': [13.8, 9.67, 8.0, 10.1, 9.5, 8.2],  # Halbmassradius [arcmin]
    'R_h_pc': [320, 220, 380, 330, 280, 290],  # Halbmassradius [pc]
    'R_h_kpc': [0.32, 0.22, 0.38, 0.33, 0.28, 0.29],  # [kpc]
    'ellipticity_e': [0.34, 0.30, 0.25, 0.23, 0.32, 0.28],  # Elliptizität
    'M_V': [-9.0, -8.8, -9.43, -13.0, -11.5, -9.3],  # Absolute Magnitude
    
    # Kinematische Parameter
    'v_sys_kms': [-223.5, 290.7, -222.8, 411, 110, 226],  # Systemic velocity [km/s]
    'sigma_los_kms': [9.5, 9.1, 9.5, 18.0, 10.0, 7.5],  # σ_los [km/s]
    'sigma_los_err': [0.5, 1.2, 0.5, 1.5, 0.8, 0.6],  # Fehler [km/s]
    
    # Metallizität
    'feh_mean': [-2.09, -2.15, -2.06, -0.98, -1.62, -1.92],  # <[Fe/H]>
    'feh_sigma': [0.35, 0.40, 0.30, 0.40, 0.35, 0.25],  # σ[Fe/H]
    
    # Populationen
    'N_stars_spectro': [892, 407, 956, 500, 300, 100],  # Spektroskopisch gemessen
    'has_multipop': [True, True, True, True, True, False],  # Multiple Populationen?
    
    # Stellare Parameter
    'age_mean_Gyr': [13.0, 12.0, 13.0, 8.0, 12.0, 13.0],  # Mittleres Alter
    'age_spread': [2.0, 2.0, 3.0, 5.0, 2.0, 1.0],  # Alter-Streuung [Gyr]
})

print(galaxies)
```

**Quellen für diese Parameter:**
- **Entfernung:** Trigonometrische Parallaxe (Gaia DR3)
- **R_h:** Oberflächenhelligkeit-Profile (Coleman et al., Battaglia et al.)
- **Elliptizität:** Photometrische Messungen
- **v_sys, σ_los:** Spektroskopische Kataloge
- **[Fe/H]:** Metallizitätsmessungen (Keck/DEIMOS, etc.)
- **Alter:** Color-Magnitude Diagramm Fitting

---

### **SCHRITT 2: Räumliche Mock-Generierung**

**Nutze mehrere räumliche Profile:**

```python
def generate_mock_positions(N_stars, galaxy_params, profile_type='plummer'):
    """
    Generiert räumliche Positionen der Mock-Sterne
    
    Parameters:
    -----------
    N_stars : int
        Anzahl Mock-Sterne
    galaxy_params : dict
        Struktur-Parameter (R_h, ellipticity, PA, center)
    profile_type : str
        'plummer', 'king', 'sersic', 'exponential'
    
    Returns:
    --------
    r_proj : array [kpc]
        Projizierte Radien
    x, y : array [kpc]
        Kartesische Koordinaten
    """
    
    import numpy as np
    from scipy.special import beta as beta_func
    from scipy.stats import lognorm
    
    R_h = galaxy_params['R_h_kpc']
    ellipticity = galaxy_params['ellipticity_e']
    
    # ✓ OPTION 1: PLUMMER PROFIL (Standard für dSph)
    if profile_type == 'plummer':
        # Inverse transform sampling: r ~ (1 + u)^(-2)
        u = np.random.uniform(0, 1, N_stars)
        r_3d = R_h * (u**(-2/3) - 1)**0.5  # 3D radius
        
        # Projizierung: r_proj ~ r_3d
        cos_theta = np.random.uniform(-1, 1, N_stars)
        sin_theta = np.sqrt(1 - cos_theta**2)
        r_proj = r_3d * sin_theta
    
    # ✓ OPTION 2: KING PROFIL (für kompaktere Systeme)
    elif profile_type == 'king':
        # King Model: ρ(r) ∝ [1 + (r/r_c)²]^(-3/2)
        # mit r_c = R_h * 0.75 (Konvention)
        r_c = R_h * 0.75
        u = np.random.uniform(0, 1, N_stars)
        
        # Inverse transform für King Profile
        W_0 = 10  # Konzentrations-Parameter
        r_3d = r_c * np.sqrt((1 - (1 - u)**(2/3)) / (1 + u**(2/3)))
        r_proj = r_3d * np.sqrt(np.random.uniform(0, 1, N_stars))
    
    # ✓ OPTION 3: SERSIC PROFIL (allgemeiner)
    elif profile_type == 'sersic':
        n = 4  # Sersic index (4 ≈ de Vaucouleurs)
        u = np.random.uniform(0, 1, N_stars)
        r_proj = R_h * (-np.log(1-u))**(1/(2*n))
    
    # Wende Elliptizität an
    q = 1 - ellipticity  # Achsenverhältnis q = b/a
    theta = np.random.uniform(0, 2*np.pi, N_stars)
    
    x = r_proj * np.cos(theta) / np.sqrt(q)
    y = r_proj * np.sin(theta) * np.sqrt(q)
    
    return r_proj, x, y
```

**Welches Profil für welche Galaxie?**
- **Plummer:** Ursa Minor, Draco, Sextans (weniger konzentriert)
- **King:** Fornax (sehr konzentriert)
- **Sersic:** Carina, Sculptor (mittlere Konzentration)

---

### **SCHRITT 3: Kinematische Mock-Generierung**

**Nutze echte Jeans-Gleichung mit Galaxie-Parametern:**

```python
def generate_mock_kinematics_from_jeans(r_proj, rho_0, r_s, gamma, beta, 
                                        r_pl, sigma_los_const=None):
    """
    Generiert Mock-Geschwindigkeiten BASIEREND auf:
    1. Jeans-Modell mit echten Galaxie-Parametern
    2. Beobachtete σ_los als Skalierung
    """
    
    # ✓ METHODE 1: Nutze deine sigma_los_vectorized() Funktion
    # Berechne σ_los(r) aus Jeans-Gleichung
    sigma_los_model = sigma_los_vectorized_anisotropic(
        r_proj, rho_0, r_s, gamma, r_pl, beta_param=beta, beta_model=0
    )
    
    # ✓ METHODE 2: Skaliere mit beobachteter σ_los
    if sigma_los_const is not None:
        # Normalisiere und skaliere
        sigma_los_norm = np.mean(sigma_los_model)
        sigma_los_model = sigma_los_model * (sigma_los_const / sigma_los_norm)
    
    # ✓ METHODE 3: Generiere Geschwindigkeitsverteilung
    # v_los ~ Gauss mit σ = σ_los(r_i)
    v_los = np.zeros(len(r_proj))
    
    for i in range(len(r_proj)):
        # Jeder Stern bei r_i hat σ_los(r_i)
        sigma_i = sigma_los_model[i]
        v_los[i] = np.random.normal(v_sys, sigma_i)
    
    # ✓ METHODE 4: Berücksichtige Messfehler
    dv_los = np.random.normal(0, 2.5, len(r_proj))  # ~2.5 km/s typischer Fehler
    v_los_obs = v_los + dv_los
    
    return v_los, sigma_los_model, v_los_obs, dv_los
```

---

### **SCHRITT 4: Metallizitäts-Mock-Generierung**

**Nutze Metallizitäts-Gradienten und -Populationen:**

```python
def generate_mock_metallicities(r_proj, feh_mean, feh_sigma, 
                                has_multipop=False, feh_gradient=None):
    """
    Generiert [Fe/H] Werte für Mock-Sterne
    """
    
    # ✓ OPTION 1: Einfach - konstante Metallizität
    if not has_multipop and feh_gradient is None:
        feh = np.random.normal(feh_mean, feh_sigma, len(r_proj))
    
    # ✓ OPTION 2: Mit Gradient - [Fe/H](r)
    elif feh_gradient is not None:
        # Typisch: dMetallizität ≈ -0.1 dex / kpc (für große dSph)
        feh_center = np.random.normal(feh_mean, feh_sigma * 0.5)
        feh = feh_center + feh_gradient * r_proj + np.random.normal(0, feh_sigma, len(r_proj))
    
    # ✓ OPTION 3: Multiple Populationen - ZWEI KOMPONENTEN
    elif has_multipop:
        # Z.B. wie in Ursa Minor: Metal-rich + Metal-poor
        N_total = len(r_proj)
        N_rich = int(0.4 * N_total)  # 40% metal-rich
        N_poor = N_total - N_rich     # 60% metal-poor
        
        # Metal-rich: zentraler, höher [Fe/H]
        r_rich_indices = np.argsort(r_proj)[:N_rich]
        feh = np.zeros(N_total)
        feh[r_rich_indices] = np.random.normal(-1.5, 0.3, N_rich)
        feh[~np.isin(np.arange(N_total), r_rich_indices)] = np.random.normal(-2.3, 0.3, N_poor)
        
        # Permutiere wieder
        feh = feh[np.random.permutation(N_total)]
    
    # Fehler
    dfeh = np.random.normal(0, 0.15, len(r_proj))
    feh_obs = feh + dfeh
    
    return feh, feh_obs, dfeh
```

---

### **SCHRITT 5: Alter & Stellare Massenverteilung**

```python
def generate_mock_ages(N_stars, age_mean, age_spread, profile_type='uniform'):
    """
    Generiert Stern-Alter basierend auf Galaxy-Alter
    """
    
    if profile_type == 'uniform':
        # Alle Sterne gleiche Altersverteilung
        ages = np.random.normal(age_mean, age_spread, N_stars)
        ages = np.clip(ages, 0.5, 13.5)  # 0.5-13.5 Gyr
    
    elif profile_type == 'burst':
        # Mehrere Sternentstehungs-Episoden
        # Z.B. erste 50% bei 12 Gyr, zweite 50% bei 5 Gyr
        ages = np.zeros(N_stars)
        ages[:N_stars//2] = np.random.normal(12.0, 1.0, N_stars//2)
        ages[N_stars//2:] = np.random.normal(5.0, 1.5, N_stars - N_stars//2)
    
    elif profile_type == 'gradient':
        # Ältere Sterne im Zentrum (häufig in dSph!)
        # Nutze r_proj um Alters-Gradient zu erzeugen
        r_norm = r_proj / np.max(r_proj)
        ages = age_mean - (age_mean - 8) * r_norm + np.random.normal(0, age_spread, N_stars)
    
    return ages
```

---

### **SCHRITT 6: KOMPLETTE MOCK-GENERIERUNG**

```python
def create_complete_mock_dataset(galaxy_name, galaxy_params, 
                                 N_stars_mock=500, 
                                 dm_params=None,
                                 seed=42):
    """
    Vollständige Mock-Daten-Generierung für eine Galaxie
    
    Input:
    ------
    galaxy_name : str
        Galaxie Name ('Ursa Minor', 'Draco', etc.)
    galaxy_params : dict
        Strukturelle + kinematische Parameter
    N_stars_mock : int
        Anzahl Mock-Sterne
    dm_params : dict
        DM-Parameter (rho_0, r_s, gamma, beta)
    seed : int
        Random seed für Reproduzierbarkeit
    
    Returns:
    --------
    mock_catalog : dict
        Complete Mock-Catalog mit allen Parametern
    """
    
    np.random.seed(seed)
    
    # SCHRITT 1: Räumliche Verteilung
    r_proj, x, y = generate_mock_positions(
        N_stars_mock, 
        galaxy_params, 
        profile_type='plummer'
    )
    
    # SCHRITT 2: Kinematik (Jeans)
    if dm_params is not None:
        v_los, sigma_los_true, v_los_obs, dv_los = generate_mock_kinematics_from_jeans(
            r_proj, 
            rho_0=dm_params['rho_0'],
            r_s=dm_params['r_s'],
            gamma=dm_params['gamma'],
            beta=dm_params.get('beta', 0),
            r_pl=galaxy_params.get('R_h_kpc', 0.3),
            sigma_los_const=galaxy_params['sigma_los_kms']
        )
    
    # SCHRITT 3: Metallizität
    feh, feh_obs, dfeh = generate_mock_metallicities(
        r_proj,
        feh_mean=galaxy_params['feh_mean'],
        feh_sigma=galaxy_params['feh_sigma'],
        has_multipop=galaxy_params.get('has_multipop', False)
    )
    
    # SCHRITT 4: Alter
    ages = generate_mock_ages(
        N_stars_mock,
        age_mean=galaxy_params.get('age_mean_Gyr', 12),
        age_spread=galaxy_params.get('age_spread', 2),
        profile_type='uniform'
    )
    
    # SCHRITT 5: Zusammenstellen als DataFrame
    mock_catalog = pd.DataFrame({
        'ID': np.arange(N_stars_mock),
        'r_proj_kpc': r_proj,
        'x_kpc': x,
        'y_kpc': y,
        'v_los_true_kms': v_los,
        'v_los_obs_kms': v_los_obs,
        'dv_los_kms': dv_los,
        'feh_true': feh,
        'feh_obs': feh_obs,
        'dfeh': dfeh,
        'age_Gyr': ages,
        'sigma_los_model_kms': sigma_los_true
    })
    
    return mock_catalog
```

---

## 🎯 KONKRETE BEISPIELE

### Beispiel 1: Ursa Minor Mock-Daten

```python
# Ursa Minor Parameter
umi_params = {
    'd_kpc': 76,
    'R_h_kpc': 0.32,
    'ellipticity_e': 0.34,
    'v_sys_kms': -223.5,
    'sigma_los_kms': 9.5,
    'feh_mean': -2.09,
    'feh_sigma': 0.35,
    'has_multipop': True,
    'age_mean_Gyr': 13.0
}

# DM Parameter (z.B. aus Fit)
dm_params_umi = {
    'rho_0': 6.4e7,  # M_sun/kpc^3
    'r_s': 0.7,      # kpc
    'gamma': 1.0,    # Slope
    'beta': 0.0      # Isotrop
}

# Erstelle Mock-Daten
mock_umi = create_complete_mock_dataset(
    'Ursa Minor',
    umi_params,
    N_stars_mock=892,  # Wie echte Daten
    dm_params=dm_params_umi,
    seed=42
)

print(f"✓ Erstellt: {len(mock_umi)} Mock-Sterne für Ursa Minor")
print(f"  σ_los(mock) = {mock_umi['v_los_obs_kms'].std():.2f} km/s")
print(f"  <[Fe/H]>(mock) = {mock_umi['feh_obs'].mean():.2f} dex")
```

---

## 📋 PARAMETERLISTE ZUM SAMMELN

Erstelle für JEDE Galaxie folgende Informationen:

```
STRUKTURELLE PARAMETER:
- Entfernung [kpc]
- Halbmassradius [kpc]
- Elliptizität
- Oberflächenhelligkeit-Profil (Plummer? King?)
- Position am Himmel (RA, Dec)
- Positionswinkel

KINEMATISCHE PARAMETER:
- Systemic velocity v_sys [km/s]
- σ_los [km/s]
- σ_los(r) - Radiales Profil falls vorhanden
- Rotation? (typischerweise keine in dSph!)

CHEMISCHE PARAMETER:
- <[Fe/H]>
- σ[Fe/H]
- Metallizitäts-Gradient?
- Multiple Populationen (metal-rich/poor)?

STELLARE PARAMETER:
- Mittleres Stern-Alter [Gyr]
- Altersverteilung
- Star Formation History
- Typische Sternmassen

OBSERVATORISCHE PARAMETER:
- Anzahl spektroskopischer Sterne
- Typische Messfehler (σ_v, σ[Fe/H], σ Parallaxe)
- Kontaminations-Rate
```

---

## ✅ GUTER WORKFLOW

1. **Sammle echte Galaxie-Parameter** aus den Papern
2. **Generiere räumliche Mock-Positionen** mit gemessenen Profilen
3. **Zeichne v_los von Jeans-Modell** mit ECHTEN DM-Parametern
4. **Addiere Messfehler** wie in echten Beobachtungen
5. **Fitte Mock-Daten** mit deinem Code
6. **Vergleiche Fit-Ergebnisse mit Input** → Messgenauigkeit quantifizieren!

Dies erlaubt dir zu testen:
- ✓ Bias in deinem Jeans-Fit?
- ✓ Effekt von Anisotropie β?
- ✓ Wie viele Sterne brauchst du für gute Constrains?
- ✓ Robustheit gegen Kontaminanten?
