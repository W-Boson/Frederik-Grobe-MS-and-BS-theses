# Ausführliche Anleitung: Mock-Daten Workflow

## 🎯 Überblick: 3-Schritt Architektur

```
SCHRITT 1: EnhancedPlummer.py (Model-Definition)
        ↓ [Stores all galaxy parameters + DM model]
        
SCHRITT 2: create_complete_mock_catalog.py (Main Workflow)
        ↓ [Orchestriert alles]
        ├─→ Rejection Sampling via star_sampler
        └─→ Post-Processing via mock_data_postprocessing.py
        
SCHRITT 3: mock_data_postprocessing.py (Detail-Transformationen)
        ↓ [Macht echte Daten aus rohen Samples]
```

---

# 1️⃣ ENHANCED PLUMMER - Model-Definition

**File:** `EnhancedPlummer.py`

**Zweck:** Speichert ALLE Galaxie-Parameter und definiert die Physics

## Struktur der `__init__()` Methode

```python
class EnhancedModel:
    def __init__(self,
        # Basis-Parameter (Tier 0)
        rho0=1e7,        # ρ₀ - gNFW Zentraldichte [M☉/kpc³]
        rs=1.0,          # r_s - gNFW Skalenradius [kpc]
        gamma=1.0,       # γ - gNFW Inner Slope
        rstar=1.0,       # r* - Plummer Halblichtradius [kpc]
        beta=0.0,        # β - Geschwindigkeits-Anisotropie
        
        # Tier 1: Struktur & Geometrie
        ellipticity=0.0, # ε = 1 - b/a (0=kreisförmig)
        PA=0.0,          # Position Angle [deg] (Rotations-Winkel)
        inclination=90.0,# Inklination [deg] (90=face-on)
        distance_kpc=80.0,
        v_sys=0.0,       # Systemic velocity [km/s]
        
        # Tier 2: Chemische Populationen
        has_multipop=False,
        frac_metal_rich=0.4,    # Anteil metal-reicher Sterne
        feh_mean_rich=-1.5,     # [Fe/H] der metal-reichen
        feh_mean_poor=-2.3,     # [Fe/H] der metal-armen
        feh_sigma=0.3,          # Streuung [dex]
        scale_rich=0.5,         # r_pl Ratio für rich-Pop
        feh_gradient=0.0,       # d[Fe/H]/dr [dex/kpc]
        
        # Tier 3: Binaries & Kontaminanten
        f_binary=0.0,           # Anteil Binaries
        v_binary_rms=3.0,       # Binary RMS-Geschwindigkeit
        f_contaminant=0.0,      # Anteil Kontaminanten
        
        # Sampling limits
        rlim=10.0,  vlim=30.0
    ):
```

### Was speichert `__init__`?

```
✓ Alle DM-Parameter (rho0, rs, gamma, beta)
✓ Struktur-Parameter (ellipticity, PA, inclination, distance)
✓ Chemie-Parameter (multipop, [Fe/H] Werte)
✓ Konterminanten-Parameter (binary, contaminant fractions)
✓ Sampling-Limits (rlim, vlim)
```

## Wichtige Methoden in EnhancedPlummer

### 1. `nu(r)` - Sternendichte

```python
def nu(self, r):
    """Plummer density profile (optional mit Multipop)"""
    
    if not self.has_multipop:
        # Standard Plummer-Profil
        return (1 + (r/self.rstar)**2)**(-2.5)
    else:
        # ZWEI Komponenten
        r_rich = self.rstar * self.scale_rich      # ← Kompaktere rich-Pop
        r_poor = self.rstar                         # ← Ausgedehntere poor-Pop
        
        nu_rich = (1 + (r/r_rich)**2)**(-2.5)
        nu_poor = (1 + (r/r_poor)**2)**(-2.5)
        
        return (self.frac_metal_rich * nu_rich + 
                (1 - self.frac_metal_rich) * nu_poor)
```

**Was macht das?**
- Wenn `has_multipop=False`: **Einfaches Plummer-Profil**
- Wenn `has_multipop=True`: **Zwei räumlich unterschiedliche Komponenten**
  - Metal-rich Sterne: Konzentrierter (r_pl * scale_rich)
  - Metal-poor Sterne: Ausgedehnter (r_pl)

### 2. `rho_gNFW(r)` - DM-Dichte

```python
def rho_gNFW(self, r):
    """generalisiertes NFW Profil"""
    x = r/self.rs
    return self.rho0 * x**(-self.gamma) * (1 + x)**(self.gamma - 3)
```

**Physik:**
- Bei r → 0: Verhalten wie r^(-γ)
  - γ=0: Isothermes Kern (cored)
  - γ=1: NFW cusp
  - γ>1: Steilere Cusps

### 3. `_sigma2_r_scalar(r)` - Radiale Geschwindigkeitsdispersion

```python
def _sigma2_r_scalar(self, r_i):
    """Jeans-Integration für σᵣ²"""
    R_MAX = 16*self.rstar  # Integration bis 16 × Halblichtradius
    
    # Integration der Jeans-Gleichung
    integrand = [M_enc(r) * nu(r) * r^(2β) / r² für r in r_i...R_MAX]
    
    return ∫integrand / [nu(r_i) * r_i^(2β)]
```

**Was passiert:**
1. Definiert Integrationsgrenzen [r_i, 16×r_pl]
2. Integriert Jeans-Gleichung numerisch
3. Speichert Ergebnis in `sigma2_r_interp` (Interpolation)

### 4. `DF(X, V)` - Distribution Function

```python
def DF(self, X, V):
    """Distribution Function für Rejection Sampling"""
    
    # Input: X=[r], V=[vr, vt]
    # Output: f(r, vr, vt) ∝ exp(-vr²/2σᵣ² - vt²/2σᵤ²) × ν(r)
    
    # Checke ob Fluchtgeschwindigkeit überschritten
    if vr² + vt² > v_esc²(r):
        return 0.0
    
    # Berechne Gaußsian in Geschwindigkeit × Dichte
    return norm * exp(-vr²/2σᵣ² - vt²/2σᵤ²)
```

**Warum ist das wichtig?**
- Das ist die **exakte Wahrscheinlichkeitsdichte**, aus der StarSampler samplet
- **Sterne folgen dieser Verteilung** im Phasenraum

---

# 2️⃣ CREATE_COMPLETE_MOCK_CATALOG - Main Orchestrator

**File:** `create_complete_mock_catalog.py`

**Zweck:** Orchestriert ALLE 4 Schritte zum Erstellen der kompletten Mock-Daten

## Workflow in `create_complete_mock_catalog()`

### SCHRITT 1: Erstelle EnhancedPlummer Model

```python
# Nimm alle galaxy_params und dm_params
model = EnhancedModel(
    rho0=dm_params['rho_0'],           # DM
    rs=dm_params['r_s'],               # DM
    gamma=dm_params['gamma'],          # DM
    beta=dm_params.get('beta', 0.0),   # Anisotropie
    rstar=galaxy_params['R_h_kpc'],    # Sternendichte
    ellipticity=galaxy_params.get('ellipticity_e', 0.0),
    # ... alle anderen Parameter
)
```

**Result:** Ein `EnhancedModel` Objekt mit allen Physics

### SCHRITT 2: Rejection Sampling

```python
# Nutze StarSampler's Rejection Sampling
x, y, z, vx, vy, vz = star_sampler.rejection_sample(
    model,              # Das EnhancedModel Objekt
    samplesize=N_stars_target,
    r_vr_vt=True        # Gib aus: r, vr, vt (später zu x,y,z,vx,vy,vz)
)
```

**Was passiert hier?**

1. **Sampling-Raum definieren:**
   - Spatial: r ∈ [0, rlim]
   - Radial velocity: vr ∈ [0, vlim]
   - Tangential velocity: vt ∈ [0, vlim]

2. **Rejection Sampling Algorithm:**
   ```
   repeat:
       Ziehe zufällig (r, vr, vt) aus [0,rlim] × [0,vlim]²
       Ziehe u ~ Uniform(0,1)
       if u < DF(r, vr, vt) / DF_max:
           ✓ Accept! (Stern wird in Sample aufgenommen)
       else:
           ✗ Reject! (Versuche neuen)
   ```

3. **Output:**
   - `(x, y, z)`: 3D kartesische Positionen [kpc]
   - `(vx, vy, vz)`: 3D kartesische Geschwindigkeiten [km/s]
   - **Diese sind noch REIN (keine Fehler, keine Binaries, keine Kontaminanten)**

### SCHRITT 3a: Berechne 3D Radius

```python
r_3d = np.sqrt(x**2 + y**2 + z**2)  # Für spätere Metallizitäts-Zuweisung
```

---

# 3️⃣ MOCK_DATA_POSTPROCESSING - Detail-Transformationen

**File:** `mock_data_postprocessing.py`

**Zweck:** Nimmt rohe Samples und macht realistische beobachtete Daten draus

## Schritt 3a: `apply_ellipticity()`

```python
def apply_ellipticity(x, y, z, ellipticity, PA_deg, inclination_deg):
    """Wende Elliptizität und Inklination an"""
    
    # Input: Sphärische Koordinaten
    # Output: Projizierte, elliptische Koordinaten
    
    PA = PA_deg in Radians
    inc = inclination_deg in Radians
    q = 1 - ellipticity  # Achsenverhältnis
    
    # Schritt 1: Rotation um z-Achse (Position Angle)
    x_rot = x * cos(PA) - y * sin(PA)
    y_rot = x * sin(PA) + y * cos(PA)
    
    # Schritt 2: Stauchung in y-Richtung (Elliptizität)
    y_ellip = y_rot * q  # ← Macht elliptisches Profil
    
    # Schritt 3: Rotation um x-Achse (Inklination)
    y_proj = y_ellip * cos(inc) - z * sin(inc)
    z_proj = y_ellip * sin(inc) + z * cos(inc)
    
    return x_rot, y_proj, z_proj
```

**Beispiel für Ursa Minor:**
- `ellipticity_e = 0.34` → q = 0.66 (relativ flach!)
- `PA_deg = 45°` → Ellipse rotiert 45° von x-Achse
- `inclination_deg = 75°` → Stark gekippt (fast edge-on)

### Geometrie-Intuition:

```
OHNE Elliptizität:         MIT Elliptizität + Inklination:
    (Face-on)              (Schräg von oben betrachtet)
    
      *                         ╱╱
     * *                       ╱  ╱
    *   *                     ╱  ╱  (elliptische Scheibe,
    * * *         →          ╱╱╱    gekippt)
    *   *                   
     * *                    
      *                     
```

## Schritt 3b: `assign_metallicities()`

```python
def assign_metallicities(r_3d, has_multipop, frac_metal_rich, ...):
    """Weise [Fe/H] Werte zu"""
    
    N_stars = len(r_3d)
    
    if has_multipop:
        # ZWEI POPULATIONEN
        N_rich = int(frac_metal_rich * N_stars)  # z.B. 40%
        
        # Sortiere nach Radius
        indices_sorted = argsort(r_3d)
        
        # Metal-rich: die INNERSTEN Sterne
        rich_indices = indices_sorted[:N_rich]
        poor_indices = indices_sorted[N_rich:]
        
        # Ziehe aus Gaußverteilungen
        feh[rich_indices] = Normal(feh_mean_rich, feh_sigma)
        feh[poor_indices] = Normal(feh_mean_poor, feh_sigma)
        population[rich_indices] = 1
        population[poor_indices] = 0
    else:
        # EINE POPULATION mit Gradient
        feh = feh_mean_poor + feh_gradient * r_3d + Noise
```

**Für Ursa Minor (Multipop=True):**
- 40% metal-rich Sterne: [Fe/H] ≈ -1.5 dex, R < R_pl
- 60% metal-poor Sterne: [Fe/H] ≈ -2.3 dex, R > R_pl

**Physikalische Intuition:**
- Ältere (metal-poor) Sterne: Großer Halo
- Jüngere (metal-rich) Sterne: Konzentrierter Kern

## Schritt 3c: `add_binary_motion()`

```python
def add_binary_motion(vx, vy, vz, f_binary, v_binary_rms):
    """Addiere Binary-Geschwindigkeitsversätze"""
    
    N_binary = int(f_binary * N_stars)  # z.B. 5% Binaries
    
    # Wähle zufällig N_binary Sterne
    binary_indices = random.choice(N_stars, N_binary)
    
    # Addiere zufällige RMS-Geschwindigkeit
    for i in binary_indices:
        v_add = Normal(0, v_binary_rms)  # 3D Gaußsian
        vx[i] += v_add[0]
        vy[i] += v_add[1]
        vz[i] += v_add[2]
    
    return vx, vy, vz, is_binary
```

**Effekt:**
- 5% der Sterne bekommen **zufällige +3 km/s Abweichung** (typical binary velocity)
- **Verbreitert die σ_los-Verteilung!**
- Jeans-Analyse würde **größere DM-Massen ableiten** (wenn man die Binaries nicht entfernt)

## Schritt 3d: `add_contaminants()`

```python
def add_contaminants(x, y, z, vx, vy, vz, feh, f_contaminant, rlim, vlim):
    """Füge MW-Hintergrund Kontaminanten hinzu"""
    
    N_cont = int(f_contaminant * N_stars)  # z.B. 10% Kontaminanten
    
    # GENERIERE Kontaminanten uniform im Raum
    r_cont = Uniform(0, rlim)              # Räumlich uniform
    theta_cont = arccos(Uniform(-1, 1))    # Sphärisch
    phi_cont = Uniform(0, 2π)
    
    x_cont = r_cont * sin(theta) * cos(phi)
    y_cont = r_cont * sin(theta) * sin(phi)
    z_cont = r_cont * cos(theta)
    
    # GESCHWINDIGKEIT: höhere Dispersion (MW Halo)
    sigma_cont = vlim * 0.5  # ← Viel größer!
    vx_cont = Normal(0, sigma_cont)
    vy_cont = Normal(0, sigma_cont)
    vz_cont = Normal(0, sigma_cont)
    
    # METALLIZITÄT: MW-ähnlich
    feh_cont = Normal(-0.8, 0.3)  # ← Viel metallreicher!
    
    # Kombiniere
    x_all = concatenate([x_members, x_cont])
    is_member = [True]*N_stars + [False]*N_cont
```

**Kontaminanten-Charakteristika:**
- **Räumlich:** Gleichmäßig im ganzen Sampling-Volumen (nicht konzentriert wie dSph)
- **Kinematik:** Sehr hohe σ (30 km/s vs. 10 km/s für dSph!)
- **[Fe/H]:** Viel höher als dSph (-0.8 vs. -2.0)

**Warum ist das wichtig?**
- Jeans-Analyse braucht **Membership-Cuts** um diese Kontaminanten zu entfernen!
- Wenn man die nicht entfernt: **σ_los wird overestimiert** → DM-Masse zu groß

## Schritt 3e: Systemic Velocity

```python
vz += model.v_sys  # Addiere systemic velocity (z.B. -223.5 km/s für UMi)
```

## Schritt 3f: `add_observational_errors()`

```python
def add_observational_errors(vz, feh, v_los_err_mean=2.5, feh_err_mean=0.15):
    """Addiere realistische Messfehler"""
    
    dv_los = Normal(0, v_los_err_mean)  # ← Typisch 2.5 km/s
    dfeh = Normal(0, feh_err_mean)      # ← Typisch 0.15 dex
    
    v_los_obs = vz + dv_los
    feh_obs = feh + dfeh
    
    return v_los_obs, feh_obs, dv_los, dfeh
```

**Was simuliert das?**
- **Spektrograph-Fehler** (KECK, VLT, etc.)
- **Unsicherheiten in [Fe/H] Bestimmung** (aus Spektral-Indizes)

---

# 4️⃣ SCHRITT 4: DataFrame erstellen

```python
mock_catalog = pd.DataFrame({
    'ID': ID,
    'x_kpc', 'y_kpc', 'z_kpc': Positionen
    'r_3d_kpc': 3D Radius
    'r_proj_kpc': Projizierte Radius
    
    'vx_true_kms', 'vy_true_kms', 'vz_true_kms': WAHRHEITS-Werte
    'v_los_true_kms': = vz_true
    
    'v_los_obs_kms': v_los mit Fehlern (→ DEIN JEANS-CODE NUTZT DIESE!)
    'dv_los_kms': Fehler
    
    'feh_true': [Fe/H] ohne Fehler
    'feh_obs': [Fe/H] mit Fehlern
    'dfeh': Fehler
    
    'is_member': Flag (True=dSph Member, False=Kontaminant)
    'is_binary': Flag (True=Binary)
    'population': Population ID (0=metal-poor, 1=metal-rich, -1=contaminant)
})
```

---

# 🔄 Kompletter Datenfluss

```
EnhancedPlummer.__init__()
    ↓ [Speichert alle Parameter]

create_complete_mock_catalog()
    ├─ SCHRITT 1: model = EnhancedModel(...)
    ├─ SCHRITT 2: x,y,z,vx,vy,vz = star_sampler.rejection_sample(model)
    │            [Reine Phasenraum-Samples aus Distribution Function]
    │
    ├─ SCHRITT 3: Post-Processing
    │   ├─ 3a) apply_ellipticity(x,y,z) → projizierte Koordinaten
    │   ├─ 3b) assign_metallicities(r_3d) → [Fe/H] + population
    │   ├─ 3c) add_binary_motion(vx,vy,vz) → kinematische Störungen
    │   ├─ 3d) add_contaminants(x,y,z,v) → MW Hintergrund
    │   ├─ 3e) vz += v_sys → Systemic velocity
    │   └─ 3f) add_observational_errors() → realistische Fehler
    │
    └─ SCHRITT 4: Erstelle DataFrame mit ALLEN Spalten
        ↓
        return mock_catalog
            ↓
    IN DEIN JEANS-CODE:
    r_proj = sqrt(x²+y²)
    v_los = v_los_obs_kms  ← DAS NUTZT DEIN CODE!
    fit_dark_matter(r_proj, v_los, ...)
```

---

# 📊 Was testet das?

Mit diesem kompletten Workflow kannst du testen:

1. **Rejection Sampling Qualität:**
   - Generiert die Samples wirklich die richtige Verteilung?
   - σ_los(R) Profile korrekt?

2. **Jeans-Analyse Bias:**
   - Wenn du mit echten DM-Parametern startest
   - Gibst du die gleichen Werte zurück? (Recovery test)

3. **Systematic Errors:**
   - Binaries: Wie sehr overestimieren wir die DM-Masse?
   - Contaminants: Wie schlecht ist die Methode ohne Membership-Cuts?
   - Errors: Wie genau müssen die Messungen sein?

4. **Multipopulationen:**
   - Kannst du die beiden Populationen trennen?
   - Kinematische Unterschiede zwischen PopIII-Populationen?

---

# 🎯 Zusammenfassung der 3 Files

| File | Rolle | Input | Output |
|------|-------|-------|--------|
| **EnhancedPlummer.py** | Model-Definition | galaxy_params, dm_params | EnhancedModel mit DF(X,V) |
| **create_complete_mock_catalog.py** | Orchestrator | galaxy_params, dm_params | Kompletter Mock-Katalog (DataFrame) |
| **mock_data_postprocessing.py** | Transformationen | Reine Samples + Parameter | Realistische beobachtete Daten |

