# EMPIRICAL_MOCK_GENERATOR - CODE DOKUMENTATION

## Überblick

Die `empirical_mock_generator.py` ist die Kernkomponente für die **datengesteuerte Mock-Katalog-Erzeugung** basierend auf echten Galaxie-Eigenschaften.

**Struktur:**
- `GalaxyProperties`: Parameter-Container (27 Parameter)
- `EmpiricalDFMockGenerator`: Hauptklasse für Mock-Generierung

---

## CLASS: GalaxyProperties

### Zweck
Container für alle 27 Galaxie-Parameter. Alle Parameter sind **optional** mit sinnvollen Standardwerten.

### Struktur

```python
class GalaxyProperties:
    """
    27 Galaxie-Parameter für Mock-Generierung
    
    Kategorien:
    1. Kinematik (3): sigma_v, beta_z, v_rot
    2. Räumlich (4): r_h, r_s, q, epsilon
    3. Dark Matter (4): alpha_dm, rho_0, r_s_dm, distance
    4. Chemie (2): metallicity_mean, metallicity_sigma
    5. Flags (6): include_rotation, include_anisotropy, ...
    6. Andere (8): ...
    """
```

### Parameter Kategorien

#### A) KINEMATIK (3 Parameter)

```python
sigma_v: float = 8.7  # [km/s] Geschwindigkeitsdispersion
beta_z: float = 0.0   # Anisotropie-Parameter (0=isotrop, >0=radial)
v_rot: float = 0.2    # [km/s] Zentrale Rotation
```

**Physik:**
- `sigma_v`: Typisch 5-12 km/s für dSph
- `beta_z`: -0.5 (tangential) bis +0.5 (radial)
- `v_rot`: 0 (keine Rotation) bis ~2 km/s (viel Rotation)

#### B) RÄUMLICH (4 Parameter)

```python
r_h: float = 0.287     # [kpc] Half-light radius
r_s: float = 0.214     # [kpc] Plummer scale radius
q: float = 0.55        # Achsen-Verhältnis c/a (Oblate)
epsilon: float = 0.45  # Elliptizität ε = 1 - b/a
```

**Physik:**
- `r_h` ≈ 0.2-0.5 kpc für Ultra-Faint
- `r_s` ≈ 0.1-0.4 kpc (meist < r_h)
- `q` ≈ 0.5-0.9 (meiste dSph sind oblate)
- `epsilon` ≈ 1 - q

#### C) DARK MATTER (4 Parameter)

```python
alpha_dm: float = 0.5      # gNFW Steigung (0=Core, 1=NFW, 2=Moore)
rho_0: float = 6.4e7       # [M_sun/pc³] DM Dichtenormalisierung
r_s_dm: float = 1.0        # [kpc] DM scale radius
distance: float = 76.0     # [kpc] Entfernung zur Galaxie
```

**Physik:**
- `alpha_dm` ≈ 0-1 für dwarfs (0.5 am häufigsten)
- `rho_0` bestimmt DM Dichteunterstützung
- `r_s_dm` ≈ 0.5-2 kpc typisch

#### D) CHEMIE (2 Parameter)

```python
metallicity_mean: float = -2.17   # [dex] Durchschnittliche [Fe/H]
metallicity_sigma: float = 0.15   # [dex] Streuung
```

#### E) FEATURE-TOGGLES (6 Boolean)

```python
include_rotation: bool = True              # Rotation samplen?
include_anisotropy: bool = True           # Anisotropie verwenden?
include_metallicity: bool = True          # [Fe/H] samplen?
include_selection_bias: bool = False      # Beobachtungsbias?
include_3d_coordinates: bool = True       # (x,y,z) auch ausgeben?
use_constant_velocity_dispersion: bool = True
```

#### F) WEITERE (8 Parameter)

```python
selection_function: callable = None  # Beobachtungsbias-Funktion
radial_velocity_error: float = 3.0   # [km/s] Mess-Fehler v_los
metallicity_error: float = 0.1       # [dex] Mess-Fehler [Fe/H]
position_error: float = 0.01         # [kpc] Positional error
velocity_dispersion_profile: str = 'constant'  # 'constant' oder 'exponential'
# ... etc
```

---

## CLASS: EmpiricalDFMockGenerator

### Initialisierung

```python
def __init__(self, galaxy_props: GalaxyProperties, random_seed: int = 42):
    """
    Initialisiere den Generator
    
    Args:
        galaxy_props: GalaxyProperties Objekt mit allen Parametern
        random_seed: Für Reproduzierbarkeit
    
    Intern ruft auf:
        1. _setup_spatial_model()
        2. _setup_kinematic_model()
        3. _setup_metallicity_model()
    """
```

### SETUP-FUNKTIONEN (Private)

#### _setup_spatial_model()

**Aufgabe:** Konstruiere Oberflächendichte Σ(R) aus Plummer-Profil

**Schritte:**

1. **Erstelle Radius-Gitter:**
   ```python
   r_grid = np.logspace(-3, 1, 1000)  # Von 10^-3 bis 10^1 kpc
   ```
   Warum logarithmisch? → Bessere Auflösung in extremen Radien

2. **Berechne Σ(R) numerisch:**
   ```python
   sigma_r = np.array([self._projected_density(r) for r in r_grid])
   ```
   
   Verwendet adaptive Gauss-Kronrod Integration mit `scipy.integrate.quad`

3. **Normalisiere:**
   ```python
   sigma_r_norm = sigma_r / np.max(sigma_r)  # [0, 1]
   ```

4. **Interpolator erstellen:**
   ```python
   self.sigma_r_interp = interp1d(r_grid, sigma_r_norm, kind='cubic')
   ```
   
   → Kubische Spline für glatte und schnelle Auswertung

**Ergebnis:**
- `self.sigma_r_interp`: Funktion Σ(R)
- `self.r_grid`: Radius-Gitter
- `self.sigma_r_norm`: Normalisierte Werte

---

#### _projected_density(R)

**Aufgabe:** Berechne Σ(R) an einzelnem Punkt durch numerische Integration

**Mathematik:**
```
Σ(R) = ∫_{-∞}^{∞} ν(√(R² + z²)) dz

ν(r) = (3M/4πb³) × (1 + r²/b²)^(-5/2)
```

**Algorithmus:**

```python
def _projected_density(self, R):
    def integrand(z):
        r_3d = np.sqrt(R**2 + z**2)
        
        # Plummer 3D Dichte mit Normalisierung
        norm = 3 * self.props.r_h / (4 * np.pi * self.props.r_s**3)
        return 2 * norm * (1 + (r_3d / self.props.r_s)**2)**(-2.5)
    
    # Numerische Integration
    result, error = quad(integrand, 0, 100*self.props.r_s, limit=50)
    return result
```

**Erklärung:**
- `integrand(z)`: Evaluiert Plummer-Dichte bei gegebenem z
- Faktor 2: Symmetrie (integriere nur positive z)
- `quad`: Adaptive Gauss-Kronrod Integration
- Grenzen: z = 0 bis z = 100 × r_s (praktisch ∞)

**Performance:** ~ 1 ms pro Punkt (wird nur 1000x beim Setup aufgerufen)

---

#### _setup_kinematic_model()

**Aufgabe:** Speichere Anisotropie-Parameter und Geschwindigkeit-Profil

**Schritte:**

1. **Definiere σ_v(r) Funktion:**
   ```python
   def sigma_v_profile(r):
       return self.props.sigma_v * np.ones_like(r)
   ```
   Könnte erweitert werden: σ_v(r) = σ_v,0 × (1 + r/r_h)^(-α)

2. **Berechne Anisotropie-Faktor:**
   ```python
   self.sigma_theta_factor = np.sqrt(1 - self.props.beta_z)
   ```
   
   Beispiele:
   - β_z = 0.0 → σ_θ = σ_r × 1.0 (isotrop)
   - β_z = 0.2 → σ_θ = σ_r × 0.894 (schwach radial anisotrop)

**Ergebnis:**
- `self.sigma_v_func`: σ_v(r) Funktion
- `self.sigma_theta_factor`: Multiplikator für σ_θ

---

#### _setup_metallicity_model()

**Aufgabe:** Speichere Metallizitäts-Parameter

```python
def _setup_metallicity_model(self):
    self.metallicity_mean = self.props.metallicity_mean
    self.metallicity_sigma = self.props.metallicity_sigma
```

Sehr einfach - wird später beim Sampling verwendet.

---

### HAUPT-FUNKTION: generate_mock_population()

```python
def generate_mock_population(
    self,
    N_stars: int,
    verbose: bool = True,
    include_errors: bool = True
) -> pd.DataFrame:
    """
    Generiere kompletten Mock-Katalog
    
    Args:
        N_stars: Anzahl der zu sampelnden Sterne
        verbose: Fortschritt-Ausgabe
        include_errors: Messfehler hinzufügen
    
    Returns:
        DataFrame mit allen Stern-Eigenschaften
    """
```

**8-Schritt Workflow:**

---

### SCHRITT 1: _sample_spatial_positions(N_stars) → r_3d

**Aufgabe:** Sample N Sternenpositionen gemäß Plummer-Profil

**Mathematik: Inverse Transform Sampling**

```
1. Haben CDF F(R) = P(Radius < R)
2. Sample u ~ U[0,1]
3. r = F^(-1)(u)  ← transformierte Radii nach Plummer
```

**Algorithmus:**

```python
def _sample_spatial_positions(self, N_stars):
    # Schritt 1: Erstelle empirische CDF
    cumsum_sigma = np.cumsum(self.sigma_r_norm)
    cumsum_sigma /= cumsum_sigma[-1]
    
    # Schritt 2: Inverse CDF als Interpolator
    cdf_inv = interp1d(cumsum_sigma, self.r_grid, kind='cubic')
    
    # Schritt 3: Sample uniform Zahlen
    u = np.random.uniform(0, 1, N_stars)
    
    # Schritt 4: Transformiere zu Radii
    R_proj = cdf_inv(u)
    
    # Schritt 5: 2D → 3D (Abel Inversion)
    r_3d = self._abel_invert_radius(R_proj)
    
    return r_3d
```

**Beispiel:**

Für u = 0.5 (Median):
```
cdf_inv(0.5) = 0.35 kpc  ← Median-Radius
```

Für u = 0.95 (Schwanz):
```
cdf_inv(0.95) = 0.85 kpc  ← Großer Radius
```

**Performance:** O(N) ~ 1 sec für N=2000

---

### SCHRITT 1B: _abel_invert_radius(R_proj) → r_3d

**Aufgabe:** Konvertiere 2D Projektion zu 3D Radius

**Vereinfachung:**
```python
def _abel_invert_radius(self, R_proj):
    # Für Plummer: r_3d ≈ R_proj + kleine Störung
    return R_proj + np.random.normal(0, 0.01, len(R_proj))
```

Vollständige Abel-Inversion wäre kompliziert (analytisch möglich, aber numerisch aufwändig).

---

### SCHRITT 2: Geometrische Projektion

**Aufgabe:** Konvertiere 3D Radii zu 2D projizierten Radii

**Mathematik:**

```python
# Random Winkel
u_random = np.random.uniform(0, 1, N_stars)
cos_theta = u_random
sin_theta = np.sqrt(1 - cos_theta**2)

# Geometrische Projektion
R_proj_2 = r_3d * sin_theta
```

Die cosinus-Verteilung stellt sicher, dass Winkel isotrop sind.

---

### SCHRITT 3: _sample_velocities(r_3d, R_proj) → v_los

**Aufgabe:** Sample Radialgeschwindigkeiten mit Anisotropie und Rotation

**Mathematik:**

```
σ_r = σ_v
σ_t = σ_v × √(1 - β_z)

v_r ~ N(0, σ_r)
v_t ~ N(v_rot(r), σ_t)

v_los = v_r cos(θ) + v_t sin(θ)   [Projektion auf los]
```

**Algorithmus:**

```python
def _sample_velocities(self, r_3d, R_proj):
    # Hole lokale σ_v
    sigma_v_local = self.sigma_v_func(R_proj)
    
    # Sample radiale Komponente
    v_r = np.random.normal(0, sigma_v_local)
    
    # Sample tangentiale Komponente mit Anisotropie
    sigma_t = sigma_v_local * self.sigma_theta_factor
    v_t = np.random.normal(0, sigma_t)
    
    # Adde Rotation (falls aktiviert)
    if self.props.include_rotation:
        v_rot_local = self.props.v_rot * (1 - np.exp(-R_proj / self.props.r_h))
        v_t += v_rot_local
    
    # Projiziere auf line-of-sight
    theta = np.arccos(np.random.uniform(-1, 1, len(r_3d)))
    v_los = v_r * np.cos(theta) + v_t * np.sin(theta)
    
    return v_los
```

**Rotation-Profil:**
```
v_rot(r) = v_rot,max × (1 - exp(-r/r_h))

Bei r = 0:    v_rot = 0 (Zentrum nicht rotierend)
Bei r = r_h:  v_rot ≈ 0.63 × v_rot,max
Bei r → ∞:   v_rot → v_rot,max
```

**Performance:** O(N) ~ 0.1 sec für N=2000

---

### SCHRITT 4: _sample_metallicity(R_proj) → [Fe/H]

**Aufgabe:** Sample Metallizität aus Gauss-Verteilung

```python
def _sample_metallicity(self, R_proj):
    N_stars = len(R_proj)
    fe_h = np.random.normal(
        self.metallicity_mean,
        self.metallicity_sigma,
        N_stars
    )
    return fe_h
```

**Einfach:** Unabhängig sampling von Gauss-Verteilung

Könnte erweitert werden mit räumlicher Korrelation:
```python
# Zentrale Sterne könnten metallreicher sein
fe_h += 0.3 * np.exp(-R_proj / self.props.r_h)
```

---

### SCHRITT 5: _apply_selection_function(R_proj) → accept

**Aufgabe:** Appliziere Beobachtungsbias (Rejection Sampling)

**Mathematik:**

```
S(R) = selection_function(R)    [Selektionswahrscheinlichkeit]
P_accept = S(R) / max(S)

Akzeptiere Stern mit Wahrscheinlichkeit P_accept
```

**Standard Selektionsfunktion:**
```python
def selection_function_default(r):
    return np.exp(-r / 0.5)  # Exponential decline mit scale 0.5 kpc
```

**Algorithmus:**

```python
def _apply_selection_function(self, R_proj):
    # Berechne Selektionswahrscheinlichkeit
    prob_select = np.array([
        self.props.selection_function(r) for r in R_proj
    ])
    
    # Normalisiere
    prob_normalized = prob_select / np.max(prob_select)
    
    # Rejection Sampling
    u = np.random.uniform(0, 1, len(R_proj))
    accept = u < prob_normalized
    
    return accept
```

**Beispiel:**

Für S(R) = exp(-R/0.5):
- R = 0.1: S = 0.82 → 82% akzeptiert
- R = 0.5: S = 0.37 → 37% akzeptiert
- R = 1.0: S = 0.14 → 14% akzeptiert

---

### SCHRITT 6: _to_cartesian(r_3d, v_los) → (x,y,z,vx,vy,vz)

**Aufgabe:** Konvertiere sphärisch zu kartesisch

**Mathematik:**

```
x = r sin(θ) cos(φ)
y = r sin(θ) sin(φ)
z = r cos(θ)

Wobei:
θ ~ arccos(U[-1,1])  [polar angle]
φ ~ U[0, 2π]         [azimuth angle]
```

**Algorithmus:**

```python
def _to_cartesian(self, r_3d, v_los):
    # Sample random Winkel
    theta = np.arccos(np.random.uniform(-1, 1, len(r_3d)))
    phi = np.random.uniform(0, 2*np.pi, len(r_3d))
    
    # Position
    x = r_3d * np.sin(theta) * np.cos(phi)
    y = r_3d * np.sin(theta) * np.sin(phi)
    z = r_3d * np.cos(theta)
    
    # Geschwindigkeit (radiale Projektion)
    v_mag = np.abs(v_los)
    sign = np.sign(v_los)
    
    vx = v_mag * np.sin(theta) * np.cos(phi) * sign
    vy = v_mag * np.sin(theta) * np.sin(phi) * sign
    vz = v_mag * np.cos(theta) * sign
    
    return x, y, z, vx, vy, vz
```

**Verifikation:**
```
√(x² + y² + z²) = r_3d  ✓
√(vx² + vy² + vz²) = |v_los|  ✓
```

---

### SCHRITT 7: Add Measurement Errors

#### _add_kinematic_errors(v_los) → v_error

```python
def _add_kinematic_errors(self, v_los, sigma_error=3.0):
    return np.random.normal(0, sigma_error, len(v_los))
```

σ_error = 3.0 km/s ist typisch für spektroskopische Messungen

#### _add_metallicity_errors(fe_h) → fe_h_error

```python
def _add_metallicity_errors(self, fe_h, sigma_error=0.1):
    return np.random.normal(0, sigma_error, len(fe_h))
```

σ_error = 0.1 dex ist typisch für Metallizitätsmessungen

---

### SCHRITT 8: Create DataFrame

```python
mock_data = pd.DataFrame({
    # Räumlich
    'r_3d': r_3d,           # 3D Radius [kpc]
    'R_proj': R_proj,       # 2D Radius [kpc]
    'x': x, 'y': y, 'z': z, # Kartesisch [kpc]
    
    # Kinematisch
    'v_los': v_los,                     # Radialgeschwindigkeit [km/s]
    'v_los_error': v_los_error,         # Fehler [km/s]
    'vx': vx, 'vy': vy, 'vz': vz,      # Kartesisch [km/s]
    
    # Chemie
    '[Fe/H]': fe_h,                     # Metallizität [dex]
    '[Fe/H]_error': fe_h_error,         # Fehler [dex]
    
    # Auswahl-Info
    'accepted': accept,                 # Boolean
})

return mock_data
```

**Größe:** N_stars × 14 Spalten

---

## VALIDIERUNG: validate_mock_data()

```python
def validate_mock_data(self, mock_data, original_data=None):
    """
    Überprüfe dass Mock-Eigenschaften stimmen
    """
    
    print(f"r_3d:  μ={mock['r_3d'].mean():.3f}, σ={mock['r_3d'].std():.3f}")
    print(f"v_los: μ={mock['v_los'].mean():.1f}, σ={mock['v_los'].std():.1f} km/s")
    print(f"  Expected σ = {self.props.sigma_v:.1f} km/s")
    
    if self.props.include_metallicity:
        print(f"[Fe/H]: μ={mock['[Fe/H]'].mean():.2f}, σ={mock['[Fe/H]'].std():.2f}")
        print(f"  Expected μ = {self.metallicity_mean:.2f}, σ = {self.metallicity_sigma:.2f}")
```

---

## PERFORMANCE

Für N_stars = 2000:

| Operation | Zeit | Komplexität |
|-----------|------|-------------|
| _sample_spatial_positions | ~1.0 sec | O(N) |
| _sample_velocities | ~0.1 sec | O(N) |
| _sample_metallicity | ~0.05 sec | O(N) |
| _to_cartesian | ~0.05 sec | O(N) |
| Add errors | ~0.05 sec | O(N) |
| DataFrame creation | ~0.05 sec | O(N) |
| **Total** | **~1.2 sec** | **O(N)** |

**Skalierung:** Linear mit N_stars

---

## BEISPIEL: Kompletter Workflow

```python
# 1. Definiere Galaxie-Parameter
props = GalaxyProperties(
    sigma_v=8.7,
    beta_z=0.1,
    v_rot=0.2,
    r_h=0.287,
    r_s=0.214,
    metallicity_mean=-2.17,
    metallicity_sigma=0.15,
    include_rotation=True,
    include_anisotropy=True,
    include_metallicity=True,
    include_selection_bias=False,
)

# 2. Erstelle Generator
gen = EmpiricalDFMockGenerator(props, random_seed=42)

# 3. Generiere Mock
mock = gen.generate_mock_population(N_stars=2000, verbose=True)

# 4. Validiere
gen.validate_mock_data(mock)

# 5. Speichere
mock.to_csv('mock_sculptor.csv', index=False)

# 6. Nutze für Jeans-Analyse
# ... später mit Jeans_Analyse_anisotrop.py
```

---

## ERWEITERTE FEATURES

### Custom Rotation-Profil

```python
def custom_rotation(r):
    return 0.3 * (1 - np.exp(-2*r))

props.rotation_profile = custom_rotation
```

### Custom Selektionsfunktion

```python
def my_selection(r):
    # Mehr zentrale Sterne bevorzugt
    return (1 + r**2)**(-1)

props.selection_function = my_selection
```

### Räumlich variable Dispersion

```python
def dispersion_profile(r):
    return 8.0 * (1 - 0.3 * r / props.r_h)

gen.sigma_v_func = dispersion_profile
```

---

## HÄUFIGE FEHLER & LÖSUNGEN

| Fehler | Grund | Lösung |
|--------|-------|--------|
| σ(v_los) ≠ σ_v | Messefehler? | Entferne Fehler: `v_los_error = 0` |
| Zu viele zentrale Sterne | Selektionsbias | `include_selection_bias=True` |
| Falsche räumliche Form | Falscher r_s | Überprüfe r_s gegen Plummer-fit |
| σ_θ zu groß | Falscher β_z | β_z sollte ≥ -0.5 sein |

---

## LITERATUR-REFERENZEN

- Plummer (1911): Das ursprüngliche Plummer-Profil
- Hernquist (1990): Variationen analytischer DFs
- Walker et al. (2009): dSph kinematische Messung
- Watkins et al. (2013): Jeans Analyse mit Anisotropie

---

**Ende der Dokumentation**
