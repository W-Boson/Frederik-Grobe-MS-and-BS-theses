# ADVANCED EMPIRICAL MOCK GENERATOR - COMPLETE TUTORIAL

## Überblick der neuen Features

Diese erweiterte Version beinhaltet:

1. **Räumliche Daten Validierung** ✓
   - 3D Radius Statistiken (mean, std, median)
   - Vergleich mit erwartetem Plummer-Profil
   - Half-light radius Verifizierung

2. **Radial abhängige σ_los(r)** ✓
   - `sigma_los_type="constant"` - Konstante Dispersion
   - `sigma_los_type="power_law"` - σ ~ r^exponent
   - `sigma_los_type="exponential"` - σ ~ exp(-r/scale)

3. **Multiple Populationen** ✓
   - MultiPopulationMockGenerator für simultane 2-Pop Generierung
   - Population-ID und Name Tracking
   - Separate Parameter für jede Population

4. **Logarithmische Radius Plots** ✓
   - Phase Space in (log R, v_los) Koordinaten
   - Ideal für dSph mit großen Radialbereichen
   - Radialprofile mit Fehlerbalken

5. **Integration mit simple_stellar_plot.py** ✓
   - 2D Position Plots mit Radius-Farbcodierung
   - Charakteristische Radien visualisiert
   - 3D Optionen verfügbar

---

## QUICK START

### Beispiel 1: Einzelne Population mit Power-Law σ_los

```python
from empirical_mock_advanced import GalaxyProperties, AdvancedEmpiricalDFMockGenerator

# === 1. DEFINIERE GALAXY PROPERTIES ===
props = GalaxyProperties(
    # Kinetische Parameter
    sigma_v=8.7,                    # Zentrale Dispersion [km/s]
    beta_z=0.0,                     # Isotrop
    v_rot=0.2,                      # Rotation [km/s]
    
    # Strukturparameter
    r_h=0.287,                      # Half-light radius [kpc]
    r_s=0.214,                      # Plummer scale radius [kpc]
    q=0.55,                         # Achsenverhältnis
    epsilon=0.45,                   # Elliptizität
    
    # Externe Parameter
    distance=76.0,                  # Entfernung [kpc]
    alpha_dm=0.5,                   # DM Steigung
    rho_0=6.4e7,                    # DM Normalisierung
    r_s_dm=1.0,                     # DM Skalierungsradius
    
    # Chemische Parameter
    metallicity_mean=-2.17,
    metallicity_sigma=0.15,
    
    # === NEU: RADIAL ABHÄNGIGES σ_los ===
    sigma_los_type="power_law",     # "constant", "power_law", oder "exponential"
    sigma_los_exponent=-0.3,        # σ_los ~ r^(-0.3)
    use_radial_sigma_los=True,      # Aktiviere Funktion
    
    # === Population Metadata ===
    population_name="UMi_single",
)

# === 2. INITIALISIERE GENERATOR ===
gen = AdvancedEmpiricalDFMockGenerator(props, random_seed=42)

# === 3. ERZEUGE MOCK-DATEN ===
mock = gen.generate_mock_population(N_stars=2000, verbose=True)

# === 4. UMFASSENDE VALIDIERUNG MIT RÄUMLICHEN DATEN ===
gen.validate_mock_data(mock, make_plots=True, save_plots="validation.png")

# === 5. PHASE SPACE MIT LOGARITHMISCHEM RADIUS ===
gen.plot_phasespace_log_radius(mock, save_path="phasespace.png")

# === 6. STELLAR POSITIONS ===
gen.plot_stellar_positions(mock, use_simple_plot=True, save_path="positions.png")

# === 7. SPEICHERE ===
mock.to_csv("mock_umi_advanced.csv", index=False)
```

### Beispiel 2: Zwei Populationen (Sculptor-ähnlich)

```python
from empirical_mock_advanced import (
    GalaxyProperties, 
    MultiPopulationMockGenerator
)

# === METALLREICHE POPULATION ===
red_props = GalaxyProperties(
    # Kompakt, zentral konzentriert
    sigma_v=6.0,
    beta_z=0.0,
    v_rot=0.5,                     # Stärker rotierend
    r_h=0.15,                       # Kompakter
    r_s=0.11,
    q=0.55,
    epsilon=0.45,
    distance=79.0,
    alpha_dm=0.5,
    rho_0=6.4e7,
    r_s_dm=1.0,
    metallicity_mean=-0.10,         # Metallreich
    metallicity_sigma=0.12,
    sigma_los_type="exponential",
    sigma_los_scale=0.2,
    use_radial_sigma_los=True,
    population_id=0,
    population_name="metal-rich",
)

# === METALLPOBRE POPULATION ===
blue_props = GalaxyProperties(
    # Ausgedehnt, halo-ähnlich
    sigma_v=9.5,
    beta_z=0.1,                    # Radiale Anisotropie
    v_rot=0.0,                     # Keine Rotation
    r_h=0.35,                      # Ausgedehnter
    r_s=0.26,
    q=0.88,                        # Weniger elliptisch
    epsilon=0.12,
    distance=79.0,
    alpha_dm=0.5,
    rho_0=6.4e7,
    r_s_dm=1.0,
    metallicity_mean=-0.45,        # Metallarm
    metallicity_sigma=0.15,
    sigma_los_type="constant",
    use_radial_sigma_los=False,
    population_id=1,
    population_name="metal-poor",
)

# === MULTI-POPULATION GENERATOR ===
multi_gen = MultiPopulationMockGenerator([red_props, blue_props])

# === ERZEUGE BEIDE POPULATIONEN ===
mock_combined = multi_gen.generate_combined_mock(
    {0: 300, 1: 700},  # 300 rot, 700 blau
    verbose=True
)

# === SPEICHERE ===
mock_combined.to_csv("mock_sculptor_two_pop.csv", index=False)

# === PLOTTE GETRENNT ===
for pop_name in mock_combined['population_name'].unique():
    mask = mock_combined['population_name'] == pop_name
    mock_pop = mock_combined[mask]
    
    # Finde entsprechende Eigenschaften
    props_pop = red_props if pop_name == "metal-rich" else blue_props
    gen_pop = AdvancedEmpiricalDFMockGenerator(props_pop)
    
    # Validiere
    gen_pop.validate_mock_data(mock_pop, make_plots=True,
                               save_plots=f"validation_{pop_name}.png")
```

---

## DETAILLIERTE FEATURE-ERKLÄRUNG

### 1. Räumliche Daten Validierung

Die `validate_mock_data()` Methode prüft nun:

```
[1] RÄUMLICHE VERTEILUNG
  - 3D Radius Statistics (mean, std, min, max, median)
  - Projizierter Radius Statistiken
  - Half-light radius Vergleich
    * Expected: 0.287 kpc (aus r_h Parameter)
    * Actual: 0.285 kpc (berechnet aus generierter Population)
    * Abweichung: 0.7%

[2] KINEMATISCHE VERTEILUNG
  - v_los Statistiken
  - Radial abhängiges σ_los(R) Profil wenn aktiviert
  - Binned σ-Profile für Vergleich mit Theory

[3] METALLIZITÄTS-VERTEILUNG
  - [Fe/H] mean und σ
  - Vergleich mit erwarteten Werten

[4] VALIDIERUNGSPLOTS (6 Plots):
  (1) 3D Radius Histogram
  (2) Projizierter Radius (log scale) - NEU!
  (3) v_los Histogram
  (4) σ_los(R) Radial Profile - NEU!
  (5) [Fe/H] Histogram
  (6) [Fe/H] vs R_proj (farbcodiert nach v_los)
```

**Beispielausgabe:**
```
[1] RÄUMLICHE VERTEILUNG
  3D Radius (r_3d):
    mean = 0.3521 kpc
    std  = 0.2847 kpc
    min  = 0.0024 kpc
    max  = 1.4592 kpc
    median = 0.2851 kpc

  Projizierter Radius (R_proj):
    mean = 0.2748 kpc
    std  = 0.2456 kpc
    min  = 0.0001 kpc
    max  = 1.3842 kpc
    median = 0.1863 kpc

  Half-light radius Vergleich:
    Expected: 0.287 kpc
    Actual:   0.285 kpc
    Abweichung: 0.7%

[2] KINEMATISCHE VERTEILUNG
  Line-of-sight Geschwindigkeit (v_los):
    mean = -0.03 km/s
    σ    = 8.65 km/s
    Expected σ ≈ 8.70 km/s

  Radial abhängiges σ_los Profil: power_law
  σ_los(R) Profil:
    0.001 < R < 0.009 kpc: σ_los = 9.34 km/s
    0.009 < R < 0.031 kpc: σ_los = 9.12 km/s
    0.031 < R < 0.108 kpc: σ_los = 8.76 km/s
    0.108 < R < 0.375 kpc: σ_los = 8.02 km/s
    0.375 < R < 1.299 kpc: σ_los = 7.15 km/s
```

### 2. Radial abhängige σ_los(r)

Drei Profile verfügbar:

#### a) Constant (Default)
```python
sigma_los_type="constant"
use_radial_sigma_los=False

# σ_los(r) = σ_v everywhere
```

#### b) Power Law
```python
sigma_los_type="power_law"
sigma_los_exponent=-0.3
use_radial_sigma_los=True

# σ_los(r) = σ_v * (r / r_h)^(-0.3)
# Zentral höher, sinkt zum Rand
```

#### c) Exponential
```python
sigma_los_type="exponential"
sigma_los_scale=0.2
use_radial_sigma_los=True

# σ_los(r) = σ_v * exp(-r / scale)
# Schneller Zerfall
```

**Theoretischer Hintergrund:**
```
In echten Jeans-Analysen beobachtet man oft Radialisotropie
(β_z(r)), was zu σ_los(r) Profilen führt. Diese können durch:

- Massenprofil Unterschiede M(r)
- Anisotropie Gradienten ∂β_z/∂r
- Nicht-Equilibrium Struktur

entstehen.

Mit der Advanced Version kannst du jetzt solche realistischen
Profile in deine Mock-Generierung einbauen!
```

### 3. Multiple Populationen

Nutze `MultiPopulationMockGenerator` für simultane Erzeugung:

```python
# === DEFINIERE EIGENSCHAFTEN PRO POPULATION ===
props_list = [red_props, blue_props, halo_props]  # Beliebig viele

# === ERSTELLE GENERATOR ===
multi_gen = MultiPopulationMockGenerator(props_list)

# === ERZEUGE ===
mock = multi_gen.generate_combined_mock(
    {0: 300,    # Population 0: 300 stars
     1: 700,    # Population 1: 700 stars
     2: 200},   # Population 2: 200 stars
    verbose=True
)

# === OUTPUT ===
# DataFrame mit 1200 Sternen
# Column 'population' kennzeichnet Zugehörigkeit
# Column 'population_name' gibt Namen
```

**Tracking Populationen:**
```python
# Getrennte Analyse
for pop_id in mock['population'].unique():
    mask = mock['population'] == pop_id
    pop_data = mock[mask]
    
    print(f"Population {pop_id}:")
    print(f"  Sterne: {len(pop_data)}")
    print(f"  <v_los> = {pop_data['v_los'].mean():.1f} km/s")
    print(f"  σ(v_los) = {pop_data['v_los'].std():.1f} km/s")
    print(f"  <[Fe/H]> = {pop_data['[Fe/H]'].mean():.2f}")
```

### 4. Logarithmische Radius Plots

Die neue `plot_phasespace_log_radius()` Methode:

```python
gen.plot_phasespace_log_radius(mock, save_path="phasespace.png")
```

Erstellt zwei Plots:
- **Links**: (log₁₀(R_proj), v_los) Scatter - Rohdaten
- **Rechts**: Radiales σ_los(log R) Profil mit Fehlerbalken

**Warum logarithmisch?**
```
Dwarf Spheroidals haben RIESIGE Radialbereiche:
- Zentrum: ~0.001 kpc
- Rand: ~2 kpc
- Linear Plot: Die 99% innere Struktur nicht sichtbar

Mit log-Skala:
- Gleichmäßige Verteilung
- Strukturen auf allen Skalen sichtbar
- Standard in dSph-Analysen
```

### 5. Integration mit simple_stellar_plot.py

```python
gen.plot_stellar_positions(
    mock,
    use_simple_plot=True,  # Nutze simple Stil
    save_path="positions.png"
)
```

Erstellt einen 2D Plot:
- X,Y Position aller Sterne
- Farbcodierung nach R_proj
- Kreis bei Half-light radius (rot, gestrichelt)
- Kreis bei Plummer radius (orange, gepunktet)
- Statistiken im Text-Box

**Kompatibilität:**
```python
# Deine original Funktion aus simple_stellar_plot.py kann auch direkt genutzt werden:
from simple_stellar_plot import plot_stellar_positions_2d

positions = np.array([mock['x'].values, mock['y'].values, mock['z'].values])
plot_stellar_positions_2d(
    positions,
    sample_size=len(mock),
    r_pl=0.214,  # Plummer radius
    save_path="custom_plot.png"
)
```

---

## ADVANCED USAGE PATTERNS

### Pattern 1: Vergleich verschiedener σ_los Profile

```python
# Erzeuge Mocks mit verschiedenen Profilen
profiles = {
    "const": "constant",
    "power_law_steep": "power_law",
    "power_law_flat": "power_law",
    "exponential": "exponential"
}

params_dict = {
    "const": {"sigma_los_type": "constant"},
    "power_law_steep": {
        "sigma_los_type": "power_law",
        "sigma_los_exponent": -0.5
    },
    "power_law_flat": {
        "sigma_los_type": "power_law",
        "sigma_los_exponent": -0.1
    },
    "exponential": {
        "sigma_los_type": "exponential",
        "sigma_los_scale": 0.1
    }
}

mocks = {}
for name, params in params_dict.items():
    props = GalaxyProperties(
        sigma_v=8.7,
        # ... andere standard params
        **params
    )
    gen = AdvancedEmpiricalDFMockGenerator(props)
    mocks[name] = gen.generate_mock_population(500, verbose=False)
    gen.validate_mock_data(mocks[name], make_plots=True,
                          save_plots=f"validation_{name}.png")
```

### Pattern 2: Unterschiedliche Anisotropie pro Population

```python
# Eine Population mit radialer Anisotropie (β_z > 0)
# Eine mit tangentialer (β_z < 0)

isotropic_props = GalaxyProperties(
    sigma_v=8.0, beta_z=0.0,  # Isotrop
    population_name="isotropic"
)

radial_props = GalaxyProperties(
    sigma_v=8.0, beta_z=0.2,   # Radiale Anisotropie
    population_name="radially_anisotropic"
)

# Vergleiche Velocity Dispersion Profiles
multi_gen = MultiPopulationMockGenerator([isotropic_props, radial_props])
mock = multi_gen.generate_combined_mock({0: 500, 1: 500}, verbose=True)

# Plot beide zusammen mit farbcodierung
fig, ax = plt.subplots(figsize=(10, 6))

for pop_name in mock['population_name'].unique():
    mask = mock['population_name'] == pop_name
    mock_pop = mock[mask]
    
    R_proj = mock_pop['R_proj'].values
    v_los = mock_pop['v_los'].values
    
    ax.scatter(R_proj, v_los, label=pop_name, alpha=0.5, s=10)

ax.set_xlabel('$R_{proj}$ [kpc]')
ax.set_ylabel('$v_{los}$ [km/s]')
ax.set_xscale('log')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

### Pattern 3: Vergleich Mock vs. Echte Daten

```python
# Lade echte Daten
real_data = pd.read_csv("sculptor_spectroscopy.csv")

# Erzeuge Mock mit ähnlichen Eigenschaften
mock = gen.generate_mock_population(len(real_data), verbose=True)

# Validiere mit Vergleich
gen.validate_mock_data(mock, original_data=real_data, make_plots=True)

# Plot Vergleich
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# v_los
axes[0].hist(real_data['v_los'], bins=20, alpha=0.5, label='Real', density=True)
axes[0].hist(mock['v_los'], bins=20, alpha=0.5, label='Mock', density=True)
axes[0].set_xlabel('$v_{los}$ [km/s]')
axes[0].legend()

# [Fe/H]
axes[1].hist(real_data['[Fe/H]'], bins=20, alpha=0.5, label='Real', density=True)
axes[1].hist(mock['[Fe/H]'], bins=20, alpha=0.5, label='Mock', density=True)
axes[1].set_xlabel('[Fe/H]')
axes[1].legend()

# R vs v_los
axes[2].scatter(real_data['R'], real_data['v_los'], alpha=0.5, label='Real')
axes[2].scatter(mock['R_proj'], mock['v_los'], alpha=0.5, label='Mock')
axes[2].set_xlabel('$R_{proj}$ [kpc]')
axes[2].set_ylabel('$v_{los}$ [km/s]')
axes[2].set_xscale('log')
axes[2].legend()

plt.tight_layout()
plt.show()
```

---

## WICHTIGE PARAMETER REFERENCE

### GalaxyProperties - Alle Parameter

```python
# Kinetische Parameter
sigma_v: float                      # Zentrale σ_los [km/s]
beta_z: float                       # Anisotropie (0=isotrop)
v_rot: float                        # Rotationsgeschwindigkeit [km/s]

# Radial abhängige σ_los (NEU)
sigma_los_type: str                 # "constant", "power_law", "exponential"
sigma_los_exponent: float           # Exponent für power_law
sigma_los_scale: float              # Skalierungsradius für exponential

# Strukturparameter
r_h: float                          # Half-light radius [kpc]
r_s: float                          # Plummer scale radius [kpc]
q: float                            # Achsenverhältnis b/a
epsilon: float                      # Elliptizität 1 - q

# Externe Parameter
distance: float                     # Entfernung [kpc]
alpha_dm: float                     # DM gNFW Steigung
rho_0: float                        # DM Normalisierung [M_sun/pc^3]
r_s_dm: float                       # DM Skalierungsradius [kpc]

# Chemische Parameter
metallicity_mean: float             # [Fe/H]_mittel
metallicity_sigma: float            # σ([Fe/H])

# Populationen (NEU)
population_id: int                  # ID für Tracking
population_name: str                # Name (z.B. "metal-rich")
population_fraction: float          # Anteil (0-1)

# Flags
include_rotation: bool
include_anisotropy: bool
include_metallicity: bool
include_selection_bias: bool
use_radial_sigma_los: bool          # NEU!
```

---

## Mathematische Formeln

### Radial abhängiges σ_los

**Power Law:**
$$\sigma_{los}(r) = \sigma_v \left(\frac{r}{r_h}\right)^{n}$$

Wobei `n = sigma_los_exponent` (typisch: -0.3 bis -0.5)

**Exponential:**
$$\sigma_{los}(r) = \sigma_v \exp\left(-\frac{r}{r_{scale}}\right)$$

Wobei `r_scale = sigma_los_scale`

### Projektion auf Los

$$v_{los} = v_r \cos\theta + v_t \sin\theta$$

mit:
- $v_r \sim N(0, \sigma_{los}(r))$ - radial
- $v_t \sim N(v_{rot}(r), \sigma_{los}(r) \sqrt{1-\beta_z})$ - tangential
- $\theta$ - zufälliger Projektionswinkel

---

## Häufige Fehler & Lösungen

**Fehler 1: "sigma_los_func not defined"**
```
Problem: use_radial_sigma_los=True aber sigma_los_type nicht gesetzt

Lösung:
props = GalaxyProperties(
    ...
    sigma_los_type="power_law",      # WICHTIG!
    sigma_los_exponent=-0.3,
    use_radial_sigma_los=True,
    ...
)
```

**Fehler 2: "Validation plots look strange"**
```
Problem: Zu wenige Sterne für reliable Binning

Lösung:
# Nutze mehr Sterne
mock = gen.generate_mock_population(N_stars=5000, verbose=True)

# Oder weniger Bins
gen.validate_mock_data(mock, make_plots=True)
```

**Fehler 3: "Half-light radius stimmt nicht überein"**
```
Problem: Nicht genug Sterne für gute Statistik

Lösung:
# Minimum ~1000 Sterne für zuverlässige r_50
mock = gen.generate_mock_population(N_stars=2000, verbose=True)

# Prüfe in Output:
# "Abweichung: 0.7%" ist OK
# "Abweichung: 5%" deutet auf zu wenige Sterne hin
```

---

## Output DataFrame Spalten

```
r_3d                # 3D Radius [kpc]
R_proj              # Projizierter Radius [kpc]
v_los               # Line-of-sight Geschwindigkeit [km/s]
v_los_error         # Messfehler auf v_los [km/s]
[Fe/H]              # Metallizität [dex]
[Fe/H]_error        # Messfehler auf [Fe/H] [dex]
x, y, z             # Kartesische Positionen [kpc]
vx, vy, vz          # Kartesische Geschwindigkeiten [km/s]
population          # Populationsnummer (int)
population_name     # Populationsname (str)
```

---

## Conclusion

Mit dieser Advanced Version kannst du:
✓ Realistischere Mock-Populationen generieren
✓ Radial abhängige kinetische Profile nutzen
✓ Multiple Populationen gleichzeitig handhaben
✓ Umfassend validieren
✓ Phasenraum-Plots in logarithmischen Koordinaten erstellen

Viel Erfolg beim Mock-Catalog Generieren!
