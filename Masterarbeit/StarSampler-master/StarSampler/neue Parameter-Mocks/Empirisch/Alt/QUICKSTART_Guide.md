# Empirical DF Mock-Data Generation - Quick Start Guide

## 📋 Übersicht

Diese Codesammlung implementiert ein **Data-Driven Approach** zur Erzeugung von Mock-Katalogen basierend auf echten Galaxie-Daten. Im Gegensatz zur klassischen Simulation (Theory → Simulation → Vergleich mit Daten) geht Ihr Ansatz:

```
Echte Daten + Strukturparameter → Empirische DF → Mock-Daten
```

**Vorteil**: Die Mock-Daten reproduzieren EXAKT die beobachteten Eigenschaften, ermöglichen aber:
- Größere Stichproben (bessere Statistik)
- Kontrolle über Biases (Selektionsfunktion)
- Bootstrap-artige Fehlerquantifizierung
- Validierung der Jeans-Analyse

---

## 🚀 Installation & Struktur

### Dateien

```
empirical_mock_generator.py        # Hauptklasse (⭐ Hier beginnen)
├─ GalaxyProperties               # Parameter-Container
└─ EmpiricalDFMockGenerator        # Core-Erzeugung

empirical_mock_extensions.py       # Erweiterte Module
├─ StarSamplerIntegration          # Rejection Sampling
├─ JeansAnalysisExtractor          # Parameter aus Jeans-Fit laden
└─ MultiPopulationMockGenerator    # Zwei Populationen (RED+BLUE)

tutorial_empirical_mock.py         # 5 komplette Beispiele

star_sampler.py                    # (Ihr Code) - wird genutzt
Jeans_Analyse_anisotrop.py         # (Ihr Code) - Integration
Plummer.py                         # (Ihr Code) - wird genutzt
```

---

## ⚡ Quick Start (5 Minuten)

### Schritt 1: Imports

```python
from empirical_mock_generator import GalaxyProperties, EmpiricalDFMockGenerator
```

### Schritt 2: Definiere Parameter

```python
props = GalaxyProperties(
    # Kinetische Parameter (gemessen oder aus Jeans-Fit)
    sigma_v=8.7,        # Geschwindigkeitsdispersion [km/s]
    beta_z=0.0,         # Anisotropie (0 = isotrop)
    v_rot=0.2,          # Rotation [km/s]
    
    # Räumliche Struktur (aus Photometrie)
    r_h=0.287,          # Halbmassenhalbradius [kpc]
    r_s=0.214,          # Plummer scale [kpc]
    q=0.55,             # Achsenverhältnis b/a
    epsilon=0.45,       # Elliptizität
    
    # Dark Matter (aus Jeans oder Literatur)
    distance=76.0,      # [kpc]
    alpha_dm=0.5,       # gNFW Steigung
    rho_0=6.4e7,        # DM Dichte [M_sun/pc³]
    r_s_dm=1.0,         # DM Skalierungsradius [kpc]
    
    # Chemie (aus Spektroskopie)
    metallicity_mean=-2.17,   # [Fe/H]
    metallicity_sigma=0.15,   # σ([Fe/H]) in dex
    
    # Aktiviere Features (optional)
    include_rotation=True,
    include_anisotropy=True,
    include_metallicity=True,
    include_selection_bias=False,
)
```

### Schritt 3: Erzeuge Mock-Daten

```python
generator = EmpiricalDFMockGenerator(props, random_seed=42)

# Erzeugen Sie z.B. 2000 Sterne (2x Original-Größe)
mock_data = generator.generate_mock_population(
    N_stars=2000,
    verbose=True
)
```

**Output**:
```
Erzeuge 2000 Mock-Sterne...
  - Rotation: True
  - Anisotropie: True
  - Metallizität: True
  - Selection Bias: False
  ✓ Erfolgreich 2000 Sterne erzeugt
  ✓ r range: [0.001, 2.543] kpc
  ✓ v_los range: [-35.2, 41.8] km/s
  ✓ [Fe/H] range: [-2.65, -1.49]
```

### Schritt 4: Validiere & Speichere

```python
# Validiere dass Mock-Daten korrekt sind
generator.validate_mock_data(mock_data)

# Speichere als CSV
mock_data.to_csv('my_mock_catalog.csv', index=False)
```

---

## 🎯 Häufige Use Cases

### Use Case 1: Parameter aus Jeans-Fit laden

```python
from empirical_mock_extensions import JeansAnalysisExtractor

# Jeans-Fit Ergebnisse (von Ihrer Jeans_Analyse_anisotrop.py)
fit_results = {
    'rho_0': 6.4e7,
    'r_s': 1.0,
    'gamma': 0.5,       # α_DM
    'beta': 0.1,
    'sigma_v': 9.2,
    'v_rot': 0.15,
    'q': 0.55,
    'distance': 76.0,
}

# Extrahiere automatisch
extractor = JeansAnalysisExtractor()
props = extractor.load_from_jeans_fit(fit_results)

# Verwende wie normal
generator = EmpiricalDFMockGenerator(props)
mock_data = generator.generate_mock_population(2000)
```

### Use Case 2: Nur bestimmte Features aktivieren

```python
# Teste nur räumliche Struktur (keine Kinetik)
props.include_rotation = False
props.include_anisotropy = False
props.include_metallicity = False

# Erzeuge "vereinfachte" Mock-Daten
mock_simple = generator.generate_mock_population(1000)
```

### Use Case 3: Zwei Populationen (wie Sculptor)

```python
from empirical_mock_extensions import MultiPopulationMockGenerator

# Metal-rich Population (RED)
red_props = GalaxyProperties(
    sigma_v=7.0, beta_z=0.0, v_rot=0.5,
    r_h=0.15, r_s=0.11, q=0.55, epsilon=0.45,
    distance=79.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
    metallicity_mean=-0.10, metallicity_sigma=0.12,
)

# Metal-poor Population (BLUE)
blue_props = GalaxyProperties(
    sigma_v=9.5, beta_z=0.1, v_rot=0.0,
    r_h=0.35, r_s=0.26, q=0.88, epsilon=0.12,
    distance=79.0, alpha_dm=0.5, rho_0=6.4e7, r_s_dm=1.0,
    metallicity_mean=-0.45, metallicity_sigma=0.15,
)

# Erzeuge zwei Populationen
multi_gen = MultiPopulationMockGenerator(red_props, blue_props)
mock_two_pop = multi_gen.generate_two_population_mock(
    N_red=300,
    N_blue=450,
    verbose=True
)
```

### Use Case 4: Rejection Sampling (präzise DF)

```python
from empirical_mock_extensions import StarSamplerIntegration

generator = EmpiricalDFMockGenerator(props)
sampler = StarSamplerIntegration(generator)

# Nutze präzisere DF mit Rejection Sampling
mock_rej = sampler.sample_with_rejection(
    N_stars=1000,
    r_limits=(0.01, 5.0),
    v_limits=(0.1, 30.0),
    verbose=True
)
```

---

## 📊 Output Format

### DataFrame Spalten

Die `generate_mock_population()` gibt einen pandas DataFrame zurück mit:

| Spalte | Einheit | Beschreibung |
|--------|---------|-------------|
| `r_3d` | kpc | 3D Radius |
| `R_proj` | kpc | Projizierter Radius |
| `v_los` | km/s | Line-of-Sight Geschwindigkeit |
| `v_los_error` | km/s | Messfehler (Gauss σ=3 km/s) |
| `[Fe/H]` | dex | Metallizität |
| `[Fe/H]_error` | dex | Messfehler (Gauss σ=0.1 dex) |
| `x`, `y`, `z` | kpc | Kartesische Positionen |
| `vx`, `vy`, `vz` | km/s | Kartesische Geschwindigkeiten |

### Beispiel CSV Header

```
r_3d,R_proj,v_los,v_los_error,[Fe/H],[Fe/H]_error,x,y,z,vx,vy,vz
0.123,0.098,5.23,2.15,-2.15,0.08,0.045,0.078,0.095,3.2,1.8,-0.5
...
```

---

## ✅ Validierung

### Automatische Validierung

Nach der Erzeugung:

```python
generator.validate_mock_data(mock_data)
```

Das prüft:
- ✓ Räumliche Verteilung reproduziert
- ✓ Geschwindigkeitsdispersion σ_v stimmt überein
- ✓ Metallizitäts-Verteilung korrekt
- ✓ Alle Parameter innerhalb erwarteter Grenzen

### Manuelle Validierung

```python
import numpy as np

# Vergleiche σ_v
print(f"σ_v (Mock) = {mock_data['v_los'].std():.1f} km/s")
print(f"σ_v (Expected) = {props.sigma_v:.1f} km/s")

# Prüfe Metallizität
print(f"[Fe/H] (Mock) = {mock_data['[Fe/H]'].mean():.2f}")
print(f"[Fe/H] (Expected) = {props.metallicity_mean:.2f}")
```

---

## 🔧 Parameter-Erklärung

### Kinetische Parameter

- **`sigma_v`**: Geschwindigkeitsdispersion
  - Typisch: 5-15 km/s für dSph Galaxien
  - Aus: Radialgeschwindigkeits-Messungen
  
- **`beta_z`**: Anisotropie-Parameter
  - β = 0: Isotrop
  - β > 0: Radial anisotrop (vr² > vt²)
  - β < 0: Tangential anisotrop
  - Aus: Unterschied σ_major vs σ_minor
  
- **`v_rot`**: Interne Rotation
  - Typisch: 0-1 km/s (schwach)
  - Aus: Asymmetrie in Radialgeschwindigkeits-Profil

### Strukturparameter

- **`r_h`**: Halbmassenhalbradius
  - Definition: Radius der 50% der Masse enthält
  - Aus: Oberflächenhelligkeit-Profil Fit
  
- **`r_s`**: Plummer Scale Radius
  - Relation: r_s ≈ 0.7463 × r_h
  - Direkt verwendbar in Plummer-Modell
  
- **`q`**: Achsenverhältnis (b/a)
  - q = 1: Sphärisch
  - q < 1: Oblate (Scheibe-ähnlich)
  - Aus: Zwei-Achsen-Fit des Light Profile

### DM Parameter

- **`alpha_dm`**: gNFW Steigung
  - α = 0: Isothermer Kern
  - α = 1: NFW (Navarro-Frenk-White)
  - Aus: Jeans-Analyse oder Literatur
  
- **`rho_0`, `r_s_dm`**: DM Dichtenormalisierung & Skala
  - Aus: Jeans-Modell Fit

### Chemische Parameter

- **`metallicity_mean`**: Mittlere Metallizität [Fe/H]
  - Typisch: -2 bis -1 für UFD/dSph
  - Aus: Spektroskopie (Ca II Linien, etc.)
  
- **`metallicity_sigma`**: Metallizitäts-Dispersion
  - Typisch: 0.1-0.3 dex
  - Misst: Vielfalt der Populationen

---

## 🔍 Troubleshooting

### Problem: σ_v Stimmt nicht überein

```python
# Prüfe:
print(f"Erwartet: {props.sigma_v} km/s")
print(f"Erhalten: {mock_data['v_los'].std()} km/s")

# Überprüfe ob include_anisotropy aktiviert ist:
print(f"include_anisotropy: {props.include_anisotropy}")
```

**Lösung**: Falls zu unterschiedlich, prüfe:
1. Ob Random Seed korrekt ist
2. Ob N_stars groß genug ist (≥ 1000)
3. Ob sigma_v_func richtig definiert

### Problem: Zu wenige/viele Sterne akzeptiert

Bei Rejection Sampling:

```python
# Erhöhe r_limits & v_limits
mock = sampler.sample_with_rejection(
    N_stars=1000,
    r_limits=(0.001, 10.0),    # ← größer
    v_limits=(0.1, 50.0),      # ← größer
)
```

### Problem: Selektionsbias wird nicht angewendet

```python
# Stelle sicher dass selection_function definiert ist
def my_selection_func(R):
    # Innere Sterne weniger wahrscheinlich
    return np.exp(-R / 0.5)  # scale 0.5 kpc

props.selection_function = my_selection_func
props.include_selection_bias = True
```

---

## 📚 Nächste Schritte

1. **Mit Ihren Daten testen**:
   ```python
   # Lade echte Daten
   real_data = pd.read_csv('your_galaxy_data.csv')
   
   # Extrahiere Parameter
   extractor = JeansAnalysisExtractor()
   props, _ = extractor.extract_from_csv('your_galaxy_data.csv')
   
   # Erzeuge Mock
   generator = EmpiricalDFMockGenerator(props)
   mock = generator.generate_mock_population(2000)
   ```

2. **Nutze mit Jeans_Analyse_anisotrop.py**:
   ```python
   # Lade Mock-Katalog in Ihre Jeans-Analyse
   # Vergleiche Fitresultate mit echten Daten
   ```

3. **Bootstrap-Fehleranalyse**:
   ```python
   # Erzeuge 100x Mock-Kataloge
   # Fitten Sie alle
   # Berechnen Sie echte Unsicherheiten
   ```

---

## 📖 Vollständige Dokumentation

Siehe `tutorial_empirical_mock.py` für 5 komplette Beispiele mit allen Details.

---

## 💡 Tipps & Best Practices

1. **Immer mit `random_seed` arbeiten** für Reproduzierbarkeit
2. **Validieren Sie** dass Mock-Daten echte Eigenschaften reproduzieren
3. **Starten Sie klein** (N=500) und erhöhen Sie dann
4. **Nutzen Sie Rejection Sampling** für höhere Präzision
5. **Dokumentieren Sie alle Parameter** - speichern Sie GalaxyProperties mit Mock-Katalog

---

**Viel Erfolg bei der Mock-Daten Erzeugung! 🚀**
