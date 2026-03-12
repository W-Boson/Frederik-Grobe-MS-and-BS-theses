# Analytische DF Models - Dokumentation & Vergleich

## 🎯 Übersicht

Diese Sammlung bietet **analytische Distribution Function (DF) Modelle** basierend auf bewährten Methoden aus der wissenschaftlichen Literatur:

- **Zhu et al. (2016)**: Discrete chemo-dynamical models (Sculptor)
- **Walker & Penarrubia (2011)**: dSph dynamics
- **Watkins et al. (2013)**: JAM (Jeans Anisotropic MGE) models
- **Posti et al. (2015)**: Analytic DFs for elliptical galaxies

**Kernidee**: Nutze theoretisch fundierte, analytische Potentiale und DFs statt empirischer Rekonstruktion aus Daten.

---

## 📦 Modularstruktur

### 1. **GrNFWPotential** - Gravitationspotential

Implementiert generalisiertes NFW Profil:

```
ρ(r) = ρ_s / [(r/r_s)^α * (1 + r/r_s)^(3-α)]
```

**Parameter**:
- `rho_0` [M_sun/pc³]: Dichtenormalisierung
- `r_s` [kpc]: Skalierungsradius
- `alpha`: Innere Steigung
  - α = 0: Cored (flacher Kern)
  - α = 0.5: Intermediate
  - α = 1: NFW (Navarro-Frenk-White)
  - α = 2: Moore Profile

**Methoden**:
- `density(r)`: 3D Dichte ρ(r)
- `enclosed_mass(r)`: M(<r) analytisch/numerisch
- `potential(r)`: Φ(r) = -GM(<r)/r
- `escape_velocity(r)`: v_esc(r) = √(-2Φ)

**Besonderheit**: Analytische Lösungen wo möglich, numerische Integration sonst.

---

### 2. **PlummerProfile** - Sternenprofil

Analytisches Plummer-Profil für Sternendichte:

```
ν(r) = (3M)/(4πb³) * (1 + r²/b²)^(-5/2)
```

**Vorteil**: Vollständig analytisch lösbar

**Methoden**:
- `density_3d(r)`: 3D Dichte
- `surface_density(R)`: 2D projizierte Dichte Σ(R)
- `cumulative_mass_3d(r)`: M(<r) in 3D
- `cumulative_mass_2d(R)`: M(<R) in 2D

---

### 3. **ActionIntegralDF** - f(J_R, J_z, L_z)

Die "Workbench" für analytische DFs basierend auf Action Integrals:

```
f(J_R, J_z, L_z) = A * (J_R + J_z)^(-p) * L_z^q
```

**Parameter** (via `DFParameters`):
- `p`: Power-law slope in (J_R + J_z)
- `q`: Power-law slope in L_z
- `beta_r`: Radiale Anisotropie
- `norm`: DF Normalisierung

**Referenzen**:
- Zhu et al. (2016): f(J) DFs für Sculptor
- Posti et al. (2015): Elliptical galaxy DFs

**Methode**:
```python
df_params = DFParameters(p=2.0, q=0.5, beta_r=0.0, norm=1e-6)
df = ActionIntegralDF(potential, density, df_params)
Jr, Jz, Lz = df.sample_actions(N_stars=1000)
```

---

### 4. **IsotropicPowerLawDF** - f(E)

Die **einfachste** analytische DF:

```
f(E) = A * (-E)^α    für E < 0 (gebunden)
f(E) = 0             für E ≥ 0 (ungebunden)
```

Wobei `E = v²/2 + Φ(r)` ist die Gesamtenergie.

**Vorteile**:
- Sehr schnell
- Keine komplexe Mathematik
- Häufig in Literatur

**Parameter**:
- `alpha`: DF slope (typisch 1.5-3.0)
  - Flacher (α~1.5): Mehr zentrale Konzentration
  - Steiler (α~3.0): Mehr ausgedehnte Verteilung

**Literatur**:
- Plummer (1911)
- Hernquist (1990)
- Evans & Collett (1997)

---

### 5. **TwoComponentAnalyticDF** - RED + BLUE

Kombiniert zwei separate DFs für zwei Populationen:

```
f_total(J, [Fe/H]) = f_red(J) + f_blue(J)
```

Jede Komponente hat:
- Eigenes räumliches Profil (r_h, b)
- Eigene DF Parameter (p, q)
- Eigene Anisotropie (β)

**Basiert auf**:
- Zhu et al. (2016) Sculptor mit metallreicher und metallärmer Population
- Amorisco & Evans (2012b) multi-population dynamics

**Verwendung**:
```python
df_2c = TwoComponentAnalyticDF(
    potential, red_density, blue_density,
    red_df_params, blue_df_params
)
result = df_2c.sample_two_populations(N_red=300, N_blue=450)
```

---

## 🔍 DF-Auswahl Guide

### **Einfache Szenarien**:

**IsotropicPowerLawDF** verwenden wenn:
- ✅ Schnelle Ergebnisse gebraucht
- ✅ Keine Anisotropie vorhanden
- ✅ Keine Rotation
- ✅ Sphärisches System

```python
df = IsotropicPowerLawDF(potential, alpha=2.5)
r, v = df.sample_particles(N_stars=1000)
```

### **Realistische dSph-Systeme**:

**ActionIntegralDF** verwenden wenn:
- ✅ Anisotropie wichtig
- ✅ Rotation vorhanden
- ✅ Wirklich elliptisch
- ✅ Theoretische Kontrolle wichtig

```python
df_params = DFParameters(p=2.5, q=0.8, beta_r=0.1, norm=1e-6)
df = ActionIntegralDF(potential, density, df_params)
Jr, Jz, Lz = df.sample_actions(N_stars=1000)
```

### **Multi-Population Systeme**:

**TwoComponentAnalyticDF** verwenden wenn:
- ✅ Zwei klare Metallizitäts-Populationen
- ✅ Unterschiedliche räumliche Profile (RED zentraler)
- ✅ Unterschiedliche Kinematik
- ✅ Wie Sculptor, Carina, etc.

```python
df_2c = TwoComponentAnalyticDF(potential, red_dens, blue_dens,
                               red_params, blue_params)
mock = df_2c.sample_two_populations(300, 450)
```

---

## 📊 Literatur-Referenzen

### Direkt implementiert:

1. **Zhu et al. (2016)** - "Discrete chemo-dynamical model of Sculptor"
   - Action integral DFs: f(J_R, J_z, L_z)
   - Two-component Modellierung
   - Core vs Cusp Diskussion

2. **Watkins et al. (2013)** - "Discrete JAM models"
   - JAM Jeans equations
   - Anisotropie-Behandlung
   - Velocity moments

3. **Posti et al. (2015)** - "Analytic DFs for elliptical galaxies"
   - Power-law action-based DFs
   - Elliptische Geometrie
   - Rotation

4. **Walker & Penarrubia (2011)** - "dSph mass profiles"
   - Virial mass estimates
   - Dynamical modeling
   - Halo constraints

### Grundlagen:

5. **Binney & Tremaine (2008)** - "Galactic Dynamics"
   - DF theory foundations
   - Action integrals
   - Jeans equations

---

## 💡 Vor- und Nachteile

| Aspekt | Analytisch | Empirisch |
|--------|-----------|----------|
| **Theoriebase** | ✅ Fundiert | ⚠️ Phänomenologisch |
| **Geschwindigkeit** | ✅ Schnell | ⚠️ Mittelmäßig |
| **Flexibilität** | ⚠️ Begrenzt | ✅ Sehr flexibel |
| **Daten-Reproduktion** | ⚠️ Approximativ | ✅ Exakt |
| **Extrapolation** | ✅ Möglich | ❌ Schwierig |
| **Validierung** | ✅ Mit Theory | ⚠️ Mit Data |
| **Parameter-Intuition** | ✅ Klar | ⚠️ Implizit |
| **N-Body Vergleich** | ✅ Direkt | ❌ Indirekt |

---

## 🚀 Schnellstart

### Installation

```python
from analytical_df_models import (
    GrNFWPotential,
    IsotropicPowerLawDF,
    ActionIntegralDF,
    PlummerProfile,
    DFParameters
)
```

### Minimal Example (Isotropic)

```python
# 1. Potential
pot = GrNFWPotential(rho_0=6.4e7, r_s=1.0, alpha=0.5)

# 2. DF
df = IsotropicPowerLawDF(pot, alpha=2.5)

# 3. Sample
r, v = df.sample_particles(N_stars=1000, r_max=5.0)
```

### Realistic Example (Action Integral)

```python
# 1. Potential + Density
pot = GrNFWPotential(6.4e7, 1.0, 1.0)
dens = PlummerProfile(total_mass=1e7, scale_radius=0.3)

# 2. DF Parameters
params = DFParameters(p=2.0, q=0.5, beta_r=0.0, norm=1e-6)

# 3. DF + Sample
df = ActionIntegralDF(pot, dens, params)
Jr, Jz, Lz = df.sample_actions(N_stars=1000)
```

---

## 📈 Vergleich: gNFW Steigungen

Testen Sie verschiedene DM Profile:

```python
for alpha in [0.0, 0.5, 1.0]:  # Core, Intermediate, NFW
    pot = GrNFWPotential(6.4e7, 1.0, alpha)
    df = IsotropicPowerLawDF(pot)
    r, v = df.sample_particles(500)
    print(f"α={alpha}: <r>={r.mean():.3f}, M(<1kpc)={pot.enclosed_mass(1.0):.2e}")
```

**Ergebnis**: Core vs Cusp wird durch r-Profile und M(<r) unterscheidbar!

---

## 🎓 Wissenschaftliche Anwendungen

### 1. **Testen von Dark Matter Modellen**

```python
# Vergleiche Core vs NFW
core = GrNFWPotential(6.4e7, 1.0, alpha=0.0)
nfw = GrNFWPotential(6.4e7, 1.0, alpha=1.0)

# Sample beide
df_core = IsotropicPowerLawDF(core)
df_nfw = IsotropicPowerLawDF(nfw)

# Vergleiche Ergebnisse mit echten Daten
# → Welches Modell passt besser?
```

### 2. **Bootstrap-Fehleranalyse**

```python
# Erzeuge 100 Mock-Kataloge mit leicht variierten Parametern
results = []
for i in range(100):
    alpha = np.random.normal(0.5, 0.1)  # Variiere α
    pot = GrNFWPotential(6.4e7, 1.0, alpha)
    df = IsotropicPowerLawDF(pot, alpha=2.5)
    r, v = df.sample_particles(1000)
    results.append({'sigma_v': v.std()})

# Berechne echte Unsicherheiten
sigma_sigma_v = np.std([r['sigma_v'] for r in results])
```

### 3. **Publikationsqualität Modelle**

Nutze analytische DFs für theoretische Vorhersagen:

```python
# Definiere Best-Fit DM Modell (aus Jeans-Analyse)
best_pot = GrNFWPotential(6.4e7, 1.0, 0.5)

# Nutze analytische DF um Vorhersagen zu machen
# (nicht von einzelnen Stern-Simulationen abhängig)
df = ActionIntegralDF(best_pot, star_dens, best_params)
mock_1000 = df.sample_actions(1000)
mock_5000 = df.sample_actions(5000)

# → Kann zeigen wie bessere Daten Constraints verbessern würde
```

---

## ⚙️ Parameter-Tuning

### gNFW Slope `alpha`

- **α = 0**: Cored profile
  - Flacher Zentrum
  - Typisch für dwarfs mit Feedback
  - Langsamer Aufstieg am Anfang

- **α = 0.5-1.0**: Intermediate
  - Balanciert zwischen Core und NFW
  - Häufigster Fall in beobachteten dwarfs

- **α = 1**: NFW profile
  - Cold Dark Matter Erwartung
  - Kuspy Zentrum
  - Rapid Aufstieg am Anfang

- **α = 2**: Moore profile (selten)

### DF Slope `p` (Action Integral)

- **p = 1.5**: Flach
  - Mehr zentrale Konzentration
  - Höhere zentrale Dichte

- **p = 2.0-2.5**: Standard
  - Balance zwischen zentral und ausgedehnt
  - Typisch in Literatur

- **p = 3.0+**: Steil
  - Mehr ausgedehnte Sterne
  - Niedrigere zentrale Dichte

### Normalisierung `norm`

```python
# Typische Werte
norm = 1e-5   # für M ~ 1e7 M_sun
norm = 1e-6   # für M ~ 1e8 M_sun
```

---

## 🔗 Integration mit bestehenden Code

### Mit `empirical_mock_generator.py`

```python
# Nutze analytische DF um "Ground Truth" zu definieren
analytic_props = GalaxyProperties(
    sigma_v=9.2,  # Ergebnis von analytischer DF
    beta_z=0.1,   # Aus ActionIntegralDF
    ...
)

# Dann nutze empirisch für Data-Driven Erweiterung
empirical_gen = EmpiricalDFMockGenerator(analytic_props)
```

### Mit `Jeans_Analyse_anisotrop.py`

```python
# Fit Jeans-Modell an echte Daten
jeans_result = fit_jeans_model(real_data)

# Nutze analytische DF mit Best-Fit Parametern
best_pot = GrNFWPotential(
    rho_0=jeans_result['rho_0'],
    r_s=jeans_result['r_s'],
    alpha=jeans_result['alpha']
)

df = IsotropicPowerLawDF(best_pot)
mock = df.sample_particles(5000)

# Vergleiche: Welche Jeans-Constraints gibt Mock?
```

---

## 🎯 Empfehlungen

### Für Ultra-Faint Dwarfs (UMi, Segue):

```python
# Einfache isotrope Modelle meist ausreichend
df = IsotropicPowerLawDF(
    potential=GrNFWPotential(6.4e7, 1.0, 0.5),
    alpha=2.5
)
```

### Für Classical Dwarfs (Sculptor, Carina):

```python
# Action integral für Anisotropie
df = ActionIntegralDF(
    potential=...,
    density=...,
    df_params=DFParameters(p=2.5, q=0.8, beta_r=0.1, norm=1e-6)
)
```

### Für zwei-Population Systeme:

```python
# Two-component DF
df = TwoComponentAnalyticDF(...)
```

---

## 📚 Weitere Ressourcen

- Siehe `tutorial_analytical_df.py` für 5 komplette Beispiele
- Siehe `empirical_mock_generator.py` für Data-Driven Pendant
- Siehe Zhu et al. (2016) für Original-Paper

---

**Viel Erfolg mit der analytischen DF Mock-Erzeugung!** 🚀
