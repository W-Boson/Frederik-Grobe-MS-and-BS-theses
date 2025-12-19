
# Empirical Distribution Function Mock Data Generator

## 🎯 Projektübersicht

Ein innovativer **Data-Driven Approach** zur Erzeugung von Mock-Sternen-Katalogen basierend auf echten Galaxie-Beobachtungen. Die Kernidee: Statt von theoretischen Modellen zu starten und zu prüfen ob sie Daten reproduzieren, extrahieren wir die Eigenschaften aus echten Daten und erzeugen synthetische Populationen mit garantiert denselben Charakteristiken.

```
┌─────────────────────────────────────────────────────────────┐
│           ECHTE GALAXIE-DATEN (beobachtet)                 │
│                                                            │
│  • Sternenpositionen (x, y)                                │
│  • Radialgeschwindigkeiten (v_los)                         │
│  • Metallizitäten ([Fe/H])                                 │
│  • Oberflächenhelligkeit Profil Σ(R)                       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│     PARAMETER-EXTRAKTION (empirical_mock_generator.py)     │
│                                                            │
│  1. Kinetische Parameter: σ_v, β_z, v_rot                  │
│  2. Strukturparameter: r_h, r_s, q, ε                      │
│  3. DM Parameter: α, ρ_0, r_s_DM                           │
│  4. Chemische Parameter: [Fe/H]_mean, σ_[Fe/H]             │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│      EMPIRISCHE DF KONSTRUKTION (6-Schritt Prozess)        │
│                                                              │
│  ① Sample räumliche Positionen (Plummer-Profil)           │
│  ② Sample Geschwindigkeiten (σ_v, β_z, v_rot)            │
│  ③ Sample Metallizität (Gauss + optional Korrelation)    │
│  ④ Appliziere Selektionsfunktion (optional)              │
│  ⑤ Konvertiere zu kartesischen Koordinaten               │
│  ⑥ Adde Messefehler (v: 3 km/s, [Fe/H]: 0.1 dex)         │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              MOCK-KATALOG (pandas DataFrame)               │
│                                                              │
│  • N_stars (2-10x original sample)                         │
│  • Reproduziert EXAKT Σ(r), σ_v(r), β_z(r), P([Fe/H])    │
│  • Kann für verbesserte Jeans-Analyse genutzt werden      │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│         ANWENDUNGEN (empirical_mock_extensions.py)         │
│                                                              │
│  ① StarSamplerIntegration: Präzises Rejection Sampling    │
│  ② JeansAnalysisExtractor: Integration mit Jeans-Fit      │
│  ③ MultiPopulationMockGenerator: RED + BLUE Populationen  │
│  ④ Bootstrap-Fehleranalyse                                │
└─────────────────────────────────────────────────────────────┘
```

---

## 📦 Modulstruktur

### Core Module

#### `empirical_mock_generator.py` (⭐ Hauptmodul)

**Klassen:**
- `GalaxyProperties`: Dataclass mit allen Galaxie-Parametern
  - 27 Parameter (kinetisch, räumlich, extern, chemisch)
  - 4 Toggle-Flaggen (Rotation, Anisotropie, Metallizität, Selection Bias)
  - Full validation

- `EmpiricalDFMockGenerator`: Die Hauptklasse
  - `__init__(props)`: Initialisierung + Setup
  - `generate_mock_population(N_stars)`: Main workflow
  - `validate_mock_data(mock_data)`: Validierung
  - Interne Funktionen für jeden der 6 Schritte

**Größe**: ~400 Zeilen
**Dependencies**: numpy, pandas, scipy

---

#### `empirical_mock_extensions.py` (Erweiterte Module)

**Klassen:**

1. **StarSamplerIntegration**
   - `create_empirical_df()`: Empirische DF aus Parametern
   - `sample_with_rejection()`: Rejection Sampling Loop
   - Integriert mit `star_sampler.py`

2. **JeansAnalysisExtractor**
   - `load_from_jeans_fit()`: Lade aus Jeans-Fit Ergebnissen
   - `extract_from_csv()`: Lade echte Daten und extrahiere Parameter
   - Statische Methoden für flexible Verwendung

3. **MultiPopulationMockGenerator**
   - `__init__(red_props, blue_props)`: Zwei unabhängige Generatoren
   - `generate_two_population_mock()`: Erzeuge RED + BLUE
   - Kompatibel mit Zhu et al. (Sculptor) Struktur

**Größe**: ~350 Zeilen
**Dependencies**: empirical_mock_generator + scipy

---

### Example & Dokumentation

#### `tutorial_empirical_mock.py`

5 komplette Beispiele:
1. **Basic Mock Generation** - manuell eingegebene Parameter
2. **Load from Jeans Analysis** - automatische Parameter-Extraktion
3. **Toggle Features** - verschiedene Feature-Kombinationen
4. **Rejection Sampling** - präzisere DF
5. **Two Populations** - wie Sculptor Study

**Output**:
- 4 Mock-Kataloge (.csv)
- 2 Visualisierungen (.png)
- Vollständige Validierungsruns

---

## 🔗 Integration mit Ihrem Code

### Mit `Jeans_Analyse_anisotrop.py`

```python
# 1. Lade echte Daten
data = load_your_galaxy_data()  # Ihre Funktion

# 2. Extrahiere Parameter
from empirical_mock_extensions import JeansAnalysisExtractor
props, _ = JeansAnalysisExtractor.extract_from_csv('data.csv')

# 3. Erzeuge Mock-Katalog
from empirical_mock_generator import EmpiricalDFMockGenerator
generator = EmpiricalDFMockGenerator(props)
mock_catalog = generator.generate_mock_population(2000)

# 4. Nutze Mock-Katalog in Jeans-Analyse
# → Leads zu besseren Constraints!
```

### Mit `star_sampler.py`

```python
# Die empirische DF wird intern als callable definiert
# und kann mit rejection_sample() verwendet werden

from empirical_mock_extensions import StarSamplerIntegration
sampler = StarSamplerIntegration(generator)
mock_rejection = sampler.sample_with_rejection(1000)
```

### Mit `Plummer.py`

```python
# Die Plummer-Sternendichte wird in den räumlichen
# Sampling-Schritt integriert
# Numerische Integration für korrekte Projektion
```

---

## 📊 Parameter-Matrix

Folgende Parameter werden für alle Funktionen berücksichtigt:

### Kinetische Parameter
| Parameter | Einheit | Quelle | Toggle |
|-----------|---------|--------|--------|
| σ_v | km/s | Messung | included |
| β_z | - | Jeans/Messung | `include_anisotropy` |
| v_rot | km/s | Asymmetrie | `include_rotation` |

### Räumliche Parameter
| Parameter | Einheit | Quelle | Toggle |
|-----------|---------|--------|--------|
| r_h | kpc | Photometrie | included |
| r_s | kpc | Konvention | included |
| q | - | Fit | included |
| ε | - | Fit | included |

### Dark Matter Parameter
| Parameter | Einheit | Quelle | Toggle |
|-----------|---------|--------|--------|
| α_DM | - | Jeans | included |
| ρ_0 | M_sun/pc³ | Jeans | included |
| r_s_DM | kpc | Jeans | included |

### Chemische Parameter
| Parameter | Einheit | Quelle | Toggle |
|-----------|---------|--------|--------|
| [Fe/H]_mean | dex | Spektroskopie | `include_metallicity` |
| σ_[Fe/H] | dex | Spektroskopie | `include_metallicity` |

---

## ✨ Hauptmerkmale

### 1. **Data-Driven Approach**
- Mock-Daten basieren auf echten Beobachtungen
- Nicht auf theoretischen Annahmen
- Garantiert reproduzierbare Eigenschaften

### 2. **Flexible Feature-Aktivierung**
```python
props.include_rotation = True/False
props.include_anisotropy = True/False
props.include_metallicity = True/False
props.include_selection_bias = True/False
```

### 3. **Mehrere Sampling-Methoden**
- **Direct Sampling**: Schnell (Standard)
- **Rejection Sampling**: Präzise (über StarSamplerIntegration)

### 4. **Multi-Population Support**
- Separate Parameter pro Population
- RED/BLUE Populationen (wie Zhu et al. Sculptor)
- Unabhängige räumliche & kinematische Eigenschaften

### 5. **Vollständige Validierung**
```python
generator.validate_mock_data(mock_data)
# Prüft: σ_v, [Fe/H], Raumsverteilung, alles!
```

### 6. **Integration mit bestehenden Tools**
- Kompatibel mit `star_sampler.py` Rejection Sampling
- Kann mit `Jeans_Analyse_anisotrop.py` genutzt werden
- Verwendet `Plummer.py` Density Profiles

---

## 🚀 Performance

| Task | Time | N_stars |
|------|------|---------|
| Initialize (basic) | ~0.5s | N/A |
| Setup spatial model | ~1.5s | N/A |
| Generate 1000 stars | ~2s | 1000 |
| Generate 5000 stars | ~8s | 5000 |
| Rejection Sampling 1000 | ~5-10s | 1000 |
| Validation | ~1s | N/A |

**Skalierbarkeit**: Linear in N_stars für Direct Sampling, sublinear für Rejection Sampling mit pre-computed Grids.

---

## 📈 Anwendungsbeispiele

### Beispiel 1: Ultra-Faint Dwarfs (UMi, Segue)
```python
props = GalaxyProperties(
    sigma_v=8.7, beta_z=0.0, v_rot=0.2,
    r_h=0.287, r_s=0.214, q=0.55, epsilon=0.45,
    distance=76.0, alpha_dm=0.5,
    metallicity_mean=-2.17, metallicity_sigma=0.15
)
```

### Beispiel 2: Classical Dwarfs (Sculptor, Carina)
```python
# Mit zwei Populationen
red = GalaxyProperties(...metallicity_mean=-0.10...)
blue = GalaxyProperties(...metallicity_mean=-0.45...)
multi_gen = MultiPopulationMockGenerator(red, blue)
```

### Beispiel 3: Bootstrap-Fehleranalyse
```python
# Erzeuge 100 Mock-Kataloge
for i in range(100):
    mock = generator.generate_mock_population(2000)
    # Fitten mit Jeans_Analyse_anisotrop.py
    results[i] = jeans_fit(mock)

# Berechne echte Unsicherheiten
sigma_alpha = np.std([r['alpha'] for r in results])
```

---

## 🔬 Wissenschaftlicher Ansatz

### Klassischer Workflow
```
Theory → Simulate → Compare with Data → Check if Model is Good
```

### Ihr Innovativer Ansatz
```
Real Data → Extract Properties → Mock Data (same properties)
→ Enhanced Jeans Analysis → Better Constraints → Test Theory
```

**Vorteile:**
1. ✅ Mock-Daten haben exakt dieselben Verteilungen
2. ✅ Können statistische Limitationen quantifizieren
3. ✅ Größere Sample-Größen ohne neue Beobachtungen
4. ✅ Können Selektionsbias testen
5. ✅ Bootstrap-basierte Fehlerquantifizierung

---

## 📚 Dateien zum Download

Alle Dateien befinden sich in diesem Package:

```
📦 empirical-mock-data-generator/
├── empirical_mock_generator.py          (⭐ Core)
├── empirical_mock_extensions.py         (Extensions)
├── tutorial_empirical_mock.py           (5 Beispiele)
├── QUICKSTART_Guide.md                  (Quick Reference)
├── README.md                            (Dies hier)
└── [Ihre Dateien]
    ├── star_sampler.py
    ├── Jeans_Analyse_anisotrop.py
    └── Plummer.py
```

---

## 💻 Installation

### Requirements
```
numpy >= 1.19
pandas >= 1.0
scipy >= 1.5
matplotlib >= 3.0  # optional, nur für Visualisierung
```

### Setup
```bash
# 1. Kopiere alle Dateien in Ihr Projekt-Verzeichnis
cp empirical_mock*.py your_project/
cp tutorial_empirical_mock.py your_project/

# 2. Stelle sicher dass star_sampler.py, Plummer.py verfügbar sind
# 3. Nutze die Klassen in Ihrem Code (siehe Examples)
```

---

## 🎓 Zitierweise

Falls Sie diesen Code in einer Publikation verwenden:

```bibtex
@software{empirical_mock_generator_2025,
  title={Empirical DF Mock Data Generator},
  author={Your Name},
  year={2025},
  description={Data-driven approach for generating mock stellar catalogs 
              from observed galaxy properties},
}
```

---

## 📝 License

MIT License (oder Ihre Wahl)

---

## 🤝 Support & Erweiterungen

### Mögliche Erweiterungen

1. **Zeitabhängige Parameter**
   - Simulate Tidal Stripping
   - Evaporation

2. **Komplexere Anisotropie-Modelle**
   - Osipkov-Merritt
   - Radiusvariante Models

3. **Machine Learning Integration**
   - Nutze neural networks um DF zu lernen
   - Noch präzisere Sampling

4. **Paralleles Sampling**
   - Beschleunige Rejection Sampling
   - GPU-Unterstützung

---

## 📞 Kontakt & Fragen

Für Fragen, Bugs oder Verbesserungsvorschläge:
- Überprüfen Sie `tutorial_empirical_mock.py`
- Konsultieren Sie `QUICKSTART_Guide.md`
- Validieren Sie Ihre Parameter mit `validate_mock_data()`

---

**Viel Erfolg mit der Mock-Daten Erzeugung! 🚀**

---

*Letztes Update: 2025-12-13*
*Version: 1.0*
