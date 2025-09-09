# Vergleich: Chang & Necib (2021) vs. Implementierter Code

## Zentrale Methodische Unterschiede

### 1. **MCMC-Framework und Bayesianische Analyse**

**Chang & Necib:**
- Verwenden **PyMultiNest** mit nested sampling für vollständige Bayesianische Inferenz
- Implementieren **zweistufige Analyse**: zuerst Lichtprofilfit, dann vollständige Jeans-Analyse
- Berechnen Bayesian Evidence und Bayes-Faktoren für Modellvergleiche
- Explizite Prior-Untersuchung der Sensitivität auf γ-Priors

**Implementierter Code:**
- Nutzt **Differential Evolution** gefolgt von **L-BFGS-B** Optimierung
- Direkte Maximum-Likelihood-Schätzung ohne vollständige posterior sampling
- Keine explizite Bayesianische Evidenz-Berechnung
- Vereinfachte Prior-Behandlung über Log-Space-Transformation

### 2. **Mock-Daten-Generierung**

**Chang & Necib:**
- Nutzen **STARSAMPLER** mit vollständiger Phasenraum-Sampling über Distributionsfunktionen
- Vier systematische Parametersets (I-IV) mit unterschiedlichen Massen und γ-Werten
- 10 Realisierungen pro Konfiguration für statistische Robustheit
- Explizite Behandlung der "Embeddedness" (r*/rs Verhältnisse)

**Implementierter Code:**
- Verwendet **rejection_sample** mit derselben STARSAMPLER-Bibliothek
- Ähnliche Parameterkonfiguration, aber fokussiert auf einzelne Szenarien
- Weniger systematische Variation der "Embeddedness"-Parameter
- Integrierte Plummer-Modell-Klasse für konsistente Stellar-Distribution

### 3. **Likelihood-Implementierung**

**Chang & Necib:**
- Strikte Trennung zwischen **unbinned** (kleine Samples) und **binned** Ansätzen
- Asymmetrische Poisson-Unsicherheiten für binned Analyse
- Explizite Behandlung unterschiedlicher Messfehlerbereiche (Δv = 0, 2, 5 km/s)

**Implementierter Code:**
- **Hybrid-Ansatz**: kombiniert unbinned und binned likelihood in einem Framework
- Gaußsche + Poisson-Komponenten für binned Analyse
- Adaptive Bin-Auswahl basierend auf √N-Kriterium
- Erweiterte numerische Stabilisierung (σ_err ≥ 1e-3)

### 4. **Numerische Optimierungsstrategien**

**Chang & Necib:**
- Konservative nested sampling mit nlive = 100-1000
- Evidence tolerance = 0.25 für hohe Genauigkeit
- Explizite Konvergenz-Diagnostik über multiple chains

**Implementierter Code:**
- Zweistufige Optimierung: global (DE) → lokal (L-BFGS-B)
- Adaptive Timeout-Kontrolle (300s maximum)
- Callback-basierte Abbruchkriterien
- Log-Parameter-Space für verbesserte numerische Stabilität

### 5. **Performance-Optimierungen**

**Chang & Necib:**
- Standard Python-Implementation ohne explizite Parallelisierung
- Fokus auf statistische Robustheit über Geschwindigkeit

**Implementierter Code:**
- **Numba JIT-Compilation** für kernfunktionen (10²-10³× Beschleunigung)
- **ThreadPoolExecutor** für Heatmap-Parallelisierung
- **LRU-Caching** für σ_los-Berechnungen
- Interpolator-basierte Heatmap-Generierung

### 6. **Erweiterte Analysefunktionen**

**Chang & Necib:**
- Systematische spatial selection studies (R < R₁/₂, R > R₁/₂)
- Embeddedness-Variation (r* = {0.2, 0.5, 1.0} × rs)
- Detaillierte J-factor-Unsicherheitsanalyse
- Prior-Sensitivitäts-Studien für indirect detection

**Implementierter Code:**
- **Adaptive Heatmap-Refinement** (coarse-to-fine Strategie)
- **Mock-Validierungs-Pipeline** mit Faktor-Analyse
- Automatische diagnostische Plots und Qualitätskontrolle
- Integrierte Korrektur-Faktor-Berechnung

### 7. **Wissenschaftliche Erkenntnisse**

**Chang & Necib - Hauptresultate:**
- **≥10.000 Sterne** erforderlich für γ-Bestimmung
- Starke Prior-Abhängigkeit der J-factor Unsicherheiten
- Räumliche Verteilung wichtiger als reine Sternanzahl
- Systematische Unterschätzung bei kleinen Halos mit hohen Δv

**Implementierter Code - Zusätzliche Erkenntnisse:**
- **Quantitative Bias-Charakterisierung** durch Faktor-Analyse
- **Numerische Robustheit** bei extremen Parameterregimen
- **Skalierungsverhalten** der Optimierungsalgorithmen
- **Diagnostische Transparenz** für Modellfehler-Detektion

## Technische Innovationen des implementierten Codes

### **Numerische Effizienz:**
- **Hybride Massenberechnung**: analytisch für γ = 0,1; numerisch sonst
- **Vektorisierte Abel-Transformation** mit 200 Stützstellen
- **Cache-optimierte σ_los-Berechnung** mit Dictionary-Memoization

### **Robustheitsmechanismen:**
- **Singularitätsvermeidung**: x = max(r/rs, 10⁻⁹)
- **Finite-Value-Checks** nach kritischen Berechnungen
- **Memory-Management** mit pre-allocated Arrays

### **Wissenschaftliche Erweiterungen:**
- **CutoffNormalize** colormap für optimierte Heatmap-Visualisierung
- **Comprehensive Mock-Validation** mit statistischen Metriken
- **Windows-Kompatibilität** durch multiprocessing freeze_support

## Fazit

Der implementierte Code stellt eine **performance-optimierte, numerisch robuste** Weiterentwicklung der Chang & Necib Methodik dar, die die grundlegende wissenschaftliche Rigorosität beibehält, aber um praktische Analysewerkzeuge und Effizienzgewinne erweitert wird. Die Hauptunterschiede liegen in der **algorithmischen Implementation** (Optimierung vs. MCMC) und den **erweiterten Diagnosefähigkeiten**, während die **physikalischen Grundlagen und wissenschaftlichen Erkenntnisse** vollständig konsistent bleiben.