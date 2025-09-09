# -*- coding: utf-8 -*-
"""
Created on Tue Jun 24 14:42:02 2025

@author: micro
"""

import numpy as np
import sfw
import star_sampler

# 1. Parameter definieren (aus "Cusp I")
params = {
    "a": 5.3, "d": -3.74, "e": 0.948, "Ec": 0.268,
    "rlim": 3.0, "b0": 0, "b1": -14.0, "alp": 1,
    "q": 6.43, "Jb": 0.286,
    "rho": 6.4e7, "rs": 1.0,
    "alpha": 1.0, "beta": 3.0, "gamma": 1.0
}

# 2. Modell erstellen
model = sfw.SFW(**params)

# 3. Sterne samplen (z. B. 1000)
samples = star_sampler.rejection_sample(model, samplesize=100, r_vr_vt=True)

# ----- Schritt 1: Dein Sample einfügen -----
# Beispiel: hier das Sample als Variable `samples`
# Achte darauf, das komplette Tuple aus 6 Arrays (alle 100 Elemente lang) einzufügen:
  # <-- Ersetzen!

# ----- Schritt 2: Umwandeln in numpy-Array -----
try:
    samples = np.array(samples)
    print("✅ Sample erfolgreich in NumPy-Array konvertiert.")
except Exception as e:
    print("❌ Fehler beim Konvertieren:", e)
    exit()

# ----- Schritt 3: Format-Check -----
print("Shape:", samples.shape)
if samples.shape[0] != 6:
    print("⚠️ Erwartet 6 Zeilen (x, y, z, vx, vy, vz), aber erhalten:", samples.shape)
    samples = samples.T
    print("↪️ Transponiert. Neue Shape:", samples.shape)

# ----- Schritt 4: Zugriff auf Positionen und Geschwindigkeiten -----
try:
    positions = samples[:3]     # x, y, z
    velocities = samples[3:]    # vx, vy, vz

    r_proj = np.linalg.norm(positions[:2], axis=0)
    v_los = velocities[2]

    print(f"r_proj (min, max): {r_proj.min():.3f}, {r_proj.max():.3f}")
    print(f"v_los  (min, max): {v_los.min():.3f}, {v_los.max():.3f}")

    if np.any(np.isnan(r_proj)) or np.any(np.isnan(v_los)):
        print("⚠️ Warnung: NaN-Werte in r_proj oder v_los!")

    if np.any(~np.isfinite(r_proj)) or np.any(~np.isfinite(v_los)):
        print("⚠️ Warnung: Unendliche Werte in r_proj oder v_los!")

except Exception as e:
    print("❌ Fehler bei der Verarbeitung:", e)
    exit()
