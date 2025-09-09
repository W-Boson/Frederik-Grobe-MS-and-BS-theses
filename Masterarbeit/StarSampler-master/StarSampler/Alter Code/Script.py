# -*- coding: utf-8 -*-
"""
Created on Thu May 15 15:57:58 2025

@author: micro
"""

import sfw
import star_sampler
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.append("/pfad/zu/deinem/verzeichnis")

# Definiere die Parameter für das SFW-Modell
#Die Parameter für das Strigari-Frenk-White (SFW) Modell stammen aus 
#Abschnitt 4.3 des Dokuments StarSampler: A Code for Sampling Phase Space Coordinates of Stellar Systems. 
#Die exakten Werte sind in Figure 5 angegeben und beziehen sich auf das Modell für die ‘metal-rich’ stellare Population der Sculptor-Zwerggalaxie.
#Die vollständige Parameterliste lautet:
#model_param=[a,d,e,Ec,rlim,b0,b1,α,q,Jβ,ρd,rd,αd,βd,γd]

#Die spezifischen Werte für die Sculptor-Zwerggalaxie sind:
#[2,−5.3,2.5,0.16(Φd),1.5,0,−9,1,6.9,0.086rdΦd,8×107,0.694,1.0,3.0,1.0]
#mit Φd=4πGρdrd2Φd​=4πGρd​rd2​.


params = {
    "a": 5.30, "d": -3.74, "e": 0.948, "Ec": 0.268,
    "rlim": 3.91, "b0": 0, "b1": -14.0, "alp": 1,
    "q": 6.43, "Jb": 0.286, "rho": 0.703,
    "rs": 0.183, "alpha": 1.0, "beta": 3.0, "gamma": 1.17
}

# Erstelle das SFW-Modell-Objekt
model = sfw.SFW(**params)

# Anzahl der Sterne, die gesampelt werden sollen
num_stars = 10000

# Generiere Mock-Daten mit Rejection Sampling
samples = star_sampler.rejection_sample(model, samplesize=num_stars)

# Überprüfe die Form der Daten
print("Mock-Daten Shape:", samples.shape)  # Sollte (10000, 6) sein

# np.savetxt("sfw_mock_data.txt", samples)

# loaded_samples = np.loadtxt("sfw_mock_data.txt")


r = samples[0, :]      # Radius
vr = samples[1,:]     # Radiale Geschwindigkeit
vt = samples[2,:]     # Tangentialgeschwindigkeit

# Zufällige Winkel für die 3D-Umwandlung
theta = np.arccos(2 * np.random.rand(len(r)) - 1)  # Polwinkel (0 bis π)
phi = 2 * np.pi * np.random.rand(len(r))  # Azimutwinkel (0 bis 2π)

# Umwandlung in kartesische Geschwindigkeiten
vx = vr * np.sin(theta) * np.cos(phi) + vt * np.cos(theta) * np.cos(phi)
vy = vr * np.sin(theta) * np.sin(phi) + vt * np.cos(theta) * np.sin(phi)
vz = vr * np.cos(theta) - vt * np.sin(theta)

# Neue Matrix mit kartesischen Geschwindigkeiten
cartesian_samples = np.column_stack([vx, vy, vz])

print("Erste 5 Zeilen der kartesischen Geschwindigkeiten:\n", cartesian_samples[:5])

plt.scatter(cartesian_samples[:, 0], cartesian_samples[:, 1], s=1, alpha=0.5)
plt.xlabel("x-Position (kpc)")
plt.ylabel("y-Position (kpc)")
plt.title("SFW-Modell: Kartesische Positionen der gesampelten Sterne")
plt.show()



