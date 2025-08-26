# -*- coding: utf-8 -*-
"""
Created on Tue May 20 15:54:27 2025

@author: micro
"""

import sfw
import star_sampler
import numpy as np
import matplotlib.pyplot as plt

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

# 4. Visualisierung (Positionen)
plt.scatter(samples[0], samples[1], s=1, alpha=0.5)
plt.xlabel("x (kpc)")
plt.ylabel("y (kpc)")
plt.title("Mock-Sternverteilung – Cusp I Modell")
plt.axis('equal')
plt.show()
