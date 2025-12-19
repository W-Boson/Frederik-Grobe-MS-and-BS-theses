# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 10:20:33 2025

@author: micro
"""

import numpy as np
import matplotlib.pyplot as plt
import Plummer  # dein Plummer.py

# Fixe Parameter
rho0 = 6.4e7
rstar = 1.0
beta = 0.0

# Kombinationen (r_s, gamma)
combos = [(1.0, 1.0), (1.0, 0.0), (0.2, 1.0), (0.2, 0.0)]
labels = [r"r_s=1.0, γ=1.0",
          r"r_s=1.0, γ=0.0",
          r"r_s=0.2, γ=1.0",
          r"r_s=0.2, γ=0.0"]

# Radius-Gitter
r = np.logspace(-3, 1.3, 200)  # ~0.001–20 kpc

plt.figure(figsize=(7,5))

for (rs, gamma), lab in zip(combos, labels):
    # Modell mit diesen Parametern
    model = Plummer.Model(rho0=rho0, rs=rs, gamma=gamma,
                          rstar=rstar, rlim=25*rstar, vlim=40, beta=beta)
    sigma2 = np.array([model._sigma2_r_scalar(ri) for ri in r])
    sigma = np.sqrt(sigma2)
    plt.plot(r, sigma, label=lab)

plt.xscale("log")
plt.xlabel(r"r [kpc]")
plt.ylabel(r"$\sigma_r(r)$ [km/s]")
plt.legend()
plt.tight_layout()
plt.show()