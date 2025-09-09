# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 14:22:06 2025

@author: micro
"""

import numpy as np
import matplotlib.pyplot as plt

# ======= Einasto-Profil =======
def einasto_density(r, rho_2, r_2, alpha):
    d_n = 3 / alpha
    exponent = -d_n * ((r / r_2)**alpha - 1)
    exponent = np.clip(exponent, -700, 700)
    return rho_2 * np.exp(exponent)

# ======= Radiuswerte (log-spaced) =======
r_vals = np.logspace(-2, 1, 300)  # von 0.01 bis 10 kpc

# ======= Beispiel-Parameterkombinationen =======
param_sets = [
    (1e7, 0.5, 0.3),   # typische Cusp-I-Startwerte
    (1e7, 0.8, 0.5),   # True-Werte aus Core III
    (1e7, 0.7, 0.26),  # typischer Fit-Wert für Core III
    (5e7, 0.4, 0.6),   # testweise steiler im Zentrum
]

colors = ['tab:red', 'tab:green', 'tab:blue', 'tab:orange']
labels = [
    r"$\rho_2=1e7$, $r_2=0.5$, $\alpha=0.3$",
    r"$\rho_2=1e7$, $r_2=0.8$, $\alpha=0.5$",
    r"$\rho_2=1e7$, $r_2=0.7$, $\alpha=0.26$",
    r"$\rho_2=5e7$, $r_2=0.4$, $\alpha=0.6$"
]

# ======= Plot =======
plt.figure(figsize=(7, 5))

for (rho_2, r_2, alpha), color, label in zip(param_sets, colors, labels):
    rho_vals = einasto_density(r_vals, rho_2, r_2, alpha)
    plt.plot(r_vals, rho_vals, label=label, color=color)

plt.xscale("log")
plt.yscale("log")
plt.xlabel(r"$r$ [kpc]")
plt.ylabel(r"$\rho_{\mathrm{DM}}(r)$ [M$_\odot$/kpc$^3$]")
plt.title("Einfluss der Einasto-Parameter auf das Dichteprofil")
plt.legend()
plt.tight_layout()
plt.show()
