# -*- coding: utf-8 -*-
"""
Created on Tue Dec  2 11:50:18 2025

@author: micro
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import hyp2f1

# Parameter
rho0 = 6.4e7  # M_sun/kpc^3
rs = 1.0     # kpc
G = 4.30091e-6  # kpc M_sun^-1 (km/s)^2
gamma = 1.0

# Funktion: analytische Masse mit hypergeometrischer Funktion
def mass_hypergeo(r):
    x = r / rs
    pref = 4 * np.pi * G * rho0 * rs**3 / (3 - gamma)
    return pref * (x**(3 - gamma)) * hyp2f1(3 - gamma, 3 - gamma, 4 - gamma, -x)

def mass_analytic_0(r):
    x = r / rs
    numerator = (2*x**2 + 4*x + 2) * np.log(x + 1) - 3*x**2 - 2*x
    denominator = 2 * x**3 * (x**2 + 2*x + 1)
    return 12 * np.pi * G * rho0 * rs**3 / (3 - gamma) * (x**(3 - gamma)) * numerator / denominator

def mass_analytic(r):
    x = r / rs
    return 4 * np.pi * G * rho0 * rs**3 * (np.log(1 + x) - r / (r + rs))


# Funktion: numerische Integration der Dichte
def density(r):
    return 4 * np.pi * G * r**2 * rho0 * (r / rs)**(-gamma) * (1 + r / rs)**(gamma - 3)

def mass_numerical(r):
    result = quad(density, 0, r)
    return result

# Beispiel-Radien
radii = [0.1, 0.5, 1, 5, 10, 25, 50, 100]

# Ergebnisse als Liste: [(r, hypergeo, numerisch)]
results = []
for r in radii:
    M_hyp = mass_hypergeo(r)
    M_num, _ = mass_numerical(r)
    M_an = mass_analytic(r)
    results.append((r, M_hyp, M_num, M_an))

# Ausgabe
for r, hyp, num, an in results:
    print(f"r={r} kpc: Hypergeometrisch={hyp:.2e}, Numerisch={num:.2e}, Analytisch={an:.2e}")