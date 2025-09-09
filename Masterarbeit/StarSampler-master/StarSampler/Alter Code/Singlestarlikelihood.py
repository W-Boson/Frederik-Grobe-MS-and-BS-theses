# -*- coding: utf-8 -*-
"""
Created on Mon May 26 13:47:07 2025

@author: micro
"""


import numpy as np
from scipy.stats import norm
from JeansPy.models import AnisotropyModel, MassModel, TracerModel
from JeansPy.spherical_jeans import SphericalJeansModel

# --------------------------------------------------------
# StarSampler-Daten laden 
# --------------------------------------------------------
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
samples = star_sampler.rejection_sample(model, samplesize=1000, r_vr_vt=True)
# --------------------------------------------------------
# Funktion: σ_los-Modell mit JeansPy
# --------------------------------------------------------
def sigma_los_model(r, dm_params, tracer_params, anisotropy_params):
    rho_2, r_2, alpha = dm_params
    r_plummer = tracer_params["r_plummer"]
    beta = anisotropy_params["beta"]

    # DM-Profil: Einasto
    dm_model = MassModel(profile="Einasto")
    dm_model.potential_args = {
        "rhos": rho_2,
        "rs": r_2,
        "n": 1.0 / alpha
    }

    # Tracerprofil: Plummer
    tracer_model = TracerModel(profile="Plummer")
    tracer_model.density_args = {"rhalf": r_plummer}

    # Anisotropiemodell: konstant
    anisotropy_model = AnisotropyModel(model="constant")
    anisotropy_model.anisotropy_args = {"beta": beta}

    # Setze Jeans-Modell zusammen
    model = SphericalJeansModel(
        mass_model=dm_model,
        tracer_model=tracer_model,
        anisotropy_model=anisotropy_model
    )

    return model.line_of_sight_velocity_dispersion(r)

# --------------------------------------------------------
# Einzelstern-Likelihood (wie in Lesestoff2)
# --------------------------------------------------------
def log_likelihood(dm_params, r, v_los, dv, tracer_params, anisotropy_params):
    sigma_model = sigma_los_model(r, dm_params, tracer_params, anisotropy_params)
    var_tot = sigma_model**2 + dv**2
    return np.sum(norm.logpdf(v_los, loc=0.0, scale=np.sqrt(var_tot)))

# --------------------------------------------------------
# Parameter setzen und Likelihood berechnen
# --------------------------------------------------------
# Beispielparameter
dm_params = [1e7, 0.5, 0.3]                     # rho_2 [M☉/kpc³], r_2 [kpc], alpha
tracer_params = {"r_plummer": 0.5}              # Plummer-Halblichtradius
anisotropy_params = {"beta": 0.0}               # Isotropie

logL = log_likelihood(dm_params, r_samples, v_los_samples, dv_samples,
                      tracer_params, anisotropy_params)

print(f"Log-Likelihood: {logL:.2f}")
