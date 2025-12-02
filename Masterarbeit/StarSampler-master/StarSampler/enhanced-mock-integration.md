# Enhanced Plummer Model - Integration aller Tier-Parameter

Dieses Dokument beschreibt, wie du **alle Tier-1, Tier-2 und Tier-3 Parameter** in dein bestehendes Rejection Sampling System integrierst.

## 🎯 Strategie-Übersicht

**Dein aktuelles System:**
```
Plummer.py → DF(r, vr, vt) → StarSampler (rejection_sample) → (x, y, z, vx, vy, vz)
```

**Erweitertes System:**
```
EnhancedPlummer.py → DF(r, vr, vt) → StarSampler → (x, y, z, vx, vy, vz) 
                                                  ↓
                                        POST-PROCESSING
                                                  ↓
                    + Elliptizität + PA + Multipop + [Fe/H] + Binaries + Kontaminanten
                                                  ↓
                                    Kompletter Mock-Katalog
```

---

## 📋 TEIL 1: Erweiterte Model-Klasse

### EnhancedPlummer.py

```python
# -*- coding: utf-8 -*-
"""
EnhancedPlummer.py

Erweitert Plummer + gNFW Model mit:
- Tier 1: Elliptizität, Distance, Kinematik
- Tier 2: Multipopulationen, Metallizitäts-Gradienten
- Tier 3: Binaries, Kontaminanten
"""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.special import hyp2f1

class EnhancedModel:
    """
    Enhanced Plummer + gNFW mit realistischen Galaxie-Parametern
    
    Compatible mit StarSampler rejection_sample()
    """
    
    def __init__(self,
                 # ===== Basis DM + Stellar =====
                 rho0=1e7, rs=1.0, gamma=1.0,
                 rstar=1.0, beta=0.0,
                 
                 # ===== Tier 1: Elliptizität =====
                 ellipticity=0.0,      # ε = 1 - b/a
                 PA=0.0,               # Position Angle [deg]
                 inclination=90.0,     # Inklination [deg]
                 
                 # ===== Tier 1: Distance & Kinematik =====
                 distance_kpc=80.0,
                 v_sys=0.0,            # Systemic velocity [km/s]
                 
                 # ===== Tier 2: Multipopulationen =====
                 has_multipop=False,
                 frac_metal_rich=0.4,  # 40% metal-rich
                 feh_mean_rich=-1.5,
                 feh_mean_poor=-2.3,
                 feh_sigma=0.3,
                 scale_rich=0.5,       # r_pl ratio for rich
                 
                 # ===== Tier 2: Metallizitäts-Gradient =====
                 feh_gradient=0.0,     # d[Fe/H]/dr [dex/kpc]
                 
                 # ===== Tier 3: Binaries =====
                 f_binary=0.0,
                 v_binary_rms=3.0,     # [km/s]
                 
                 # ===== Tier 3: Kontamination =====
                 f_contaminant=0.0,
                 
                 # ===== Sampling limits =====
                 rlim=10.0, vlim=30.0):
        
        # Store parameters
        self.rho0, self.rs, self.gamma = rho0, rs, gamma
        self.rstar = rstar
        self.beta = beta
        
        # Tier 1
        self.ellipticity = ellipticity
        self.q = 1 - ellipticity
        self.PA = np.radians(PA)
        self.inclination = np.radians(inclination)
        self.distance_kpc = distance_kpc
        self.v_sys = v_sys
        
        # Tier 2
        self.has_multipop = has_multipop
        self.frac_metal_rich = frac_metal_rich
        self.feh_mean_rich = feh_mean_rich
        self.feh_mean_poor = feh_mean_poor
        self.feh_sigma = feh_sigma
        self.scale_rich = scale_rich
        self.feh_gradient = feh_gradient
        
        # Tier 3
        self.f_binary = f_binary
        self.v_binary_rms = v_binary_rms
        self.f_contaminant = f_contaminant
        
        # StarSampler interface (MUSS vorhanden sein!)
        self.nX, self.nV = 1, 2
        self.Xlim = [0.0, rlim]
        self.Vlim = [0.0, vlim]
        self.sampler_input = [self.nX, self.nV, self.Xlim, self.Vlim]
        
        # Precompute σ_r² and σ_t²
        self.r_grid = np.linspace(0, rlim, 1000)
        self._precompute_sigmas(self.r_grid)
    
    def _precompute_sigmas(self, r_grid):
        """Precompute velocity dispersions"""
        sr2 = np.empty_like(r_grid)
        for i, r in enumerate(r_grid):
            sr2[i] = self._sigma2_r_scalar(r)
        st2 = (1 - self.beta) * 2 * sr2
        
        self.sigma2_r_interp = interp1d(r_grid, sr2, kind='cubic',
                                       bounds_error=False,
                                       fill_value=(sr2[0], sr2[-1]))
        self.sigma2_t_interp = interp1d(r_grid, st2, kind='cubic',
                                       bounds_error=False,
                                       fill_value=(st2[0], st2[-1]))
    
    def nu(self, r):
        """
        Stellar density mit Multipopulationen
        """
        if not self.has_multipop:
            return (1 + (r/self.rstar)**2)**(-2.5)
        else:
            # Zwei Komponenten
            r_rich = self.rstar * self.scale_rich
            r_poor = self.rstar
            
            nu_rich = (1 + (r/r_rich)**2)**(-2.5)
            nu_poor = (1 + (r/r_poor)**2)**(-2.5)
            
            return (self.frac_metal_rich * nu_rich + 
                   (1 - self.frac_metal_rich) * nu_poor)
    
    def rho_gNFW(self, r):
        """gNFW DM density"""
        x = np.where(r==0, 1e-9, r/self.rs)
        return self.rho0 * x**(-self.gamma) * (1 + x)**(self.gamma - 3)
    
    def M_enc2(self, r):
        """Enclosed mass (analytical)"""
        if r == 0:
            return 0
        x = r/self.rs
        G = 4.302e-6
        
        if np.isclose(self.gamma, 1):
            return 4 * G * np.pi * self.rho0 * self.rs**3 * (
                np.log(1 + x) - r / (r + self.rs))
        else:
            prefactor = 4 * G * np.pi * self.rho0 * self.rs**3 / (3 - self.gamma)
            return prefactor * x**(3 - self.gamma) * hyp2f1(
                3 - self.gamma, 3 - self.gamma, 4 - self.gamma, -x)
    
    def _sigma2_r_scalar(self, r_i):
        """Radial velocity dispersion"""
        R_MAX = 16*self.rstar
        def g(r): return r**(2*self.beta)
        
        r_arr = np.linspace(r_i + 1e-3, R_MAX, 128)
        integrand_vals = np.array([
            self.M_enc2(rp)/rp**2 * self.nu(rp) * g(rp) for rp in r_arr])
        num = np.trapezoid(integrand_vals, r_arr)
        
        return num / (self.nu(r_i) * g(r_i) + 1e-12)
    
    def Phi(self, r):
        """Gravitational potential"""
        G = 4.302e-6
        if r < 1e-6:
            r = 1e-6
        x = r / self.rs
        prefactor = -4*np.pi*G*self.rho0*self.rs**3 / r
        
        if np.isclose(self.gamma, 1.0):
            term = np.log(1 + x)
        else:
            a = 2 - self.gamma
            b = 2 - self.gamma
            c = 3 - self.gamma
            term = hyp2f1(a, b, c, -x)
        
        return prefactor * term
    
    def compute_vlim2(self, r):
        """Escape velocity squared"""
        v_esc = -2 * self.Phi(r)
        return v_esc
    
    def DF(self, X, V):
        """
        Distribution Function - COMPATIBLE mit StarSampler
        
        Returns: f(r, vr, vt)
        """
        r = np.atleast_1d(X[0])
        vr = np.atleast_1d(V[0])
        vt = np.atleast_1d(V[1])
        
        def f_single(r_i, vr_i, vt_i):
            vlim2 = self.compute_vlim2(r_i)
            if vr_i**2 + vt_i**2 > vlim2:
                return 0.0
            
            sr2 = self.sigma2_r_interp(r_i)
            st2 = self.sigma2_t_interp(r_i)
            
            if sr2 <= 0 or st2 <= 0:
                return 0.0
            
            norm = self.nu(r_i) / (np.sqrt(2*np.pi) * np.sqrt(sr2) * st2)
            jac_spatial = 4 * np.pi * r_i**2
            jac_velocity = vt_i
            gaussian = np.exp(-vr_i**2/(2*sr2) - vt_i**2/(2*st2))
            
            return norm * jac_spatial * jac_velocity * gaussian
        
        return np.vectorize(f_single)(r, vr, vt)
```

---

## 📋 TEIL 2: Post-Processing Funktionen

### mock_data_postprocessing.py

```python
"""
Post-Processing für StarSampler Output

Fügt hinzu:
- Elliptizität & Positionswinkel
- Metallizitäten (mit Multipop + Gradient)
- Binary Effekte
- Kontaminanten
- Beobachtungsfehler
"""

import numpy as np
import pandas as pd

def apply_ellipticity(x, y, z, ellipticity, PA_deg, inclination_deg):
    """
    Wende Elliptizität und Orientierung an
    
    Parameters:
    -----------
    x, y, z : arrays [kpc]
        Kartesische Koordinaten
    ellipticity : float
        ε = 1 - b/a
    PA_deg : float
        Position Angle [deg]
    inclination_deg : float
        Inklination [deg] (90 = edge-on)
    
    Returns:
    --------
    x_proj, y_proj, z_proj : arrays [kpc]
        Transformierte Koordinaten
    """
    PA = np.radians(PA_deg)
    inc = np.radians(inclination_deg)
    q = 1 - ellipticity
    
    # Rotation um z-Achse (Position Angle)
    x_rot = x * np.cos(PA) - y * np.sin(PA)
    y_rot = x * np.sin(PA) + y * np.cos(PA)
    
    # Elliptizität (Stauchung entlang y)
    y_ellip = y_rot * q
    
    # Inklination (Rotation um x)
    y_proj = y_ellip * np.cos(inc) - z * np.sin(inc)
    z_proj = y_ellip * np.sin(inc) + z * np.cos(inc)
    
    return x_rot, y_proj, z_proj

def assign_metallicities(r_3d, has_multipop, 
                        frac_metal_rich, 
                        feh_mean_rich, feh_mean_poor, 
                        feh_sigma, feh_gradient):
    """
    Weise [Fe/H] Werte zu
    
    Parameters:
    -----------
    r_3d : array [kpc]
        3D Radien
    has_multipop : bool
        Multiple Populationen?
    frac_metal_rich : float
        Fraction metal-rich
    feh_mean_rich, feh_mean_poor : float
        Mean [Fe/H] für rich/poor
    feh_sigma : float
        Dispersion [dex]
    feh_gradient : float
        d[Fe/H]/dr [dex/kpc]
    
    Returns:
    --------
    feh : array [dex]
        Metallizitäten
    population : array
        Population ID (0=poor, 1=rich)
    """
    N_stars = len(r_3d)
    feh = np.zeros(N_stars)
    population = np.zeros(N_stars, dtype=int)
    
    if has_multipop:
        # Sortiere nach Radius
        N_rich = int(frac_metal_rich * N_stars)
        indices_sorted = np.argsort(r_3d)
        
        # Metal-rich: kleinere Radien
        rich_indices = indices_sorted[:N_rich]
        poor_indices = indices_sorted[N_rich:]
        
        feh[rich_indices] = np.random.normal(feh_mean_rich, feh_sigma, N_rich)
        feh[poor_indices] = np.random.normal(feh_mean_poor, feh_sigma, N_stars - N_rich)
        
        population[rich_indices] = 1
        population[poor_indices] = 0
    else:
        # Einfach mit Gradient
        feh = (feh_mean_poor + feh_gradient * r_3d + 
              np.random.normal(0, feh_sigma, N_stars))
    
    return feh, population

def add_binary_motion(vx, vy, vz, f_binary, v_binary_rms):
    """
    Addiere Binary-Geschwindigkeiten
    
    Parameters:
    -----------
    vx, vy, vz : arrays [km/s]
        Geschwindigkeiten
    f_binary : float
        Binary fraction
    v_binary_rms : float
        RMS binary velocity [km/s]
    
    Returns:
    --------
    vx_new, vy_new, vz_new : arrays [km/s]
    is_binary : array (bool)
    """
    N_stars = len(vx)
    N_binary = int(f_binary * N_stars)
    is_binary = np.zeros(N_stars, dtype=bool)
    
    if N_binary == 0:
        return vx, vy, vz, is_binary
    
    # Wähle Binary-Sterne
    binary_indices = np.random.choice(N_stars, N_binary, replace=False)
    is_binary[binary_indices] = True
    
    # Addiere Binary-Geschwindigkeit
    v_binary = np.random.normal(0, v_binary_rms, (N_binary, 3))
    
    vx_new = vx.copy()
    vy_new = vy.copy()
    vz_new = vz.copy()
    
    vx_new[binary_indices] += v_binary[:, 0]
    vy_new[binary_indices] += v_binary[:, 1]
    vz_new[binary_indices] += v_binary[:, 2]
    
    return vx_new, vy_new, vz_new, is_binary

def add_contaminants(x, y, z, vx, vy, vz, feh, 
                    f_contaminant, rlim, vlim):
    """
    Füge Kontaminanten hinzu (MW Hintergrund)
    
    Parameters:
    -----------
    x, y, z : arrays [kpc]
    vx, vy, vz : arrays [km/s]
    feh : array [dex]
    f_contaminant : float
        Contaminant fraction
    rlim, vlim : float
        Sampling limits
    
    Returns:
    --------
    x_all, y_all, z_all, vx_all, vy_all, vz_all, feh_all
    is_member : array (bool)
    """
    N_stars = len(x)
    N_cont = int(f_contaminant * N_stars)
    is_member = np.ones(N_stars + N_cont, dtype=bool)
    
    if N_cont == 0:
        return x, y, z, vx, vy, vz, feh, is_member
    
    # Generiere Kontaminanten
    r_cont = np.random.uniform(0, rlim, N_cont)
    theta_cont = np.arccos(np.random.uniform(-1, 1, N_cont))
    phi_cont = np.random.uniform(0, 2*np.pi, N_cont)
    
    x_cont = r_cont * np.sin(theta_cont) * np.cos(phi_cont)
    y_cont = r_cont * np.sin(theta_cont) * np.sin(phi_cont)
    z_cont = r_cont * np.cos(theta_cont)
    
    # Geschwindigkeit: Höhere Dispersion
    sigma_cont = vlim * 0.5
    vx_cont = np.random.normal(0, sigma_cont, N_cont)
    vy_cont = np.random.normal(0, sigma_cont, N_cont)
    vz_cont = np.random.normal(0, sigma_cont, N_cont)
    
    # Metallizität: MW-ähnlich
    feh_cont = np.random.normal(-0.8, 0.3, N_cont)
    
    # Kombiniere
    x_all = np.concatenate([x, x_cont])
    y_all = np.concatenate([y, y_cont])
    z_all = np.concatenate([z, z_cont])
    vx_all = np.concatenate([vx, vx_cont])
    vy_all = np.concatenate([vy, vy_cont])
    vz_all = np.concatenate([vz, vz_cont])
    feh_all = np.concatenate([feh, feh_cont])
    
    is_member[:N_stars] = True
    is_member[N_stars:] = False
    
    return x_all, y_all, z_all, vx_all, vy_all, vz_all, feh_all, is_member

def add_observational_errors(vz, feh, 
                             v_los_err_mean=2.5, 
                             feh_err_mean=0.15):
    """
    Addiere realistische Beobachtungsfehler
    
    Parameters:
    -----------
    vz : array [km/s]
        Line-of-sight Geschwindigkeiten
    feh : array [dex]
        Metallizitäten
    v_los_err_mean, feh_err_mean : float
        Typische Messfehler
    
    Returns:
    --------
    v_los_obs, feh_obs, dv_los, dfeh
    """
    N_stars = len(vz)
    
    # Fehler (Gauss-verteilt)
    dv_los = np.random.normal(0, v_los_err_mean, N_stars)
    dfeh = np.random.normal(0, feh_err_mean, N_stars)
    
    v_los_obs = vz + dv_los
    feh_obs = feh + dfeh
    
    return v_los_obs, feh_obs, dv_los, dfeh
```

---

## 📋 TEIL 3: Kompletter Workflow

### create_complete_mock_catalog.py

```python
"""
Kompletter Workflow: Rejection Sampling + Post-Processing
"""

import numpy as np
import pandas as pd
from EnhancedPlummer import EnhancedModel
import star_sampler
from mock_data_postprocessing import *

def create_complete_mock_catalog(galaxy_params, dm_params, 
                                 N_stars_target=500,
                                 seed=42):
    """
    Erstellt kompletten Mock-Katalog mit ALLEN Tier-Parametern
    
    Parameters:
    -----------
    galaxy_params : dict
        Alle Galaxie-Parameter (Tier 1-3)
    dm_params : dict
        DM-Parameter (rho_0, r_s, gamma, beta)
    N_stars_target : int
        Anzahl Sterne
    seed : int
        Random seed
    
    Returns:
    --------
    mock_catalog : pd.DataFrame
        Kompletter Mock-Katalog
    """
    np.random.seed(seed)
    
    # ===== SCHRITT 1: Erstelle Model =====
    model = EnhancedModel(
        # DM + Stellar
        rho0=dm_params['rho_0'],
        rs=dm_params['r_s'],
        gamma=dm_params['gamma'],
        rstar=galaxy_params['R_h_kpc'],
        beta=dm_params.get('beta', 0.0),
        
        # Tier 1
        ellipticity=galaxy_params.get('ellipticity_e', 0.0),
        PA=galaxy_params.get('PA_deg', 0.0),
        inclination=galaxy_params.get('inclination_deg', 90.0),
        distance_kpc=galaxy_params['d_kpc'],
        v_sys=galaxy_params['v_sys_kms'],
        
        # Tier 2
        has_multipop=galaxy_params.get('has_multipop', False),
        frac_metal_rich=galaxy_params.get('frac_metal_rich', 0.4),
        feh_mean_rich=galaxy_params.get('feh_mean_rich', -1.5),
        feh_mean_poor=galaxy_params.get('feh_mean', -2.3),
        feh_sigma=galaxy_params.get('feh_sigma', 0.3),
        scale_rich=galaxy_params.get('scale_rich', 0.5),
        feh_gradient=galaxy_params.get('feh_gradient', 0.0),
        
        # Tier 3
        f_binary=galaxy_params.get('f_binary', 0.0),
        v_binary_rms=galaxy_params.get('v_binary_rms', 3.0),
        f_contaminant=galaxy_params.get('f_contaminant', 0.0),
        
        # Limits
        rlim=galaxy_params.get('rlim', 10.0),
        vlim=galaxy_params.get('vlim', 30.0)
    )
    
    # ===== SCHRITT 2: Rejection Sampling =====
    print(f"Generating {N_stars_target} mock stars...")
    x, y, z, vx, vy, vz = star_sampler.rejection_sample(
        model, 
        samplesize=N_stars_target,
        r_vr_vt=True
    )
    
    # 3D Radius
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    
    # ===== SCHRITT 3: Post-Processing =====
    
    # 3a) Elliptizität
    if model.ellipticity > 0:
        x, y, z = apply_ellipticity(
            x, y, z, 
            model.ellipticity, 
            galaxy_params.get('PA_deg', 0.0),
            galaxy_params.get('inclination_deg', 90.0)
        )
    
    # 3b) Metallizitäten
    feh, population = assign_metallicities(
        r_3d, 
        model.has_multipop,
        model.frac_metal_rich,
        model.feh_mean_rich,
        model.feh_mean_poor,
        model.feh_sigma,
        model.feh_gradient
    )
    
    # 3c) Binaries
    vx, vy, vz, is_binary = add_binary_motion(
        vx, vy, vz, 
        model.f_binary, 
        model.v_binary_rms
    )
    
    # 3d) Kontaminanten
    x, y, z, vx, vy, vz, feh, is_member = add_contaminants(
        x, y, z, vx, vy, vz, feh,
        model.f_contaminant,
        model.Xlim[1],
        model.Vlim[1]
    )
    
    # Update r_3d, r_proj nach Kontaminanten
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    r_proj = np.sqrt(x**2 + y**2)
    
    # 3e) Systemic velocity
    vz += model.v_sys
    
    # 3f) Beobachtungsfehler
    v_los_obs, feh_obs, dv_los, dfeh = add_observational_errors(
        vz, feh,
        v_los_err_mean=2.5,
        feh_err_mean=0.15
    )
    
    # ===== SCHRITT 4: Erstelle DataFrame =====
    N_total = len(x)
    
    mock_catalog = pd.DataFrame({
        # IDs
        'ID': np.arange(N_total),
        
        # Positionen [kpc]
        'x_kpc': x,
        'y_kpc': y,
        'z_kpc': z,
        'r_3d_kpc': r_3d,
        'r_proj_kpc': r_proj,
        
        # Geschwindigkeiten [km/s] (WAHR)
        'vx_true_kms': vx,
        'vy_true_kms': vy,
        'vz_true_kms': vz,
        'v_los_true_kms': vz,
        
        # Geschwindigkeiten [km/s] (BEOBACHTET)
        'v_los_obs_kms': v_los_obs,
        'dv_los_kms': dv_los,
        
        # Metallizität [dex]
        'feh_true': feh,
        'feh_obs': feh_obs,
        'dfeh': dfeh,
        
        # Flags
        'is_member': is_member,
        'is_binary': np.concatenate([is_binary, np.zeros(N_total - len(is_binary), dtype=bool)]),
        'population': np.concatenate([population, np.full(N_total - len(population), -1)])
    })
    
    print(f"✓ Created {N_total} stars ({np.sum(is_member)} members, {N_total - np.sum(is_member)} contaminants)")
    
    return mock_catalog
```

---

## 📋 TEIL 4: Beispiel-Verwendung

### example_usage.py

```python
"""
Beispiel: Mock-Daten für Ursa Minor mit ALLEN Parametern
"""

import numpy as np
from create_complete_mock_catalog import create_complete_mock_catalog

# ===== GALAXIE-PARAMETER (aus Beobachtungen) =====
umi_params = {
    # Tier 1: Strukturell
    'd_kpc': 76,
    'R_h_kpc': 0.32,
    'ellipticity_e': 0.34,
    'PA_deg': 45.0,           # Position Angle
    'inclination_deg': 75.0,  # Leicht gekippt
    
    # Tier 1: Kinematisch
    'v_sys_kms': -223.5,
    'sigma_los_kms': 9.5,
    
    # Tier 2: Chemie
    'has_multipop': True,
    'frac_metal_rich': 0.4,
    'feh_mean': -2.09,
    'feh_mean_rich': -1.5,
    'feh_mean_poor': -2.3,
    'feh_sigma': 0.35,
    'scale_rich': 0.5,
    'feh_gradient': -0.05,  # Leichter Gradient
    
    # Tier 3: Binaries & Kontaminanten
    'f_binary': 0.05,        # 5% Binaries
    'v_binary_rms': 3.0,
    'f_contaminant': 0.1,    # 10% Kontaminanten
    
    # Sampling
    'rlim': 10.0,
    'vlim': 30.0
}

# ===== DM-PARAMETER (aus Jeans-Fit oder Literatur) =====
dm_params_umi = {
    'rho_0': 6.4e7,  # M_sun/kpc^3
    'r_s': 0.7,      # kpc
    'gamma': 1.0,    # NFW
    'beta': 0.0      # Isotrop
}

# ===== ERSTELLE MOCK-KATALOG =====
mock_umi = create_complete_mock_catalog(
    umi_params,
    dm_params_umi,
    N_stars_target=892,  # Gleiche Anzahl wie echte Daten
    seed=42
)

# ===== SPEICHERE =====
mock_umi.to_csv('mock_ursa_minor_complete.csv', index=False)

# ===== STATISTIKEN =====
print("\n" + "="*60)
print("MOCK-KATALOG STATISTIKEN")
print("="*60)

members = mock_umi[mock_umi['is_member']]
print(f"\nMitglieder: {len(members)} / {len(mock_umi)} total")
print(f"Binaries: {np.sum(members['is_binary'])} ({np.sum(members['is_binary'])/len(members)*100:.1f}%)")
print(f"Kontaminanten: {np.sum(~mock_umi['is_member'])} ({np.sum(~mock_umi['is_member'])/len(mock_umi)*100:.1f}%)")

print(f"\nKinematik (Members):")
print(f"  <v_los> = {members['v_los_obs_kms'].mean():.2f} km/s")
print(f"  σ_los = {members['v_los_obs_kms'].std():.2f} km/s")

print(f"\nMetallizität (Members):")
print(f"  <[Fe/H]> = {members['feh_obs'].mean():.2f} dex")
print(f"  σ[Fe/H] = {members['feh_obs'].std():.2f} dex")

metal_rich = members[members['population'] == 1]
metal_poor = members[members['population'] == 0]
print(f"\nPopulationen:")
print(f"  Metal-rich: {len(metal_rich)} (<[Fe/H]> = {metal_rich['feh_obs'].mean():.2f})")
print(f"  Metal-poor: {len(metal_poor)} (<[Fe/H]> = {metal_poor['feh_obs'].mean():.2f})")

print("="*60)
```

---

## 🎯 VORTEILE DIESER METHODE

### ✅ Integration mit deinem bestehenden Code
- Kompatibel mit `star_sampler.py` und `rejection_sample()`
- Nutzt gleiche `DF(X, V)` Interface
- Keine Änderungen an StarSampler nötig!

### ✅ Modular & Erweiterbar
- Jeder Tier-Parameter kann ein-/ausgeschaltet werden
- Leicht neue Features hinzuzufügen
- Post-Processing separat von Sampling

### ✅ Realistisch
- Nutzt echte Galaxie-Parameter aus Papers
- Multipopulationen wie in echten dSph
- Binaries + Kontaminanten wie in echten Surveys
- Beobachtungsfehler realistisch

---

## 📊 OUTPUT FORMAT

Der finale Mock-Katalog enthält:

| Spalte | Einheit | Beschreibung |
|--------|---------|--------------|
| `x_kpc`, `y_kpc`, `z_kpc` | kpc | 3D Positionen (mit Elliptizität) |
| `r_3d_kpc`, `r_proj_kpc` | kpc | 3D und proj. Radien |
| `vx_true_kms`, `vy_true_kms`, `vz_true_kms` | km/s | Wahre 3D Geschwindigkeiten |
| `v_los_obs_kms` | km/s | Beobachtete v_los (mit Fehler) |
| `dv_los_kms` | km/s | Messfehler |
| `feh_true`, `feh_obs` | dex | Wahre und beobachtete [Fe/H] |
| `dfeh` | dex | [Fe/H] Fehler |
| `is_member` | bool | Mitglied oder Kontaminant? |
| `is_binary` | bool | Binary? |
| `population` | int | 0=metal-poor, 1=metal-rich, -1=contaminant |

---

## ✅ NÄCHSTE SCHRITTE

1. **Speichere diese 4 Files:**
   - `EnhancedPlummer.py`
   - `mock_data_postprocessing.py`
   - `create_complete_mock_catalog.py`
   - `example_usage.py`

2. **Teste mit Ursa Minor:**
   ```bash
   python example_usage.py
   ```

3. **Fitte Mock-Daten mit deinem Jeans-Code:**
   - Vergleiche Input vs. Output DM-Parameter
   - Quantifiziere Bias + Precision

4. **Erweitere für alle Galaxien:**
   - Draco, Carina, Fornax, Sculptor, Sextans
   - Nutze echte Parameter aus Papers

Brauchst du Hilfe beim Implementieren?
