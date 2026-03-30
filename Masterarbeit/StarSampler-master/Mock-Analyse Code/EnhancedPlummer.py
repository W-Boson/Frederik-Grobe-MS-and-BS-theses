# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 13:31:45 2025

@author: micro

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