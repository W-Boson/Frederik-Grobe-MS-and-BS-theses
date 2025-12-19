# -*- coding: utf-8 -*-
"""
Created on Sun Aug 24 15:40:19 2025

@author: micro
dmmodel.py

Modeling script to sample a 3D Plummer stellar distribution
embedded in a generalized NFW dark–matter halo using StarSampler.
"""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.special import hyp2f1

class Model:
    def __init__(self,
                 rho0=1e7,     # DM density normalization [M⊙/kpc^3]
                 rs=1.0,       # DM scale radius [kpc]
                 gamma=1.0,    # gNFW inner slope
                 rstar=1.0,    # Plummer scale radius [kpc]
                 rlim=10.0,     # maximum radius to sample [kpc]
                 vlim=30.0,    # maximum speed to sample [km/s]
                 beta=0        # isotropic: β = 0 (Original), constant: β = konstant, radial: β(r) = β₀ × r/(r + rₐ) (radial anisotrop)
                               # tangential: β(r) = -β₀ × r/(r + rₐ), osipkov_merritt: β(r) = r²/(r² + rₐ²)
                 ):
        # store parameters
        self.rho0, self.rs, self.gamma = rho0, rs, gamma
        self.rstar = rstar
        # sampler_input: [nX, nV, Xlim, Vlim]
        #   we sample (r, v_r, v_t)
        self.nX, self.nV = 1, 2
        self.Xlim = [1e-3, rlim]
        self.Vlim = [0.0, vlim]
        self.sampler_input = [self.nX, self.nV, self.Xlim, self.Vlim]
        self.beta = beta
    
# Gitter für r
        self.r_grid = np.logspace(-3, np.log10(rlim), 600)
        self._precompute_sigmas(self.r_grid)

    def _precompute_sigmas(self, r_grid):
        # Vorab: σ_r² und σ_t² auf r_grid berechnen
        sr2 = np.empty_like(r_grid)
        for i, r in enumerate(r_grid):
            sr2[i] = self._sigma2_r_scalar(r)
        st2 = (1 - self.beta) * 2 * sr2

        # Interpolatoren
        self.sigma2_r_interp = interp1d(r_grid, sr2,
                                        kind='cubic',
                                        bounds_error=False,
                                        fill_value=(sr2[0], sr2[-1]))
        self.sigma2_t_interp = interp1d(r_grid, st2,
                                        kind='cubic',
                                        bounds_error=False,
                                        fill_value=(st2[0], st2[-1]))


    
    # Plummer-Sternendichte (bis auf Normierung) ν(r) ∝ [1 + (r/rstar)^2]^(-5/2)   
    def nu(self, r):
        return (1 + (r/self.rstar)**2)**(-2.5)

    # gNFW-Dichteprofil
    def rho_gNFW(self, r):
        x = np.where(r==0, 1e-9, r/self.rs)
        return self.rho0 * x**(-self.gamma) * (1 + x)**(self.gamma - 3)

    # Eingeschlossene Masse
    def M_enc(self, r):
        integrand = lambda rp: 4*np.pi * rp**2 * self.rho_gNFW(rp)
        return quad(integrand, 0, r, epsrel=1e-4)[0]


    # Eingeschlossene Masse
    def M_enc2(self, r):
        if r == 0:
            return 0
        x = r/self.rs
        G = 4.302e-6
        if np.isclose(self.gamma, 0):
            numerator = (2*x**2 + 4*x + 2) * np.log(x + 1) - 3*x**2 - 2*x
            denominator = 2 * x**3 * (x**2 + 2*x + 1)
            pre = 12 * np.pi * G * self.rho0 * self.rs**3 / (3 - self.gamma)
            return  pre * (x**(3 - self.gamma)) * numerator / denominator
        elif np.isclose(self.gamma, 1):
            return 4 * G * np.pi * self.rho0 * self.rs**3 * (np.log(1 + x) - r / (r + self.rs))
        else:
            prefactor = 4 * G * np.pi * self.rho0 * self.rs**3 / (3 - self.gamma)
            return prefactor * x**(3 - self.gamma) * hyp2f1(3 - self.gamma, 3 - self.gamma, 4 - self.gamma, -x)
        


    def _sigma2_r_scalar(self, r_i):
        # einmalige Integration für gegebenen r_i
        R_MAX = 25*self.rstar
        def g(r): return r**(2*self.beta) # g(r) für konstantes β
        epsilon = min(1e-3, 0.1*r_i)
        if r_i < self.rstar:
            r_arr = np.linspace(r_i + 1e-5, R_MAX, 516)
        elif r_i < 5 * self.rstar:
            r_arr = np.linspace(r_i + 1e-5, R_MAX, 256)
        else:
            r_arr = np.linspace(r_i + 1e-5, R_MAX, 64)
        #r_arr = np.logspace(np.log10(r_i + epsilon), np.log10(R_MAX), 128)
        integrand_vals = np.array([self.M_enc2(rp)/rp**2 * self.nu(rp) * g(rp) for rp in r_arr])
        num = np.trapezoid(integrand_vals, r_arr)
        
        return num / (self.nu(r_i) * g(r_i) + 1e-12)

    def Phi(self, r):
        """Gravitational potential for gNFW"""
        from scipy.special import hyp2f1
        
        G = 4.302e-6  # kpc (km/s)^2 / M_sun
        
        if r < 1e-6:
            r = 1e-6
        
        x = r / self.rs
        prefactor = -4*np.pi*G*self.rho0*self.rs**3 / r
        
        if np.isclose(self.gamma, 0.0):
            term = (np.log(1 + x) - x/(2*(1 + x)) - x**2/(2*(1 + x)**2))
        elif np.isclose(self.gamma, 1.0):
            term = np.log(1 + x)
        elif np.isclose(self.gamma, 2.0):
            term = (x - np.log(1 + x))
        else:
            a = 2 - self.gamma
            b = 2 - self.gamma
            c = 3 - self.gamma
            term = hyp2f1(a, b, c, -x)
        
        return prefactor * term

    def compute_vlim2(self, r):
        """Compute velocity limit for sampling at radius r"""
        v_esc = -2 * self.Phi(r)
        return v_esc
    
  
  
    def DF(self, X, V):
        """DF with radius-dependent velocity cutoff"""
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
        
            return norm * jac_velocity * gaussian * jac_spatial
    
        return np.vectorize(f_single)(r, vr, vt)