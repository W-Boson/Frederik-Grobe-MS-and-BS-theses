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
                 rlim=4.0,     # maximum radius to sample [kpc]
                 vlim=35.0,    # maximum speed to sample [km/s]
                 beta=0        # isotropic: β = 0 (Original), constant: β = konstant, radial: β(r) = β₀ × r/(r + rₐ) (radial anisotrop)
                               # tangential: β(r) = -β₀ × r/(r + rₐ) (tangential anisotrop), osipkov_merritt: β(r) = r²/(r² + rₐ²) (klassisches Modell)
                 ):
        # store parameters
        self.rho0, self.rs, self.gamma = rho0, rs, gamma
        self.rstar = rstar
        # sampler_input: [nX, nV, Xlim, Vlim]
        #   we sample (r, v_r, v_t)
        self.nX, self.nV = 1, 2
        self.Xlim = [0.0, rlim]
        self.Vlim = [0.0, vlim]
        self.sampler_input = [self.nX, self.nV, self.Xlim, self.Vlim]
        self.beta = beta
    
# Gitter für r
        self.r_grid = np.linspace(0, rlim, 100)
        self._precompute_sigmas(self.r_grid)

    def _precompute_sigmas(self, r_grid):
        # Vorab: σ_r² und σ_t² auf r_grid berechnen
        sr2 = np.empty_like(r_grid)
        for i, r in enumerate(r_grid):
            sr2[i] = self._sigma2_r_scalar(r)
        st2 = (1 - self.beta) * sr2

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
            return 4 * G * np.pi * self.rho0 * self.rs**3 * (np.log(1 + x) - r * (3 * r + self.rs) / (2 * (r + self.rs)**2))
        elif np.isclose(self.gamma, 1):
            return 4 * G * np.pi * self.rho0 * self.rs**3 * (np.log(1 + x) - r / (r + self.rs))
        else:
            prefactor = 4 * G * np.pi * self.rho0 * self.rs**3 / (3 - self.gamma)
            return prefactor * x**(3 - self.gamma) * hyp2f1(3 - self.gamma, 3 - self.gamma, 4 - self.gamma, -x)
        


    def _sigma2_r_scalar(self, r_i):
        # einmalige Integration für gegebenen r_i
        R_MAX = 2*self.Xlim[1]
        def g(r): return r**(2*self.beta) # g(r) für konstantes β
            
        r_arr = np.linspace(r_i + 1e-3, R_MAX, 150) 
        integrand_vals = np.array([self.M_enc2(rp)/rp**2 * self.nu(rp) * g(rp) for rp in r_arr])
        num = np.trapz(integrand_vals, r_arr)
            
        return num / (self.nu(r_i) * g(r_i) + 1e-12)




    def DF(self, X, V):
        """
        Unbinned phase-space probability density f(r, v_r, v_t)
        """
        r = np.atleast_1d(X[0])      # 3D-Radien als Vektor
        vr = np.atleast_1d(V[0])     # radiale Geschwindigkeiten
        vt = np.atleast_1d(V[1])     # tangentiale Geschwindigkeiten

        def f_r_vrt(r_i, vr_i, vt_i):
            sr2 = self.sigma2_r_interp(r_i)
            st2 = self.sigma2_t_interp(r_i)
            norm = self.nu(r_i) / ((2*np.pi)**1.5 * np.sqrt(sr2) * st2)
            return norm * np.exp(-vr_i**2/(2*sr2) - vt_i**2/(2*st2))

        return np.vectorize(f_r_vrt)(r, vr, vt)
    
    
    
    
    
    
    
    
    
    
#    def sigma_los_from_precomputed(self, R_proj):
#        """Berechnet σ_los aus bestehenden sigma2_r_interp"""
#        R_proj = np.atleast_1d(R_proj)
#        sigmas = np.empty_like(R_proj)
#        
#        for i, R in enumerate(R_proj):
#            if R <= 0:
#                sigmas[i] = 0
#                continue
#                
#            r_max = min(self.Xlim[1], 8.0)
#            if R >= r_max:
#                sigmas[i] = 0
#                continue
#                
#            epsilon = max(1e-4, 0.01 * R)
#            r_grid = np.linspace(R + epsilon, r_max, 80)
#            
#            # Nutze bestehende Interpolatoren!
#            sr2_vals = self.sigma2_r_interp(r_grid)
#            nu_vals = self.nu(r_grid)
#            
#            delta = r_grid**2 - R**2
#            valid_mask = delta > 0
#            
#            if not np.any(valid_mask):
#                sigmas[i] = 0
#                continue
#                
#            r_valid = r_grid[valid_mask]
#            sr2_valid = sr2_vals[valid_mask]
#            nu_valid = nu_vals[valid_mask]
#            weight = r_valid / np.sqrt(delta[valid_mask])
#            
#            numerator = np.trapz(nu_valid * sr2_valid * weight, r_valid)
#            denominator = np.trapz(nu_valid * weight, r_valid)
#            
#            sigmas[i] = np.sqrt(numerator / denominator) if denominator > 0 else 0
#        
#        return sigmas


#    def create_sigma_los_cache(self, n_points=150):
#        """Erstellt ultra-schnellen σ_los Cache"""
#        R_min = max(1e-3, 0.01 * self.rstar)
#        R_max = min(self.Xlim[1], 6.0)
#        
#        r_cache = np.logspace(np.log10(R_min), np.log10(R_max), n_points)
#        sigma_cache = self.sigma_los_from_precomputed(r_cache)
#        
#        self.sigma_los_interp = interp1d(
#            r_cache, sigma_cache, kind='cubic',
#            bounds_error=False, fill_value=(sigma_cache[0], sigma_cache[-1])
#        )

#    def sigma_los_cached(self, R_proj):
#        """Ultra-schnelle σ_los via Interpolation"""
#        if not hasattr(self, 'sigma_los_interp'):
#            self.create_sigma_los_cache()
#        return self.sigma_los_interp(R_proj)  