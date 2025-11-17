# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 15:56:05 2025

@author: micro
"""
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.special import hyp2f1

class ModelEddington:
    """Stellar system model using Eddington inversion."""
    
    def __init__(self, rho0=6.4e7, rs=1.0, gamma=1.0, rstar=1.0,
                 rlim=10.0, vlim=30.0, n_integration_points=500):
        self.rho0, self.rs, self.gamma = rho0, rs, gamma
        self.rstar = rstar
        
        # Sampling ranges
        self.nX, self.nV = 1, 2
        self.Xlim = [0.0, rlim]
        self.Vlim = [0.0, vlim]
        self.sampler_input = [self.nX, self.nV, self.Xlim, self.Vlim]
        self.n_int = n_integration_points
        
        # Precompute Eddington DF
        self._setup_eddington()
    
    def nu(self, r):
        """Plummer stellar density (unnormalized)"""
        return (1 + (r/self.rstar)**2)**(-2.5)
    
    def rho_stellar(self, r):
        """Stellar density (normalized to total_stellar_mass)"""
        M_star = 1e6  # M_sun
        norm = M_star / (np.pi * self.rstar**3)
        return norm * self.nu(r)
    
    def total_stellar_mass(self):
        """Total stellar mass"""
        return 1e6  # M_sun
    
    def Menc_DM(self, r):
        """Enclosed dark matter mass"""
        if r == 0:
            return 0
        
        x = r/self.rs
        
        if np.isclose(self.gamma, 0):
            return 4 * np.pi * self.rho0 * self.rs**3 * (
                np.log(1 + x) - x/(2*(1+x)) - x**2/(2*(1+x)**2)
            )
        elif np.isclose(self.gamma, 1):
            return 4 * np.pi * self.rho0 * self.rs**3 * (
                np.log(1 + x) - x/(1 + x)
            )
        else:
            a, b = 3 - self.gamma, 4 - self.gamma
            return 4 * np.pi * self.rho0 * self.rs**3 * (
                x**(3-self.gamma) / (3-self.gamma) * hyp2f1(a, a, b, -x)
            )
    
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
    
    def _setup_eddington(self):
        """Setup Eddington inversion"""
        # Radial grid
        r_grid = np.logspace(-3, np.log10(self.Xlim[1]), 200)
        
        # Compute potential on grid
        Phi_grid = np.array([self.Phi(r) for r in r_grid])
        
        # Compute stellar density on grid
        rho_grid = np.array([self.rho_stellar(r) for r in r_grid])
        
        # Create interpolators with SAFETY
        # Avoid exact zeros by adding small epsilon
        rho_grid_safe = np.maximum(rho_grid, 1e-20)
        log_rho_grid = np.log(rho_grid_safe)
        
        # ρ(Φ) interpolator
        # Flip arrays for monotonic Phi (negative, increasing)
        self.rho_of_Phi_interp = interp1d(
            Phi_grid[::-1], rho_grid_safe[::-1],
            kind='cubic', bounds_error=False, fill_value=0.0
        )
        
        self.log_rho_of_Phi_interp = interp1d(
            Phi_grid[::-1], log_rho_grid[::-1],
            kind='cubic', bounds_error=False, fill_value=-50
        )
        
        # Energy grid
        Phi_center = self.Phi(0.001)
        Phi_edge = self.Phi(self.Xlim[1])
        
        # Ensure proper ordering (both negative, center < edge)
        E_min = min(Phi_center, Phi_edge)
        E_max = max(Phi_center, Phi_edge)
        
        self.E_grid = np.linspace(E_min, E_max, 150)
        
        # Compute f(E) with SAFETY
        self.f_grid = np.zeros_like(self.E_grid)
        
        print(f"Computing f(E) grid...")
        print(f"  E range: [{E_min:.1f}, {E_max:.1f}] km²/s²")
        
        for i, E in enumerate(self.E_grid):
            try:
                self.f_grid[i] = self._compute_f_E_safe(E)
            except:
                self.f_grid[i] = 0.0
        
        print(f"  f(E) range: [{self.f_grid.min():.3e}, {self.f_grid.max():.3e}]")
        print(f"  Non-zero values: {np.sum(self.f_grid > 0)} / {len(self.f_grid)}")
        
        # Interpolator
        self.f_E_interp = interp1d(
            self.E_grid, self.f_grid,
            kind='linear', bounds_error=False, fill_value=0.0
        )
    
    def rho_of_Phi(self, Phi):
        """Stellar density as function of potential"""
        """Smoothed ρ(Φ) using log-interpolation"""
    # Use log(ρ) statt ρ → weniger sensitiv!
        log_rho = self.log_rho_of_Phi_interp(Phi)
        return np.exp(log_rho)
    
    def drho_dPhi(self, Phi):
        """First derivative of ρ with respect to Φ (NUMERICAL)"""
        h = abs(Phi) * 1e-5 + 1e-6  # Adaptive step size
        
        try:
            rho_plus = self.rho_of_Phi(Phi + h)
            rho_minus = self.rho_of_Phi(Phi - h)
            return (rho_plus - rho_minus) / (2*h)
        except:
            return 0.0
    
    def d2rho_dPhi2(self, Phi):
        """Second derivative of ρ with respect to Φ (NUMERICAL)"""
        h = abs(Phi) * 1e-4 + 1e-5  # Larger step for 2nd derivative
        
        try:
            rho_center = self.rho_of_Phi(Phi)
            rho_plus = self.rho_of_Phi(Phi + h)
            rho_minus = self.rho_of_Phi(Phi - h)
            
            d2rho = (rho_plus - 2*rho_center + rho_minus) / h**2
            
            return d2rho
        except:
            return 0.0
    
    def _compute_f_E_safe(self, E):
        """Compute Eddington f(E) with MAXIMUM SAFETY"""
        # Unbound particles
        if E >= -1e-10:
            return 0.0
        
        # Potential at center
        Phi_0 = self.Phi(0.001)
        
        # Safety: E must be > Phi_0 (less negative)
        if E <= Phi_0 * 1.001:  # Small margin
            return 0.0
        
        # Use trapezoid integration instead of quad
        # This is MORE STABLE!
        N_points = 100
        Phi_arr = np.linspace(Phi_0, E * 0.99, N_points)  # Stop before E
        
        # Compute integrand at all points
        integrand_vals = np.zeros(N_points)
        
        for i, Phi in enumerate(Phi_arr):
            diff = E - Phi
            if diff < 1e-12:
                integrand_vals[i] = 0.0
                continue
            
            d2rho = self.d2rho_dPhi2(Phi)
            integrand_vals[i] = d2rho / np.sqrt(diff)
        
        # Trapezoid integration
        integral = np.trapz(integrand_vals, Phi_arr)
        
        # Boundary term
        diff = E - Phi_0
        if diff > 1e-10:
            drho = self.drho_dPhi(Phi_0)
            boundary_term = drho / np.sqrt(diff)
        else:
            boundary_term = 0.0
        
        # Eddington formula
        f_E = (1.0 / (np.sqrt(8) * np.pi**2)) * (integral + boundary_term)
        
        return max(f_E, 0.0)
    
    def DF(self, X, V):
        """Distribution function"""
        r = X[0]
        vr, vt = V[0][0], V[1][0]
        
        v_squared = vr**2 + vt**2
        E = 0.5 * v_squared + self.Phi(r)
        
        return self.f_E_interp(E)