# -*- coding: utf--*-
"""
Created on Wed Jul 16 14:41:16 2025

@author: micro
"""
import csv
import logging
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from scipy.stats import binned_statistic
import Plummer
import Eddington
from simple_stellar_plot import plot_stellar_positions_2d
from star_sampler import rejection_sample
from scipy.special import hyp2f1
import time
import pandas as pd
from Jeans_Analyse_final import fit_dark_matter, gnfw_density, to_physical_space, sigma_los_vectorized, logL_single_star_numba, compute_j_factor_angular




# Logger Konfiguration
logger = logging.getLogger()
if not logger.hasHandlers():  # Verhindert doppelte Handler
    logger.setLevel(logging.DEBUG)
    
    # Konsole (für normale Ausgaben)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    
    # Datei (für vollständige Logs mit Timestamps)
    fh = logging.FileHandler('analysis_log.txt', mode='w')
    fh.setLevel(logging.DEBUG) 
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    logger.addHandler(ch)
    logger.addHandler(fh)

CSV_FILE = 'diagnostic_statistics.csv'
CSV_FIELDS = [
'sample_size', 'realization',
'mean_factor', 'std_factor', 'min_factor', 'max_factor',
'mean_diff', 'std_diff',
'll_true', 'll_fit', 'rho0_fit', 'rs_fit', 'gamma_fit','log10_J_point'
]
# Falls Datei noch nicht existiert, erstelle sie mit Header
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()


r_fine = np.logspace(-4, 0, 2048)    
r_coarse = np.logspace(0, 2, 2048)   
R_GRID = np.concatenate([r_fine, r_coarse[1:]])   
GAMMA_GRID = np.linspace(-1, 3, 2000)
HYP = np.zeros((len(R_GRID), len(GAMMA_GRID)))

for i, r_norm in enumerate(R_GRID):
    for j, gamma_val in enumerate(GAMMA_GRID):
        HYP[i, j] = hyp2f1(3 - gamma_val, 3 - gamma_val, 4 - gamma_val, -r_norm)
logger.info("✅ Hypergeometrie-Lookup-Tabelle fertig gebaut!")



##################################
# Beispiel-Daten
##################################

# Datei einlesen
df = pd.read_csv("table_keck_v2.csv")

# Koordinaten des Zentrums von Ursa Minor in Grad
ra0_deg = (15 + 9/60 + 7.7/3600) * 15          # 15h09m07.7s → Grad
dec0_deg = 67 + 13/60 + 4/3600                 # 67°13′04″

# RA/Dec-Spalten extrahieren und bereinigen
ra = df[' ra'].astype(float).to_numpy()
dec = df[' dec'].astype(float).to_numpy()

# Kleine-Winkel-Approximation zur Winkelabstandsberechnung
delta_ra = (ra - ra0_deg) * np.cos(np.radians(dec0_deg))  # in Grad
delta_dec = dec - dec0_deg
delta_deg = np.sqrt(delta_ra**2 + delta_dec**2)           # Abstand in Grad
delta_arcmin = delta_deg * 60                             # in Bogenminuten

# Umrechnung in projizierte kpc
r_proj = delta_arcmin * (76 * np.tan(np.radians(1/60)))  # [kpc]

# Mitgliedschaftsmaske
members = df[' mem_dsph'].astype(str).str.strip() == "1.00"

# Relevante Arrays extrahieren
r_proj = r_proj[members]
v_los = df.loc[members, ' vlos'].astype(float).to_numpy()
dv_los = df.loc[members, ' vlos_error'].astype(float).to_numpy()

# Ergebnis prüfen (Beispielausgabe)
print("Anzahl Mitglieder:", len(r_proj))
print("Beispielwerte r_proj:", r_proj[:5])
print("Beispielwerte v_los:", v_los[:5])
print("Beispielwerte dv_los:", dv_los[:5])


# Nur Mitglieder
members = df[' mem_dsph'].astype(str).str.strip() == "1.00"

# RA/Dec der Mitglieder (um den Plot zu zentrieren)
ra_members = df.loc[members, ' ra'].astype(float)
dec_members = df.loc[members, ' dec'].astype(float)

# Mittelpunkt (Zentrum)
ra0 = ra0_deg
dec0 = dec0_deg

# Plot in relativen Koordinaten (zentrisch auf Ursa Minor)
delta_ra_plot = (ra_members - ra0) * np.cos(np.radians(dec0)) * 60  * (76 * np.tan(np.radians(1/60)))  # [kpc]
delta_dec_plot = (dec_members - dec0) * 60 * (76 * np.tan(np.radians(1/60)))  # [kpc]

# Plot erstellen
plt.figure(figsize=(6, 6))
plt.scatter(delta_ra_plot, delta_dec_plot, s=5, alpha=0.5, color='purple')
plt.axhline(0, color='gray', lw=0.5, ls='--')
plt.axvline(0, color='gray', lw=0.5, ls='--')
plt.gca().invert_xaxis()  # RA-Achse invertieren wie üblich in Astronomie

plt.xlabel("ΔRA [kpc]")
plt.ylabel("ΔDec [kpc]")
plt.title("Ursa Minor: Sternpositionen relativ zum Zentrum")
plt.axis("equal")
plt.tight_layout()
plt.show()


# ---------------------------
# Fit durchführen
# ---------------------------
bounds = [(1e5, 1e10), (0.5, 1.0), (-1, 2.9)]
r_pl= np.median(r_proj)
print(f"Plummer-Radius {r_pl}")
print("🔬 Verwende beschleunigten Single-Star-Fit")
start = time.perf_counter()
res = fit_dark_matter(r_proj, v_los, r_pl, bounds, r_proj.min(), r_proj.max(), max_runtime=300, maxiter=30, popsize=5, seed=42)
end = time.perf_counter()
print(f"Optimierung dauerte {end - start:.4f} Sekunden")



# ---------------------------
# Plotten
# ---------------------------

# ---------------------------
# Figure 1: Dichteprofil aus Fit
# ---------------------------
r_vals = np.logspace(-2, 1, 100)
rho_vals = gnfw_density(r_vals, *res.x)

plt.figure(figsize=(6, 5))
plt.plot(r_vals, rho_vals, label="rekonstruiert")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("r [kpc]")
plt.ylabel(r"$\rho_{\mathrm{DM}}(r)$ [M$_\odot$/kpc$^3$]")
plt.title("Figure 1: DM-Dichteprofil aus Binned-Likelihood")
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------
# Figure 2: sigma_los(r) Profil
# ---------------------------

rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)

r_smooth = np.logspace(np.log10(0.01), np.log10(2.0), 100)  # 0.01 bis 2 kpc

sigma_fit_smooth = sigma_los_vectorized(r_smooth, rho0_fit, rs_fit, gamma_fit, r_pl)
sigma_fit_data = sigma_los_vectorized(r_proj, rho0_fit, rs_fit, gamma_fit, r_pl)

# Plot erstellen
plt.figure(figsize=(8, 6))
plt.plot(r_smooth, sigma_fit_smooth, 'r-', linewidth=2.5, 
         label=f'Fit: ρ₀={rho0_fit:.1e} M☉/kpc³, rs={rs_fit:.2f} kpc, γ={gamma_fit:.2f}')
plt.plot(r_proj, sigma_fit_data, 'go', markersize=5, alpha=0.8,
         label='Model at data points')
# Formatierung
plt.xlabel('Projected Radius r [kpc]', fontsize=12)
plt.ylabel('σ_los [km/s]', fontsize=12)
plt.xscale('log')
plt.yscale('log')
plt.grid(True, alpha=0.3, which='both')
plt.legend(fontsize=10)
plt.title(f'Figure 3: σ_los Profile - Ursa Minor\n'
          f'r_pl = {r_pl} kpc, Fit Success: {res.success}', fontsize=11)
plt.tight_layout()
plt.show()

# ---------------------------
# J-Factor Berechnung
# ---------------------------
print("\n🌟 Berechne J-Factor...")

# Parameter aus Fit extrahieren
rho0_fit, rs_fit, gamma_fit = to_physical_space(res.x)

# Ursa Minor spezifische Parameter
distance_kpc = 76.0  # Distanz zur Ursa Minor in kpc
alpha_max = 0.5      # Integrationswinkel in Grad (typisch 0.1-0.5°)
R_max = 10.0          # Maximaler Radius in kpc

# J-Factor berechnen (empfohlen: 'fixed' statt 'adaptive')
j_result = compute_j_factor_angular(
    R_max, rho0_fit, rs_fit, gamma_fit, 
    alpha_max, distance_kpc,
    N_R=500,      # Anzahl Radialpunkte
    N_s=500,      # Anzahl line-of-sight Punkte
    integration_method='fixed'  # Effizienter als 'adaptive'
)

# Ergebnisse ausgeben
print("\n📊 J-FACTOR ERGEBNIS:")
print(f"   log₁₀(J) = {j_result['log10_J']:.2f}")
print(f"   J = {j_result['J_factor']:.2e} GeV²/cm⁵")
print(f"   R_max verwendet = {j_result['R_max_used']:.3f} kpc")
print(f"   Integrationswinkel α = {j_result['alpha_max']:.2f}°")
print(f"   Distanz = {j_result['distance_kpc']:.1f} kpc")




# Zusätzlich: Fit-Statistiken ausgeben
ll_fit = logL_single_star_numba(r_proj, v_los, sigma_fit_data)
print(" \n📊 Fit-Statistiken:")
print(f"   Log-Likelihood: {ll_fit:.2f}")
print(f"   ρ₀ = {rho0_fit:.2e} M☉/kpc³")  
print(f"   rs = {rs_fit:.3f} kpc")
print(f"   γ  = {gamma_fit:.3f}")
print(f"   r_pl = {r_pl} kpc")

# Residuen-Analyse (optional)
residuals = np.abs(v_los) - sigma_fit_data
mean_residual = np.mean(residuals)
std_residual = np.std(residuals)
print(f"   Residuen: μ = {mean_residual:.2f} ± {std_residual:.2f} km/s")