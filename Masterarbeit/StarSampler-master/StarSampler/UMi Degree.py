# -*- coding: utf-8 -*-
"""
Created on Sun Dec 21 18:11:59 2025

@author: micro
"""

import pandas as pd
import numpy as np

def calculate_umi_pa(filename="table_keck_v2.csv"):
    """
    Berechne UMi Position Angle aus Keck-Daten (angepasst an deine load_keck_data Logik)
    """
    # UMi Konfiguration (aus deinem Code übernommen)
    config = {
        'ra_center_deg': 227.27,   # UMi Zentrum RA
        'dec_center_deg': 67.23,   # UMi Zentrum DEC  
        'distance_kpc': 76.0       # UMi Distanz [kpc]
    }
    
    # Lade CSV (wie in deinem Code)
    df = pd.read_csv(filename)
    
    # Koordinaten extrahieren (EXAKT wie bei dir!)
    ra = df[' ra'].astype(float).to_numpy()
    dec = df[' dec'].astype(float).to_numpy()
    
    # Projizierte Koordinaten (tangentiale Ebene, wie bei dir)
    ra0 = config['ra_center_deg']
    dec0 = config['dec_center_deg']
    
    delta_ra = (ra - ra0) * np.cos(np.radians(dec0))
    delta_dec = dec - dec0
    
    # Kovarianzmatrix der **zentrierten** projizierten Koordinaten
    C = np.cov([delta_ra, delta_dec])
    
    # Eigenwerte/-vektoren
    evals, evecs = np.linalg.eigh(C)
    idx_max = np.argmax(evals)
    v_major = evecs[:, idx_max]
    
    # Position Angle (Major Axis relativ zur RA-Achse)
    pa_rad = np.arctan2(v_major[1], v_major[0])
    pa_deg = np.degrees(pa_rad) % 180
    
    print(f"📊 Alle Sterne: {len(ra)}")
    
    # Membership-Filter (EXAKT wie bei dir!)
    members = df[' mem_dsph'].astype(str).str.strip() == "1.00"
    n_members = np.sum(members)
    print(f"✅ UMi-Mitglieder: {n_members}")
    
    if n_members > 10:
        # Mit Mitgliedern wiederholen
        delta_ra_mem = delta_ra[members]
        delta_dec_mem = delta_dec[members]
        C_mem = np.cov([delta_ra_mem, delta_dec_mem])
        evals_mem, evecs_mem = np.linalg.eigh(C_mem)
        idx_max_mem = np.argmax(evals_mem)
        v_major_mem = evecs_mem[:, idx_max_mem]
        pa_rad_mem = np.arctan2(v_major_mem[1], v_major_mem[0])
        pa_deg_mem = np.degrees(pa_rad_mem) % 180
        
        print(f"\n🎯 UMi PA (Mitglieder): {pa_deg_mem:.1f}°")
        pa_final = pa_deg_mem
    else:
        print(f"\n🎯 UMi PA (alle Sterne): {pa_deg:.1f}°")
        pa_final = pa_deg
    
    print(f"  Major Axis: {v_major}")
    print(f"  Elliptizität: {1-np.sqrt(evals[1-idx_max]/evals[idx_max]):.3f}")
    
    # Speichern
    np.save("umi_pa.npy", pa_final)
    print(f"\n💾 PA gespeichert: umi_pa.npy = {pa_final:.1f}°")
    
    return pa_final

# AUSFÜHREN
pa = calculate_umi_pa("table_keck_v2.csv")