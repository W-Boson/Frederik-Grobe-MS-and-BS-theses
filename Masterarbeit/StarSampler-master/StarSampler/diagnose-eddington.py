# Diagnose-Script für Eddington Rejection Sampling Problem

import numpy as np
import matplotlib.pyplot as plt
from Eddington import ModelEddington

print("=" * 70)
print("DIAGNOSE: Warum findet Rejection Sampling keine Punkte?")
print("=" * 70)
print()

# Erstelle Model
print("1. Erstelle Eddington Model...")
model = ModelEddington(
    rho0=6.4e7,
    rs=1.0,
    gamma=1.0,
    rstar=1.0,
    rlim=10.0,
    vlim=200.0
)

print()
print("=" * 70)
print("2. PRÜFE f(E) Grid")
print("=" * 70)
print()

print(f"E_grid range: [{model.E_grid.min():.3e}, {model.E_grid.max():.3e}]")
print(f"f_grid range: [{model.f_grid.min():.3e}, {model.f_grid.max():.3e}]")
print(f"f_grid max:   {model.f_grid.max():.3e}")
print()

# Sind alle f-Werte null?
n_nonzero = np.sum(model.f_grid > 0)
print(f"Anzahl nicht-null f-Werte: {n_nonzero} / {len(model.f_grid)}")
print()

if n_nonzero == 0:
    print("❌ PROBLEM: Alle f(E) = 0!")
    print("   → Eddington-Integration gibt nur Nullen zurück!")
    print()

# Zeige einige Werte
print("Sample f(E) Werte:")
print(f"{'E':<15} {'f(E)':<15}")
print("-" * 30)
for i in [0, len(model.E_grid)//4, len(model.E_grid)//2, -1]:
    print(f"{model.E_grid[i]:<15.3e} {model.f_grid[i]:<15.3e}")
print()

print("=" * 70)
print("3. PRÜFE DF bei typischen (r, vr, vt) Werten")
print("=" * 70)
print()

# Test verschiedene (r, vr, vt) Kombinationen
test_cases = [
    (1.0, 0.0, 0.1),    # Sehr langsam
    (1.0, 10.0, 10.0),  # Moderat
    (1.0, 50.0, 50.0),  # Schnell
    (0.5, 10.0, 10.0),  # Kleiner Radius
    (5.0, 10.0, 10.0),  # Großer Radius
]

print(f"{'r [kpc]':<10} {'vr [km/s]':<12} {'vt [km/s]':<12} {'E [km²/s²]':<15} {'f(E)':<15} {'DF':<15}")
print("-" * 95)

for r, vr, vt in test_cases:
    E = 0.5 * (vr**2 + vt**2) + model.Phi(r)
    f_E = model.f_E_interp(E)
    DF_val = model.DF([r], [[vr], [vt]])
    
    print(f"{r:<10.1f} {vr:<12.1f} {vt:<12.1f} {E:<15.3e} {f_E:<15.3e} {DF_val:<15.3e}")

print()

print("=" * 70)
print("4. PRÜFE Potential und Energie-Bereiche")
print("=" * 70)
print()

# Potential-Werte
r_vals = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
print(f"{'r [kpc]':<10} {'Φ(r) [km²/s²]':<20} {'v_esc [km/s]':<15}")
print("-" * 45)

for r in r_vals:
    Phi = model.Phi(r)
    v_esc = np.sqrt(-2 * Phi) if Phi < 0 else 0
    print(f"{r:<10.1f} {Phi:<20.3e} {v_esc:<15.1f}")

print()

# Typische Energien beim Sampling
print("Typische Energien beim Sampling:")
v_typical = 50.0  # km/s (typisch)
r_typical = 1.0   # kpc
E_typical = 0.5 * v_typical**2 + model.Phi(r_typical)
print(f"  r = {r_typical} kpc, v = {v_typical} km/s")
print(f"  → E = {E_typical:.3e} km²/s²")
print()

# Ist diese Energie im E_grid?
if E_typical < model.E_grid.min():
    print(f"  ❌ E < E_grid.min() = {model.E_grid.min():.3e}")
    print(f"     → Energie zu negativ! Sterne sind zu gebunden!")
elif E_typical > model.E_grid.max():
    print(f"  ❌ E > E_grid.max() = {model.E_grid.max():.3e}")
    print(f"     → Energie zu positiv! Sterne sind ungebunden!")
else:
    print(f"  ✓ E ist im E_grid Bereich")

print()

print("=" * 70)
print("5. PLOT f(E)")
print("=" * 70)
print()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: f(E)
ax = axes[0, 0]
ax.plot(model.E_grid, model.f_grid, 'b-', linewidth=2)
ax.set_xlabel('E [km²/s²]')
ax.set_ylabel('f(E)')
ax.set_title('Eddington Distribution Function')
ax.grid(True, alpha=0.3)
if model.f_grid.max() > 0:
    ax.set_yscale('log')

# Plot 2: f(E) linear scale
ax = axes[0, 1]
ax.plot(model.E_grid, model.f_grid, 'b-', linewidth=2)
ax.set_xlabel('E [km²/s²]')
ax.set_ylabel('f(E)')
ax.set_title('f(E) - Linear Scale')
ax.grid(True, alpha=0.3)

# Plot 3: Potential
ax = axes[1, 0]
r_plot = np.logspace(-2, np.log10(10), 100)
Phi_plot = [model.Phi(r) for r in r_plot]
ax.plot(r_plot, Phi_plot, 'r-', linewidth=2)
ax.set_xlabel('r [kpc]')
ax.set_ylabel('Φ(r) [km²/s²]')
ax.set_title('Gravitational Potential')
ax.set_xscale('log')
ax.grid(True, alpha=0.3)

# Plot 4: Density
ax = axes[1, 1]
rho_plot = [model.rho_stellar(r) for r in r_plot]
ax.plot(r_plot, rho_plot, 'g-', linewidth=2)
ax.set_xlabel('r [kpc]')
ax.set_ylabel('ρ(r) [M☉/kpc³]')
ax.set_title('Stellar Density')
ax.set_xscale('log')
ax.set_yscale('log')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eddington_diagnosis.png', dpi=150)
print("Saved: eddington_diagnosis.png")
print()

print("=" * 70)
print("6. MÖGLICHE PROBLEME & LÖSUNGEN")
print("=" * 70)
print()

if model.f_grid.max() == 0:
    print("❌ HAUPTPROBLEM: f(E) ist überall null!")
    print()
    print("Mögliche Ursachen:")
    print("1. d²ρ/dΦ² ist null oder falsch")
    print("   → Prüfen Sie rho_of_Phi()")
    print()
    print("2. Boundary term dominiert und ist negativ")
    print("   → Setzen Sie E_max auf -0.1 statt 0.0")
    print()
    print("3. Numerical integration failing")
    print("   → Erhöhen Sie epsabs in quad()")
    print()
    print("LÖSUNG:")
    print("  Ändern Sie in _setup_eddington():")
    print("    E_max = -0.1  # Statt 0.0")
    print()
    
elif model.f_grid.max() < 1e-20:
    print("⚠️  PROBLEM: f(E) ist sehr klein!")
    print()
    print("   f_max = {:.3e}".format(model.f_grid.max()))
    print()
    print("LÖSUNG:")
    print("  1. Erhöhen Sie stellar mass:")
    print("     total_stellar_mass() = 1e7 oder 1e8")
    print()
    print("  2. Oder: Skalieren Sie f(E) mit Faktor:")
    print("     f_grid *= 1e10")
    print()
    
else:
    print("✓ f(E) scheint OK zu sein!")
    print()
    print("Falls Rejection Sampling trotzdem fehlschlägt:")
    print("1. Prüfen Sie rlim und vlim - sind sie zu klein?")
    print("2. Erhöhen Sie resamplefactor in star_sampler")
    print("3. Prüfen Sie ob DF() richtig normiert ist")

print()
print("=" * 70)
print("DIAGNOSE ABGESCHLOSSEN")
print("=" * 70)
