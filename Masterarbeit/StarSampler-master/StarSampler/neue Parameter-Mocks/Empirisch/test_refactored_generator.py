"""
TEST SUITE für refaktorierten EmpiricalDFMockGenerator

Testet:
1. r_pl Berechnung aus r_h
2. Elliptische CDF Konsistenz
3. Achsenverhältnis q wird korrekt angewendet
4. Sternenpositionen liegen auf Ellipsoid
5. Geschwindigkeitsdispersion
"""

import numpy as np
import pandas as pd
from empirical_df_mock_generator import (
    GalaxyProperties,
    EmpiricalDFMockGenerator
)


def test_r_pl_calculation():
    """Test: r_pl wird korrekt aus r_h berechnet"""
    print("\n" + "="*60)
    print("TEST 1: r_pl Berechnung")
    print("="*60)
    
    r_h = 0.365
    props = GalaxyProperties(r_h=r_h)
    
    # Manuelle Berechnung
    factor_expected = (0.5**(2/3) - 1)**(-0.5)
    r_pl_expected = factor_expected * r_h
    
    print(f"\nEingabe: r_h = {r_h} kpc")
    print(f"Faktor: (0.5^(2/3) - 1)^(-0.5) = {factor_expected:.6f}")
    print(f"Berechnet r_pl = {factor_expected:.6f} × {r_h} = {r_pl_expected:.6f} kpc")
    print(f"Gespeichert r_pl = {props.r_pl:.6f} kpc")
    
    assert np.isclose(props.r_pl, r_pl_expected), "r_pl Berechnung falsch!"
    print("✅ PASS: r_pl korrekt berechnet")


def test_elliptical_cdf():
    """Test: Elliptische CDF gibt Radien im erwarteten Bereich"""
    print("\n" + "="*60)
    print("TEST 2: Elliptische CDF Konsistenz")
    print("="*60)
    
    props = GalaxyProperties(r_h=0.365, q=0.55)
    gen = EmpiricalDFMockGenerator(props, random_seed=42)
    
    # Sample aus CDF
    u = np.array([0.1, 0.5, 0.9])
    m = gen.cdf_inv_elliptic(u)
    
    print(f"\nCDF Test:")
    print(f"  u = {u}")
    print(f"  m = {m}")
    print(f"  Range: [{m.min():.3f}, {m.max():.3f}] kpc")
    
    # Checks
    assert np.all(m >= gen.r_grid.min()), "m zu klein!"
    assert np.all(m <= gen.r_grid.max()), "m zu groß!"
    assert np.all(np.diff(m) > 0), "m sollte monoton wachsen!"
    
    print("✅ PASS: CDF monoton und im erwarteten Bereich")


def test_axis_ratio_application():
    """Test: Achsenverhältnis q wird korrekt angewendet"""
    print("\n" + "="*60)
    print("TEST 3: Achsenverhältnis q Anwendung")
    print("="*60)
    
    props = GalaxyProperties(r_h=0.365, q=0.55)
    gen = EmpiricalDFMockGenerator(props, random_seed=42)
    
    # Sample viele Sterne
    mock = gen.generate_mock_population(N_stars=5000, verbose=False)
    
    # Check: Standardabweichungen sollten sich wie q unterscheiden
    sigma_x = mock['x'].std()
    sigma_y = mock['y'].std()
    sigma_z = mock['z'].std()
    
    ratio_y_x = sigma_y / sigma_x
    ratio_z_x = sigma_z / sigma_x
    
    print(f"\nStandardabweichungen:")
    print(f"  σ_x = {sigma_x:.4f}")
    print(f"  σ_y = {sigma_y:.4f}")
    print(f"  σ_z = {sigma_z:.4f}")
    print(f"\nVerhältnisse:")
    print(f"  σ_y / σ_x = {ratio_y_x:.4f} (erwartet ≈ {props.q:.4f})")
    print(f"  σ_z / σ_x = {ratio_z_x:.4f} (erwartet ≈ 1.0)")
    
    # Tolerance: ±10% wegen finite sample
    assert np.isclose(ratio_y_x, props.q, atol=0.05), f"q nicht korrekt angewendet! {ratio_y_x} vs {props.q}"
    assert np.isclose(ratio_z_x, 1.0, atol=0.05), "z sollte nicht skaliert werden!"
    
    print("✅ PASS: q wird korrekt angewendet")


def test_ellipsoid_consistency():
    """Test: Sternenpositionen liegen auf dem Ellipsoid"""
    print("\n" + "="*60)
    print("TEST 4: Ellipsoid-Konsistenz")
    print("="*60)
    
    props = GalaxyProperties(r_h=0.365, q=0.55)
    gen = EmpiricalDFMockGenerator(props, random_seed=42)
    
    mock = gen.generate_mock_population(N_stars=1000, verbose=False)
    
    # Verify: m sollte sich aus x, y, z rekonstruieren lassen
    m_original = mock['m'].values
    m_reconstructed = np.sqrt(mock['x']**2 + (mock['y']/props.q)**2 + mock['z']**2)
    
    m_diff = np.abs(m_original - m_reconstructed)
    
    print(f"\nEllipsoid Konsistenz Check:")
    print(f"  m original:      mean={m_original.mean():.4f}, std={m_original.std():.4f}")
    print(f"  m rekonstruiert: mean={m_reconstructed.mean():.4f}, std={m_reconstructed.std():.4f}")
    print(f"  Differenz:       max={m_diff.max():.2e}, mean={m_diff.mean():.2e}")
    
    assert np.allclose(m_original, m_reconstructed, rtol=1e-10), "Ellipsoid Konsistenz verletzt!"
    
    print("✅ PASS: Punkte liegen exakt auf Ellipsoid")


def test_velocity_dispersion():
    """Test: Geschwindigkeitsdispersion im erwarteten Bereich"""
    print("\n" + "="*60)
    print("TEST 5: Geschwindigkeitsdispersion")
    print("="*60)
    
    sigma_v_theory = 9.8
    props = GalaxyProperties(r_h=0.365, sigma_v=sigma_v_theory, q=0.55)
    gen = EmpiricalDFMockGenerator(props, random_seed=42)
    
    mock = gen.generate_mock_population(N_stars=5000, verbose=False)
    
    sigma_v_measured = mock['v_los'].std()
    
    print(f"\nGeschwindigkeitsdispersion:")
    print(f"  Theorie: σ_v = {sigma_v_theory:.1f} km/s")
    print(f"  Gemessen: σ_los = {sigma_v_measured:.1f} km/s")
    print(f"  Differenz: {abs(sigma_v_measured - sigma_v_theory):.1f} km/s")
    
    # Tolerance: ±20% wegen statistischer Schwankung und Projektion
    assert np.isclose(sigma_v_measured, sigma_v_theory, rtol=0.2), \
        f"σ_v zu weit weg! {sigma_v_measured:.1f} vs {sigma_v_theory:.1f}"
    
    print("✅ PASS: Geschwindigkeitsdispersion im erwarteten Bereich")


def test_comparison_with_spherical_reference():
    """Test: Vergleich mit sphärischer Version (q=1.0)"""
    print("\n" + "="*60)
    print("TEST 6: Vergleich Elliptisch vs Sphärisch")
    print("="*60)
    
    # Elliptisch (q=0.55)
    props_elliptic = GalaxyProperties(r_h=0.365, q=0.55)
    gen_elliptic = EmpiricalDFMockGenerator(props_elliptic, random_seed=42)
    mock_elliptic = gen_elliptic.generate_mock_population(N_stars=1000, verbose=False)
    
    # Sphärisch (q=1.0)
    props_spherical = GalaxyProperties(r_h=0.365, q=1.0)
    gen_spherical = EmpiricalDFMockGenerator(props_spherical, random_seed=42)
    mock_spherical = gen_spherical.generate_mock_population(N_stars=1000, verbose=False)
    
    print(f"\nVergleich Elliptisch (q=0.55) vs Sphärisch (q=1.0):")
    print(f"\nAchsenverhältnis:")
    ratio_elliptic = mock_elliptic['y'].std() / mock_elliptic['x'].std()
    ratio_spherical = mock_spherical['y'].std() / mock_spherical['x'].std()
    print(f"  Elliptisch: σ_y/σ_x = {ratio_elliptic:.4f}")
    print(f"  Sphärisch: σ_y/σ_x = {ratio_spherical:.4f}")
    
    print(f"\nRadii:")
    print(f"  Elliptisch m:     mean={mock_elliptic['m'].mean():.3f}")
    print(f"  Sphärisch r_sph:  mean={mock_spherical['r_sph'].mean():.3f}")
    print(f"  Ratio: {mock_elliptic['m'].mean() / mock_spherical['r_sph'].mean():.3f}")
    
    print(f"\nGeschwindigkeiten (sollten ähnlich sein):")
    print(f"  Elliptisch: σ_los = {mock_elliptic['v_los'].std():.1f} km/s")
    print(f"  Sphärisch: σ_los = {mock_spherical['v_los'].std():.1f} km/s")
    
    # Checks
    assert ratio_elliptic < ratio_spherical, "Elliptisch sollte flacher sein!"
    assert np.isclose(mock_elliptic['v_los'].std(), mock_spherical['v_los'].std(), rtol=0.2), \
        "Geschwindigkeiten sollten ähnlich sein"
    
    print("✅ PASS: Elliptisch vs Sphärisch verhält sich konsistent")


def test_output_columns():
    """Test: Output DataFrame hat alle notwendigen Spalten"""
    print("\n" + "="*60)
    print("TEST 7: Output DataFrame Struktur")
    print("="*60)
    
    props = GalaxyProperties(r_h=0.365, q=0.55)
    gen = EmpiricalDFMockGenerator(props, random_seed=42)
    mock = gen.generate_mock_population(N_stars=100, verbose=False)
    
    required_columns = [
        'm', 'r_sph', 'x', 'y', 'z', 'R_proj',
        'v_los', 'v_los_error', 'vx', 'vy', 'vz',
        '[Fe/H]', '[Fe/H]_error'
    ]
    
    print(f"\nSpalten im DataFrame:")
    print(f"  Vorhanden: {list(mock.columns)}")
    print(f"  Erwartet: {required_columns}")
    
    for col in required_columns:
        assert col in mock.columns, f"Spalte '{col}' fehlt!"
    
    print(f"  Anzahl Spalten: {len(mock.columns)}")
    print(f"  Anzahl Reihen: {len(mock)}")
    
    print("✅ PASS: Alle Spalten vorhanden")


def run_all_tests():
    """Führe alle Tests aus"""
    print("\n" + "="*70)
    print(" "*15 + "REFACTORED MOCK GENERATOR TEST SUITE")
    print("="*70)
    
    tests = [
        test_r_pl_calculation,
        test_elliptical_cdf,
        test_axis_ratio_application,
        test_ellipsoid_consistency,
        test_velocity_dispersion,
        test_comparison_with_spherical_reference,
        test_output_columns,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"\n❌ FAIL: {test.__name__}")
            print(f"   Error: {e}")
            failed += 1
        except Exception as e:
            print(f"\n❌ ERROR: {test.__name__}")
            print(f"   Error: {e}")
            failed += 1
    
    print("\n" + "="*70)
    print(f"RESULTS: {passed} PASSED, {failed} FAILED")
    print("="*70 + "\n")
    
    return passed, failed


if __name__ == "__main__":
    passed, failed = run_all_tests()
    
    if failed == 0:
        print("✅ ALLE TESTS ERFOLGREICH! 🎉\n")
    else:
        print(f"⚠️  {failed} Test(s) fehlgeschlagen!\n")
