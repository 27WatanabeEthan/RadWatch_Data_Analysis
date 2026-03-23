#!/usr/bin/env python3
"""
Quick verification of naa_efficiency against the legacy Efficiency class.
"""

import sys, os
import numpy as np
import json

# Add modules to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))

from naa_efficiency import (
    PolynomialEfficiency,
    PowerLawEfficiency,
    LogLogPolynomialEfficiency,
    select_polynomial_degree,
    from_fish2019_json,
    from_lab7_coefficients,
    from_lab11_power_law,
    save_efficiency,
    load_efficiency,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FISH_JSON = os.path.join(DATA_DIR, "2019_NAA_eff_calibration_parameters.json")

TEST_ENERGIES = [100, 200, 500, 1000, 1461]


def _legacy_get_eff(z, energy, e_norm=1461.0):
    """Replicate the old Efficiency.get_eff (polyval in log-log space)."""
    x = np.log(energy / e_norm)
    ln_eff = np.polyval(z, x)
    return np.exp(ln_eff)


def test_fish2019():
    print("=" * 60)
    print("TEST 1: Fish 2019 JSON — new vs legacy")
    print("=" * 60)

    # Load via new module
    model = from_fish2019_json(FISH_JSON)

    # Load legacy params directly
    with open(FISH_JSON) as f:
        d = json.load(f)
    z_legacy = np.array(d["parameters"])

    print(f"{'Energy':>10s}  {'New eff':>12s}  {'Legacy eff':>12s}  {'New err':>12s}  {'Match':>6s}")
    all_ok = True
    for E in TEST_ENERGIES:
        new_eff = model.get_eff(E)
        new_err = model.get_eff_error(E)
        leg_eff = _legacy_get_eff(z_legacy, E)
        ok = np.isclose(new_eff, leg_eff, rtol=1e-10)
        all_ok &= ok
        print(f"{E:>10.1f}  {new_eff:>12.8f}  {leg_eff:>12.8f}  {new_err:>12.8f}  {'OK' if ok else 'FAIL':>6s}")

    print(f"\nAll match: {'PASS' if all_ok else 'FAIL'}")
    print()
    return all_ok


def test_lab7():
    print("=" * 60)
    print("TEST 2: Lab 7 log-log polynomial")
    print("=" * 60)

    # Example coefficients (synthetic)
    model = from_lab7_coefficients(
        C0=-4.0, C1=0.8, C2=-0.15, C3=0.02, C4=-0.001, C5=0.0001, S=962,
    )

    print(f"{'Energy':>10s}  {'eff':>12s}  {'err':>12s}  {'extrap':>8s}")
    for E in TEST_ENERGIES:
        eff, err = model(E)
        print(f"{E:>10.1f}  {eff:>12.8f}  {err:>12.8f}  {'---':>8s}")

    print()
    model.print_report()
    print()
    return True


def test_lab11():
    print("=" * 60)
    print("TEST 3: Lab 11 power-law")
    print("=" * 60)

    model = from_lab11_power_law()

    print(f"{'Energy':>10s}  {'eff':>12s}  {'err':>12s}")
    for E in TEST_ENERGIES:
        eff = model.get_eff(E)
        err = model.get_eff_error(E)
        print(f"{E:>10.1f}  {eff:>12.8f}  {err:>12.8f}")

    # Verify against direct computation
    all_ok = True
    for E in TEST_ENERGIES:
        expected = np.clip(4.8964 * E ** (-0.931), 1e-12, 1.0)
        got = model.get_eff(E)
        ok = np.isclose(got, expected, rtol=1e-10)
        all_ok &= ok

    print(f"\nDirect calc match: {'PASS' if all_ok else 'FAIL'}")
    print()
    model.print_report()
    print()
    return all_ok


def test_bic_degree():
    print("=" * 60)
    print("TEST 4: BIC degree selection with fish 2019 anchors")
    print("=" * 60)

    with open(FISH_JSON) as f:
        d = json.load(f)

    deg = select_polynomial_degree(
        d["energies"], d["efficiencies"], d["uncertainties"],
        min_degree=2, max_degree=6,
    )
    print(f"Selected degree: {deg}")
    print(f"(Original was: 4, n_anchors = {len(d['energies'])})")

    # Also test PolynomialEfficiency.fit with auto degree
    model = PolynomialEfficiency.fit(
        d["energies"], d["efficiencies"], d["uncertainties"],
    )
    print(f"Fit degree: {model.degree}")
    print(f"Fit coefficients: {model.z}")
    print()
    model.print_report()
    print()
    return True


def test_serialization():
    print("=" * 60)
    print("TEST 5: Save / load round-trip")
    print("=" * 60)

    model = from_fish2019_json(FISH_JSON)
    tmp_path = "/tmp/test_eff_roundtrip.json"
    save_efficiency(model, tmp_path)
    model2 = load_efficiency(tmp_path)

    all_ok = True
    for E in TEST_ENERGIES:
        ok = np.isclose(model.get_eff(E), model2.get_eff(E), rtol=1e-12)
        all_ok &= ok

    print(f"Round-trip match: {'PASS' if all_ok else 'FAIL'}")

    # Also test loading legacy format directly
    model3 = load_efficiency(FISH_JSON)
    ok_legacy = all(
        np.isclose(model.get_eff(E), model3.get_eff(E), rtol=1e-12)
        for E in TEST_ENERGIES
    )
    print(f"Legacy load match: {'PASS' if ok_legacy else 'FAIL'}")
    print()
    return all_ok and ok_legacy


def test_extrapolation():
    print("=" * 60)
    print("TEST 6: Extrapolation warnings")
    print("=" * 60)

    model = from_fish2019_json(FISH_JSON)
    tests = [(50, True), (100, False), (500, False), (1400, False), (2000, True)]
    all_ok = True
    for E, expected in tests:
        got = model.is_extrapolating(E)
        ok = got == expected
        all_ok &= ok
        print(f"  E={E:>6.0f} keV  extrap={got!s:<6s}  expected={expected!s:<6s}  {'OK' if ok else 'FAIL'}")

    print(f"\nExtrapolation check: {'PASS' if all_ok else 'FAIL'}")
    print()
    return all_ok


def test_diagnostic_reports():
    print("=" * 60)
    print("TEST 7: Diagnostic reports")
    print("=" * 60)

    print("\n--- Fish 2019 ---")
    from_fish2019_json(FISH_JSON).print_report()

    print("\n--- Lab 7 ---")
    from_lab7_coefficients(-4.0, 0.8, -0.15, 0.02, -0.001, 0.0001).print_report()

    print("\n--- Lab 11 ---")
    from_lab11_power_law().print_report()
    print()
    return True


if __name__ == "__main__":
    results = []
    results.append(("Fish 2019 values", test_fish2019()))
    results.append(("Lab 7 model", test_lab7()))
    results.append(("Lab 11 model", test_lab11()))
    results.append(("BIC degree selection", test_bic_degree()))
    results.append(("Serialization", test_serialization()))
    results.append(("Extrapolation", test_extrapolation()))
    results.append(("Diagnostic reports", test_diagnostic_reports()))

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, ok in results:
        print(f"  {name:<30s} {'PASS' if ok else 'FAIL'}")
    all_pass = all(ok for _, ok in results)
    print(f"\nOverall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    sys.exit(0 if all_pass else 1)
