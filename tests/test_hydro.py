"""Physical limits, numerical cross-checks, and the shareable workflows."""

from math import gamma, pi

import numpy as np
import pandas as pd
import pytest
import yaml

from hydro import Model, contributions, cumulants, curve, model, trees
from run import ROOT, figure_one, panel
from triad import compare, example


def test_causal_multiplicities():
    assert set(trees()) == {("I3", (0, 1, 2), 6), ("G", (1, 2), 2), ("F", (1,), 2), ("F", (2,), 2)}


def test_spin_law():
    assert cumulants(2, 0.0, 0.0) == pytest.approx((2.0, 0.0), abs=1e-13)
    np.testing.assert_allclose(
        cumulants(4, 0.2, -0.1), (7.15439155634, -13.2408552852), atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("m", [1, 2])
def test_pure_initial_skewness(m):
    """At zero mean the on-site answer factors into two Green functions."""
    r = np.array([0.01, 0.125, 0.50, 0.875, 0.99])
    M = Model(m, Q=1.0, V=1.0, K=-0.8, b=0.0, d=0.0)
    D, z = 1.7, M.z
    exact = M.K * (gamma(1 + 1 / z) / pi) ** 2 * ((1 - r) / D**2) ** (1 / z)
    np.testing.assert_allclose(curve(M, r, D), exact, atol=1e-12, rtol=0)


@pytest.mark.parametrize("m", [1, 2])
def test_symmetry_and_scaling(m):
    r = np.array([0.02, 0.17, 0.43, 0.57, 0.83, 0.98])
    M = model(m, 2 * m, 0.05, 0.0, -0.28)
    values = curve(M, r)
    assert np.max(abs(values)) > 0.01
    np.testing.assert_allclose(values, values[::-1], atol=2e-13, rtol=0)
    skew = curve(model(m, 2 * m, 0.05, -0.1, -0.28), r)
    assert np.max(abs(skew - skew[::-1])) > 1.0e-3
    np.testing.assert_allclose(curve(M, r, 3.0), values * 3.0 ** (-2 / M.z), rtol=1e-13)


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("triad,r", [((-0.69, -0.51, 1.2), 0.38), ((0.11, 0.65, -0.76), 0.78)])
def test_native_numerics_against_time_integral(m, triad, r):
    numerical, exact = compare(Model(m, 1.28, 1.31, -0.35, 0.13, -0.31), triad, r)
    assert numerical == pytest.approx(exact, abs=2e-13, rel=0)


def test_standalone_yaml():
    on_disk = yaml.safe_load((ROOT / "triad.yaml").read_text())
    assert on_disk == yaml.safe_load(example())


def test_equal_endpoint_rates_and_forbidden_times():
    # On k0=-k1, k2=0 the early-slab endpoints coincide.
    k = np.array([-1.0, 1.0, 0.0])
    M = Model(1, 2.0, 1.0, -0.1, 0.1, -0.4)
    for radial in (True, False):
        with np.errstate(all="raise"):
            args = contributions(M, k, 0.5, radial=radial)
            assert np.isfinite(list(args.values())).all()
    with pytest.raises(ValueError):
        curve(M, [1.0])


def test_panel_calibration_and_supplied_mode():
    data = pd.read_csv(ROOT / "data/black_lines.csv", dtype={"panel": str})
    spec = yaml.safe_load((ROOT / "config.yaml").read_text())
    fits = {}
    for name, family in [("2a", "dipole"), ("2b", "dipole"), ("3", "quadrupole")]:
        points = data[data.panel == name]
        result, checks, _, _ = panel(name, spec[family], points, 512, "calibrate")
        fits[name] = result
        assert result["n_fit"] == 10 and result["n_check"] == 29
        assert result["check_max_pixels"] < 1.0
        assert np.isfinite(checks.error).all()
    shared = dict(spec["dipole"], D=fits["2a"]["D"], d_log_D=fits["2a"]["d_log_D"])
    metric, _, _, _ = panel("2b", shared, data[data.panel == "2b"], 512, "supplied")
    assert metric["n_fit"] == 0
    assert metric["check_rmse"] == pytest.approx(0.01207, abs=0.0001)


def test_fig1_guide_exponents():
    table = figure_one()
    for (m, order), group in table.groupby(["m", "order"]):
        slope = np.polyfit(np.log(group.time), np.log(group.guide), 1)[0]
        assert slope == pytest.approx(-(order - 1) / (2 * m + 2), abs=2e-13)


@pytest.mark.parametrize("spin,mean", [(0, 0.0), (2.2, 0.0), (2, 1.0), (2, -1.0), (2, np.nan)])
def test_rejects_invalid_laws(spin, mean):
    with pytest.raises(ValueError):
        model(1, spin, mean, 0.0, -0.1)


@pytest.mark.parametrize("m", [1, 2])
def test_cartesian_momentum_integral(m):
    """Independent rectangular quadrature of the time-integrated triads."""
    from scipy.special import roots_legendre

    M = model(m, 2 * m, 0.05, -0.1, -0.28)
    extent = 6.0
    v, w = roots_legendre(256)
    x, y = np.meshgrid(extent * v, extent * v)
    k = np.stack([-x - y, x, y])
    for r in [0.23, 0.72]:
        vals = sum(contributions(M, k, r, radial=False).values())
        direct = (r * (1 - r)) ** (1 / M.z) * (extent / (2 * pi)) ** 2 * (w @ vals @ w)
        assert direct == pytest.approx(curve(M, [r])[0], abs=2e-11, rel=0)
