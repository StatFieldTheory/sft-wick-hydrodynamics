"""Reconstruct the continuum panels and save the full calibration diagnostics."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from hydro import curve, model, trees
from triad import compare
from plots import draw_curves, draw_transfer, draw_tails

ROOT = Path(__file__).resolve().parent
PANEL = {"2a": "dipole", "2b": "dipole", "3": "quadrupole"}
PIXELS = {"2a": 30600, "2b": 66200, "3": 4365}


def fit(M, x, y, angles):
    """Linear least squares in D^(-2/z) and D^(-2/z) * D'/D."""
    base = curve(replace(M, d=0.0), x, angles=angles)
    slope = curve(replace(M, d=1.0), x, angles=angles) - base
    design = np.column_stack([base, slope])
    coeff, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
    if rank != 2 or coeff[0] <= 0:
        raise ValueError("Cannot identify positive effective D")
    return coeff[0] ** (-M.z / 2), coeff[1] / coeff[0], singular[0] / singular[1]


def panel(key, spec, points, angles, mode):
    cubic = 0.0 if key == "2a" else spec["skew_cubic"]
    M = model(spec["m"], spec["spin"], spec["mean_fraction"], cubic, 0.0)
    x, y = points.ratio.to_numpy(), points.ordinate.to_numpy()
    if len(x) != 39 or not np.isfinite([x, y]).all() or np.any(np.diff(x) <= 0):
        raise ValueError(f"Expected 39 ordered finite readings for panel {key}")
    select = np.arange(len(x)) % 4 == 0
    if mode == "calibrate":
        D, d, condition = fit(M, x[select], y[select], angles)
    else:
        D, d, condition = spec["D"], spec["d_log_D"], np.nan
        if D is None or d is None or not np.isfinite([D, d]).all() or D <= 0:
            raise ValueError("For supplied mode set both positive D and finite d_log_D")
        select[:] = False
    M = replace(M, d=d)
    pred = curve(M, x, D, angles)
    if not np.isfinite(pred).all():
        raise ArithmeticError("Nonfinite prediction")
    error = pred - y
    # Verify the time integration against the released workflow, before
    # the analytic radial integral, using this panel's thermodynamic inputs.
    mode_error = []
    for k, r in [((-0.69, -0.51, 1.2), 0.38), ((0.16, 0.65, -0.81), 0.71)]:
        num, exact = compare(M, k, r)
        np.testing.assert_allclose(num, exact, atol=1e-11, rtol=1e-11, equal_nan=False)
        mode_error.append(abs(num - exact))
    grid = np.linspace(0.01, 0.99, 197)
    values = curve(M, grid, D, angles)
    refined = curve(M, grid, D, angles * 2)
    if (
        not np.isfinite([values, refined, values - refined]).all()
        or not np.isfinite(mode_error).all()
    ):
        raise ArithmeticError("Nonfinite integration result")
    np.testing.assert_allclose(values, refined, atol=1e-10, rtol=1e-8, equal_nan=False)
    if key == "2a":
        np.testing.assert_allclose(values, values[::-1], atol=1e-11, rtol=1e-9, equal_nan=False)
    metrics = dict(
        panel=key,
        transport=mode,
        D=D,
        d_log_D=d,
        Q=M.Q,
        V=M.V,
        K=M.K,
        chi_slope=M.b,
        design_condition=condition,
        n_fit=int(select.sum()),
        n_check=int((~select).sum()),
        check_rmse=np.sqrt(np.mean(error[~select] ** 2)),
        check_max_pixels=np.max(abs(error[~select])) * PIXELS[key],
        mode_max_abs=max(mode_error),
        angular_max_abs=np.max(abs(values - refined)),
        reflection_max_abs=np.max(abs(values - values[::-1])),
    )
    return (
        metrics,
        points.assign(used_for_fit=select, prediction=pred, error=error),
        pd.DataFrame(dict(panel=key, ratio=grid, prediction=values)),
        M,
    )


def figure_one():
    """Read approximate marker centers. Normalize only the slope guides."""
    px = pd.read_csv(ROOT / "data" / "fig1_pixels.csv")
    series = []
    for m, t in px.groupby("m"):
        origin, scale = {1: (84.5, 147.8), 2: (909.5, 164.0)}[m]
        time = 10 ** ((t.x.to_numpy() - 189.5) / 294.3)
        for order in (2, 3, 4):
            y = 10 ** (-1 - (t[f"y{order}"].to_numpy() - origin) / scale)
            exponent = -(order - 1) / (2 * (m + 1))
            # Fixed slope from Eq. (9), one visual amplitude from late markers.
            mask = np.isfinite(y) & (time >= 1e3)
            norm = np.exp(np.mean(np.log(y[mask]) - exponent * np.log(time[mask])))
            series.append(
                pd.DataFrame(
                    dict(
                        m=m,
                        order=order,
                        time=time,
                        marker=y,
                        exponent=exponent,
                        guide=norm * time**exponent,
                    )
                )
            )
    return pd.concat(series, ignore_index=True)


def run(config, out):
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    mode, angles = cfg["transport"], cfg["angles"]
    if mode not in ("calibrate", "supplied"):
        raise ValueError("Expected transport: calibrate or supplied")
    if type(angles) is not int or angles < 128:
        raise ValueError("Use at least 128 angular nodes")
    if cfg["dipole"]["m"] != 1 or cfg["quadrupole"]["m"] != 2:
        raise ValueError("Figure assignment requires m=1 and m=2")
    obs = pd.read_csv(ROOT / "data" / "black_lines.csv", dtype={"panel": str})
    print("Connected causal trees (name, response legs, multiplicity):", trees())
    results = [
        panel(key, cfg[family], obs[obs.panel == key], angles, mode)
        for key, family in PANEL.items()
    ]
    metrics, checks, grids, models = zip(*results)
    diagnostics = pd.DataFrame(metrics)
    checks, grids = pd.concat(checks), pd.concat(grids)
    out.mkdir(parents=True, exist_ok=True)
    target = checks[checks.panel == "2b"].copy()
    # A direct test of sharing the thermal parameters with the skewed panel.
    transfer = curve(
        replace(models[1], d=models[0].d), target.ratio.to_numpy(), metrics[0]["D"], angles
    )
    target["with_2a_transport"] = transfer
    target["transfer_error"] = transfer - target.ordinate
    tails = figure_one()
    for name, frame in [
        ("summary", diagnostics),
        ("comparison", checks),
        ("curves", grids),
        ("transfer", target),
        ("tails", tails),
    ]:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")
    draw_curves(grids, checks, mode, out)
    draw_transfer(target, mode, out)
    draw_tails(tails, out)
    print(diagnostics.to_string(index=False))
    print("2a -> 2b RMSE:", np.mean(target.transfer_error**2) ** 0.5)
    print("Wrote plots and tables to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    run(args.config, args.out)
