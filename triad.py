"""Native sft-wick check for one closed momentum triangle before integration."""

from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from sft_wick.workflow.config import load_workflow_config, run_workflow

from hydro import Model, contributions


def workflow(M, k, r):
    """Three component indices denote external momenta, not independent sites.

    At one insertion every internal edge terminates on a labelled external
    operator. The diagonal covariance below supplies the value C(k,-k).
    """
    if not np.isclose(sum(k), 0.0) or len(k) != 3 or 0 in k:
        raise ValueError("Use a nonzero closed momentum triad")
    p = M.m + 1
    rates = np.array(k) ** M.z
    initial = np.zeros((3, 3, 3))
    drift = np.zeros_like(initial)
    diffusion = np.zeros_like(initial)
    for i, j, h in permutations(range(3)):
        initial[i, j, h] = M.K
        # Fourier derivatives on the two differentiated legs, with signs.
        ij, ih = (-k[i] * k[j]) ** p, (-k[i] * k[h]) ** p
        drift[i, j, h] = (M.b * rates[i] - M.a * (ij + ih)) / 2
        diffusion[i, j, h] = 2 * M.Q * M.a * ij

    return {
        "system": {
            "field": {"name": "phi", "n_components": 3},
            "linear": {"type": "diagonal", "gamma": rates.tolist()},
            "noise": {
                "kappa2": {
                    "type": "separable_translation",
                    "temporal": {"type": "exponential", "lam": 0.0, "sigma_t": 1.0},
                    "spatial": {"type": "exponential", "sigma_x": 1.0},
                },
                "sigma2": {"type": "constant", "amplitude": np.diag(2 * M.Q * rates).tolist()},
            },
            "initial_state": {
                "covariance": (M.V * np.eye(3)).tolist(),
                "cumulants": [initial.tolist()],
            },
            "vertices": [{"name": "F", "coupling": drift.tolist()}],
            "km_vertices": [{"name": "G", "n_psi": 2, "coupling": diffusion.tolist()}],
        },
        "expand": {
            "observable": ["phi_a(x)", "phi_b(y)", "phi_c(z)"],
            "orders": [1],
            "target": "connected",
        },
        "propagators": {"t_max": 1.0},
        "sweep": {
            "positions_grid": {"x": [0], "y": [0], "z": [0]},
            "external_times_grid": {"x": [0.0], "y": [float(r)]},
            "component_tuples": [[0, 1, 2]],
            "t_final_grid": [1.0],
            "method": "gauss_legendre",
            "n_gauss": 40,
        },
    }


def compare(M, k, r):
    """Compare sft-wick numerical integration with the analytic time integral."""
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "triangle.yaml"
        path.write_text(yaml.safe_dump(workflow(M, k, r)), encoding="utf-8")
        _, table = run_workflow(load_workflow_config(path))
    numerical = float(table["value"].iloc[0])
    closed = float(sum(contributions(M, np.asarray(k), r, radial=False).values()))
    return numerical, closed


def example():
    # Simple binary fractions keep the standalone YAML easy to inspect.
    M = Model(m=1, Q=2.0, V=1.5, K=-0.5, b=-0.125, d=-0.25)
    k = (-1.25, 0.5, 0.75)
    r = 0.25
    value, closed = compare(M, k, r)
    np.testing.assert_allclose(value, closed, atol=1e-13, rtol=0, equal_nan=False)
    header = (
        "# Single Fourier triad of Eqs. (5)-(10), arXiv:2612.39659v1\n"
        "# sft-wick run triad.yaml   (tested with PyPI 0.8.1)\n"
        "# m=1, k=(-1.25, 0.5, 0.75), t=(0, 0.25, 1), D=1\n"
        "# Q=2, V=1.5, K=-0.5, chi'/chi=-0.125, D'/D=-0.25\n"
        "# Illustrative parameters. No Fourier integration in this file.\n"
        f"# Expected connected order-1 value: {closed:.13g}\n"
    )
    spec = workflow(M, k, r)
    spec["output"] = [{"type": "table", "format": "markdown"}]
    return header + yaml.safe_dump(spec, sort_keys=False)


if __name__ == "__main__":
    Path("triad.yaml").write_text(example(), encoding="utf-8")
