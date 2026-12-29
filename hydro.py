"""On-site connected trees for Eq. (10) of arXiv:2612.39659v1.

sft-wick enumerates how external legs attach. We supply the gradient factors,
time ordering, boundary rule and the continuum integrals. Units: D=t2=1
internally. No raw simulation or image data are used here.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import gamma, pi

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
import sft_wick as sw


@dataclass(frozen=True)
class Model:
    m: int
    Q: float  # T chi
    V: float  # initial second cumulant
    K: float  # initial third cumulant
    b: float  # chi'/chi
    d: float  # D'/D

    @property
    def a(self):
        return self.b + self.d  # sigma'/sigma

    @property
    def z(self):
        return 2 * (self.m + 1)


def cumulants(spin, mean, cubic):
    """Finite spin sum, natural exponent lambda1*s + cubic*s**3."""
    if not np.isfinite([spin, mean, cubic]).all():
        raise ValueError("Use finite spin-law parameters")
    if spin <= 0 or not float(2 * spin).is_integer() or abs(mean) >= spin:
        raise ValueError("Need positive integer or half-integer S and |mean| < S")
    s = np.arange(-spin, spin + 1, dtype=float)

    def weights(lin):
        return softmax(lin * s + cubic * s**3)

    lin = brentq(lambda a: weights(a) @ s - mean, -100.0, 100.0, xtol=1e-14)
    return weights(lin) @ (s - mean) ** 2, weights(lin) @ (s - mean) ** 3


def model(m, spin, mean_fraction, cubic, d):
    if m not in (1, 2) or not np.isfinite(d):
        raise ValueError("Use m=1 or 2 and a finite logarithmic slope")
    mean = mean_fraction * spin
    Q, thermal_third = cumulants(spin, mean, 0.0)
    V, K = cumulants(spin, mean, cubic)
    if min(Q, V) <= 0 or not np.isfinite([Q, V, K, thermal_third]).all():
        raise ValueError("Degenerate spin law")
    return Model(m, Q, V, K, thermal_third / Q**2, d)


@lru_cache(maxsize=1)
def trees():
    """Return (vertex, external response labels, Wick multiplicity) from L0.

    Only count pairings here. R phases and the action sign are included
    in the real physical vertices below. Pin I3 at 0- after pairing.
    """
    n = sw.Field("n", sw.FieldType.PHYSICAL)
    q = sw.Field("pi", sw.FieldType.RESPONSE)
    action = sw.Action(
        [sw.Vertex([q, q, q], "I3"), sw.Vertex([q, n, n], "F"), sw.Vertex([q, q, n], "G")]
    )
    result = sw.compute_moment(
        [n(x) for x in "xyz"],
        action,
        order=1,
        target="connected",
        response_phase=False,
        certify=True,
    )
    graphs = []
    for term in result.diagram_terms_by_order[1]:
        number, symbol = term.coupling_sum.factors
        if number.denominator != 1:
            raise ValueError("Expected integral Wick multiplicity")
        legs = tuple(sorted("xyz".index(p.spatial_left) for p in term.propagators if p.kind == "R"))
        if symbol.name == "I3" or 0 not in legs:
            graphs.append((symbol.name, legs, number.numerator))
    if len(graphs) != 4:
        raise ValueError("Unexpected connected cubic expansion")
    return tuple(graphs)


def vertices(M, k):
    """Bare symmetrized drift coefficient F_i and noise covariance D1_12."""
    p = M.m + 1
    q = k**p
    f = 0.5 * (M.b * q**2 - (-1) ** p * M.a * q * (q.sum(axis=0) - q))
    d12 = 2 * M.Q * M.a * (-1) ** p * q[1] * q[2]
    return f, d12


def _power_difference(x, y, alpha):
    """(x^-alpha - y^-alpha)/(y-x), including equal rates."""
    d = (y - x) / x
    ratio = np.divide(-np.expm1(-alpha * np.log1p(d)), d, out=np.full_like(d, alpha), where=d != 0)
    return x ** (-alpha - 1) * ratio


def _exp_difference(x, y):
    delta = abs(x - y)
    return np.exp(-np.minimum(x, y)) * np.divide(
        -np.expm1(-delta), delta, out=np.ones_like(delta), where=delta != 0
    )


def contributions(M, k, r, *, radial):
    """Individual trees at t=(0,r,1). k has three signed rows with sum zero.

    The total exponent along a vertex-time segment is affine in that time.
    Its endpoint values therefore suffice for exact integration. With radial
    integration, the common Gamma(2/z)/z factor is added by curve().
    """
    if not 0 < r < 1:
        raise ValueError("Need 0 < t1/t2 < 1")
    l0, l1, l2 = k**M.z
    start = l1 * r + l2
    split = l0 * r + l2 * (1 - r)
    end = l0 + l1 * (1 - r)
    alpha = 2 / M.z

    def integral(x, y):
        return _power_difference(x, y, alpha) if radial else _exp_difference(x, y)

    early = r * integral(start, split)
    late = (1 - r) * integral(split, end)
    transient = {
        1: r * integral(start, l0 * r + l2 * (1 + r)),
        2: integral(start, l0 + l1 * (1 + r)),
    }
    f, d12 = vertices(M, k)
    out = {}
    for name, legs, count in trees():
        if name == "I3" and legs == (0, 1, 2):
            kernel = start ** (-alpha) if radial else np.exp(-start)
            out["initial"] = (count / 6) * M.K * kernel
        elif name == "G" and legs == (1, 2):
            out["noise"] = (count / 2) * d12 * M.V * early
        elif name == "F" and legs in ((1,), (2,)):
            i = legs[0]
            stationary = early if i == 1 else early + late
            out[f"drift{i}"] = count * f[i] * M.V * (M.Q * stationary + (M.V - M.Q) * transient[i])
        else:
            raise ValueError(f"Unexpected graph {name} {legs}")
    return out


def curve(M, r, D=1.0, angles=512):
    """Compute c3 * tbar^(2/z) on site, with tbar = sqrt(t1*(t2-t1))."""
    if not np.isfinite(D) or D <= 0 or angles < 1:
        raise ValueError("Need positive D and angular resolution")
    theta = (np.arange(angles) + 0.5) * pi / angles
    u, v = np.cos(theta), np.sin(theta)
    k = np.stack((-u - v, u, v))
    norm = gamma(2 / M.z) / (2 * pi * M.z) * D ** (-2 / M.z)
    return np.array(
        [
            norm
            * (x * (1 - x)) ** (1 / M.z)
            * np.mean(sum(contributions(M, k, x, radial=True).values()))
            for x in r
        ]
    )
