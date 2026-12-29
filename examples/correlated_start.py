"""An optional four-site check of the connected three-time function.

Discretize Eqs. (3)–(8) of arXiv:2612.39659v1 with m=1 on a periodic
ring of unit spacing. The constants below are illustrative. Compare
one interaction insertion with direct integration of the same trees.
This is a finite-system test, separate from the continuum scaling plots.
"""

import numpy as np
import sft_wick as sw
from scipy.integrate import quad
from scipy.linalg import expm

N = 4
T, CHI, SIGMA = 0.81, 1.27, 0.26
CHI_PRIME, SIGMA_PRIME = 0.18, 0.071
T1, T2 = 0.31, 0.84
SITES = [(0, 0, 0), (0, 0, 1), (0, 1, 2), (0, 1, 3)]
EYE = np.eye(N)
B = np.roll(EYE, 1, axis=1) + np.roll(EYE, -1, axis=1) - 2 * EYE  # second difference
A = -(SIGMA / CHI) * (B @ B.T)


def response(t, s=0.0):
    return expm(A * (t - s))


def driven_covariance(x, t, y, s):
    # InitialState adds the propagated initial covariance separately.
    return T * CHI * (response(abs(t - s)) - response(t + s))


def initial_laws():
    diagonal = np.einsum("ij,ik->ijk", EYE, EYE)
    yield "thermal", T * CHI * EYE, T**2 * CHI * CHI_PRIME * diagonal
    yield "product", 0.63 * EYE, 0.19 * diagonal

    # Mix independent draws with weights (0.1, 0.8, 0.1). Integer weights
    # before normalization keep the third tensor exactly symmetric.
    w = 10 * EYE + B
    yield "correlated", 0.63 * (w @ w.T) / 100, (0.19 * np.einsum("il,jl,kl->ijk", w, w, w) / 1000)


def wick_evaluator(cov, third):
    # Each component is a site. D0 + D1·n is the noise covariance
    # 2 T B diag(σ + σ' n) Bᵀ through first order in density.
    d0 = 2 * T * SIGMA * (B @ B.T)
    d1 = 2 * T * SIGMA_PRIME * np.einsum("ik,jk->ijk", B, B)
    drift = -SIGMA_PRIME / CHI * np.einsum("ij,jk->ijk", B, B)
    drift += SIGMA * CHI_PRIME / (2 * CHI**2) * np.einsum("ij,jk->ijk", B @ B, EYE)
    system = sw.System(
        sw.FieldSpec("phi", N),
        sw.ExplicitR(response, iso_R=False),
        sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                sw.ExponentialTemporal(lam=0, sigma_t=1), sw.ExponentialSpatial(sigma_x=1)
            ),
            sigma2=sw.ConstantImpulse(d0),
        ),
        initial_state=sw.InitialState(covariance=cov, cumulants=(third,)),
        vertices=(sw.LocalVertex("F", (drift + drift.swapaxes(1, 2)) / 2),),
        km_vertices=(sw.KramersMoyalVertex("G", n_psi=2, coupling=d1),),
    )
    props = system.propagators(
        t_max=T2, diag_C=False, c_closed_form=driven_covariance, c_closed_form_only=True
    )
    expansion = system.expand(
        ("phi_a(x)", "phi_b(y)", "phi_c(z)"),
        orders=(1,),
        target="connected",
        diag_R=False,
        diag_C=False,
    )

    def evaluate(sites, t):
        return expansion.evaluate(
            props,
            component_pair=sites,
            positions={"x": 0.0, "y": 0.0, "z": 0.0},
            external_times={"x": 0.0, "y": t, "z": T2},
            t_final=T2,
            method="gauss_legendre",
            n_gauss=20,
        ).total

    return evaluate


def direct(cov, third, sites, t):
    """Contract each contribution explicitly, using adaptive time integrals."""
    a, b, c = sites
    initial = response(t)[b] @ third[a] @ response(T2)[c]

    def noise(s):
        left = response(t, s)[b] @ B
        right = response(T2, s)[c] @ B
        return 2 * T * SIGMA_PRIME * ((left * right) @ response(s) @ cov[:, a])

    def drift(s, u, i, v, j):
        x = response(s) @ cov[:, a]
        y = (driven_covariance(0, s, 0, v) + response(s) @ cov @ response(v).T)[:, j]
        term = -SIGMA_PRIME / CHI * (B @ (x * (B @ y) + y * (B @ x)))
        term += SIGMA * CHI_PRIME / CHI**2 * (B @ B @ (x * y))
        return response(u, s)[i] @ term

    return (
        initial
        + quad(noise, 0, t, epsabs=1e-13)[0]
        + quad(drift, 0, t, args=(t, b, T2, c), epsabs=1e-13)[0]
        + quad(drift, 0, T2, args=(T2, c, t, b), points=[t], epsabs=1e-13)[0]
    )


def main():
    print("Initial law   max |Wick - direct|   max |forward - reversed|")
    for name, cov, third in initial_laws():
        evaluate = wick_evaluator(cov, third)
        pairs = [(sites, T1) for sites in SITES] + [(sites[::-1], T2 - T1) for sites in SITES]
        wick = np.array([evaluate(sites, t) for sites, t in pairs])
        ref = np.array([direct(cov, third, sites, t) for sites, t in pairs])
        np.testing.assert_allclose(wick, ref, rtol=0, atol=1e-12, equal_nan=False)
        forward, reverse = np.split(wick, 2)
        asymmetry = np.max(np.abs(forward - reverse))
        print(f"{name:<12}  {np.max(np.abs(wick - ref)):>17.3e}   {asymmetry:>24.3e}")
        if name == "thermal":
            np.testing.assert_allclose(forward, reverse, rtol=0, atol=1e-12)
        elif asymmetry < 1e-4:
            raise AssertionError(f"Unexpected time symmetry for the {name} example")


if __name__ == "__main__":
    main()
