"""Target densities on [0,1] and their dyadic discretisation.

The three densities are the ones defined in Chapter 4 of the memoir. Constant
prefactors are dropped, exactly as argued there: they factor out of every
integral and cancel in the final normalisation, so keeping them would only add
round-off from irrational multipliers.

Discretisation follows the memoir: split [0,1] into 2**n equal subintervals,
integrate the density over each one to get the raw weight w_k, then normalise
p_k = w_k / sum(w). This *is* the first step of Grover-Rudolph, not a
preprocessing convenience.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

# Gauss-Legendre quadrature. 64 nodes per subinterval is overkill for these
# smooth integrands but costs nothing and keeps the discretisation error far
# below any noise effect we are trying to measure.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def _integrate(f: Callable[[np.ndarray], np.ndarray], a: float, b: float) -> float:
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return float(half * np.sum(_GL_WEIGHTS * f(half * _GL_NODES + mid)))


# --------------------------------------------------------------- the densities
def gaussian(x, mu: float = 0.5, sigma: float = 0.25):
    """Symmetric bell on [0,1]. sigma = 0.25 from mu + 2*sigma = 1."""
    x = np.asarray(x, dtype=float)
    return np.exp(-((x - mu) ** 2) / (2.0 * sigma**2))


def lognormal(x, mu: float = 0.0, sigma: float = 0.8):
    """Heavy right tail. Change of variable x' = 0.01 + 4.99x keeps x in [0,1]
    while avoiding ln(0) and placing the median inside the domain.
    sigma = 0.8 from exp(mu + 2*sigma) = 5."""
    x = np.asarray(x, dtype=float)
    xp = 0.01 + 4.99 * x
    return np.exp(-((np.log(xp) - mu) ** 2) / (2.0 * sigma**2)) / xp


def bimodal(x, mu1: float = 0.25, mu2: float = 0.75, sigma: float = 0.083):
    """Two narrow peaks separated by a near-empty valley. sigma from the
    99.74% rule (mu + 3*sigma = 1) so the two bells barely overlap."""
    x = np.asarray(x, dtype=float)
    return np.exp(-((x - mu1) ** 2) / (2.0 * sigma**2)) + np.exp(
        -((x - mu2) ** 2) / (2.0 * sigma**2)
    )


def lognormal_espejo(x, mu: float = 0.0, sigma: float = 0.8):
    """Log-normal reflected about the centre: heavy tail to the LEFT.

    This is the control for the hardware-bias hypothesis. It is the same
    computational problem as `lognormal` mirrored, so the two produce an
    identical gate count and an identical distance to the uniform. Any
    difference measured between them therefore comes from the device
    preferring one direction, not from one shape being harder.
    """
    return lognormal(1.0 - np.asarray(x, dtype=float), mu=mu, sigma=sigma)


def bimodal_asimetrica(
    x,
    w1: float = 0.75,
    mu1: float = 0.20,
    sigma1: float = 0.06,
    w2: float = 0.25,
    mu2: float = 0.68,
    sigma2: float = 0.10,
):
    """Two peaks of unequal weight, width and spacing.

    Completes the 2x2 design: it keeps the bimodality of `bimodal` while
    breaking its symmetry, so that "bimodal" and "symmetric" stop being
    confounded the way they are in the original three-distribution study.
    """
    x = np.asarray(x, dtype=float)
    return w1 * np.exp(-((x - mu1) ** 2) / (2.0 * sigma1**2)) + w2 * np.exp(
        -((x - mu2) ** 2) / (2.0 * sigma2**2)
    )


# The 2x2 factorial design of the protocol, plus the mirror control.
#
#              unimodal              bimodal
#   simétrica  gaussiana             bimodal
#   asimétrica lognormal             bimodal_asimetrica
#
#   control    lognormal_espejo  (pareja exacta de lognormal, reflejada)
DENSITIES: dict[str, Callable] = {
    "gaussiana": gaussian,
    "lognormal": lognormal,
    "lognormal_espejo": lognormal_espejo,
    "bimodal": bimodal,
    "bimodal_asimetrica": bimodal_asimetrica,
}

#: The 2x2 cells only, without the mirror control.
DESIGN_2X2 = ("gaussiana", "lognormal", "bimodal", "bimodal_asimetrica")

#: The matched pair that tests for a directional hardware bias.
MIRROR_PAIR = ("lognormal", "lognormal_espejo")


def discretise(density: Callable, n: int) -> np.ndarray:
    """Dyadic discretisation of `density` into 2**n normalised probabilities."""
    N = 2**n
    edges = np.linspace(0.0, 1.0, N + 1)
    w = np.array([_integrate(density, edges[k], edges[k + 1]) for k in range(N)])
    if np.any(w < 0):
        raise ValueError("density produced negative mass; check its definition")
    total = w.sum()
    if total <= 0:
        raise ValueError("density integrates to zero over [0,1]")
    return w / total


def target(name: str, n: int) -> np.ndarray:
    """Convenience: discretise one of the three named densities."""
    try:
        density = DENSITIES[name]
    except KeyError:
        raise KeyError(
            f"unknown distribution {name!r}; expected one of {sorted(DENSITIES)}"
        ) from None
    return discretise(density, n)
