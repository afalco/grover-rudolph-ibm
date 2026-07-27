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


DENSITIES: dict[str, Callable] = {
    "gaussiana": gaussian,
    "lognormal": lognormal,
    "bimodal": bimodal,
}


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
