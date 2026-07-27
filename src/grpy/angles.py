"""Core Grover-Rudolph angle machinery. Numpy only, no Qiskit."""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- conventions
# A target distribution over N = 2**n outcomes is a 1-D array `p` of length N,
# indexed by k, where the binary expansion of k is b_n(k) = z_1 z_2 ... z_n with
# z_1 the MOST significant bit. Level j of the dyadic tree corresponds to z_j.
#
# Qubit assignment: level j  ->  qubit index n - j.
# So z_1 lives on the highest-numbered qubit. Because Qiskit prints bitstrings
# most-significant-qubit-first, a counts key read left-to-right is exactly
# z_1 z_2 ... z_n = b_n(k). No reversal anywhere downstream.


def dyadic_masses(p: np.ndarray) -> list[np.ndarray]:
    """Hierarchical dyadic masses (Fase 1 of the memoir).

    Returns `masses` with masses[l] of length 2**l, where masses[l][w] is the
    total probability of every outcome whose first l bits equal w.
    masses[0] == [1.0] (up to normalisation), masses[n] == p.
    """
    p = np.asarray(p, dtype=float)
    N = p.size
    n = int(np.log2(N))
    if 2 ** n != N:
        raise ValueError(f"length of p must be a power of two, got {N}")
    if np.any(p < 0):
        raise ValueError("probabilities must be non-negative")

    masses = [p.copy()]
    cur = p
    for _ in range(n):
        cur = cur.reshape(-1, 2).sum(axis=1)
        masses.append(cur)
    masses.reverse()  # masses[l] has length 2**l
    return masses


def physical_angles(p: np.ndarray) -> list[np.ndarray]:
    """Physical rotation angles phi_w = 2*theta_w (Fase 2).

    Returns `phis` with phis[j] of length 2**(j-1) for stage j = 1..n, i.e.
    phis[j][u] is the Ry angle applied at level j when the previous levels are
    in the control pattern u (u read with z_1 as its most significant bit).

    Index 0 of the returned list is unused (None) so that phis[j] reads like the
    memoir's stage numbering.
    """
    masses = dyadic_masses(p)
    n = len(masses) - 1
    phis: list = [None]
    for j in range(1, n + 1):
        parent = masses[j - 1]          # length 2**(j-1)
        child = masses[j]               # length 2**j
        left = child[0::2]              # mass of prefix w0  (z_j = 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(parent > 0.0, left / np.where(parent > 0.0, parent, 1.0), 1.0)
        # numerical guard: ratio must live in [0, 1]
        ratio = np.clip(ratio, 0.0, 1.0)
        theta = np.arccos(np.sqrt(ratio))
        # empty branch -> no rotation (memoir: "masa nula => phi_w = 0")
        theta = np.where(parent > 0.0, theta, 0.0)
        phis.append(2.0 * theta)
    return phis


# ------------------------------------------------------- Gray code & Walsh-H
def gray(i: int) -> int:
    return i ^ (i >> 1)


def gray_flip_positions(m: int) -> list[int]:
    """Bit position flipped when stepping gray(i) -> gray(i+1), cyclically.

    Length 2**m. The final entry closes the ladder (gray(2**m - 1) -> gray(0)),
    which is the trailing CNOT the memoir adds "para restaurar la paridad".
    """
    if m == 0:
        return []
    size = 1 << m
    pos = []
    for i in range(1, size):
        pos.append(int((i & -i).bit_length() - 1))  # trailing zeros of i
    pos.append(m - 1)  # wrap-around
    return pos


def walsh_hadamard_angles(phi: np.ndarray) -> np.ndarray:
    """alpha = M phi with M[i, u] = 2**-m * (-1)**<gray(i), u>.

    `phi` is indexed by the control pattern u in natural binary order; the
    returned `alpha` is indexed by ladder step i (already in Gray order), so it
    can be consumed directly by the ladder builder.
    """
    phi = np.asarray(phi, dtype=float)
    size = phi.size
    m = int(np.log2(size))
    if 1 << m != size:
        raise ValueError("phi length must be a power of two")
    if m == 0:
        return phi.copy()
    idx = np.arange(size)
    parity = np.zeros((size, size), dtype=float)
    for i in idx:
        g = gray(int(i))
        # popcount of (g & u) mod 2
        anded = g & idx
        bits = np.array([bin(int(a)).count("1") & 1 for a in anded])
        parity[i] = 1.0 - 2.0 * bits
    return parity @ phi / size
