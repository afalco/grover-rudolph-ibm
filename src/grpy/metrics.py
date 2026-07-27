"""Distances between the ideal and the measured distribution.

Two metrics, chosen in Chapter 4 for complementary reasons: TVD is blind to the
geometry of the outcome space and therefore reports flattening, while W1 is
sensitive to it and therefore reports directional drift. Reporting only one of
them cannot distinguish depolarising flattening from a systematic bias.
"""
from __future__ import annotations

import numpy as np


def _as_prob(v, size: int | None = None) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if size is not None and v.size != size:
        raise ValueError(f"length mismatch: {v.size} vs {size}")
    if np.any(v < -1e-12):
        raise ValueError("negative entries in a probability vector")
    return np.clip(v, 0.0, None)


def tvd(p, q) -> float:
    """Total variation distance, 0.5 * sum |p_i - q_i|. Bounded in [0, 1]."""
    p = _as_prob(p)
    q = _as_prob(q, p.size)
    return float(0.5 * np.abs(p - q).sum())


def wasserstein1(p, q) -> float:
    """W1 on the integer line with unit spacing: sum_i |F_p(i) - F_q(i)|.

    Unit spacing means the value scales with 2**n, so W1 is comparable across
    distributions at fixed n but NOT across different n. Use `wasserstein1_norm`
    when sweeping n.
    """
    p = _as_prob(p)
    q = _as_prob(q, p.size)
    return float(np.abs(np.cumsum(p) - np.cumsum(q))[:-1].sum())


def wasserstein1_norm(p, q) -> float:
    """W1 with the outcome index rescaled onto [0, 1].

    Divides by N so that a sweep over n compares like with like: moving all the
    mass one bin to the right costs 1/N here rather than 1, which is the right
    normalisation once the bins are dyadic subintervals of a fixed domain.
    """
    p = _as_prob(p)
    return wasserstein1(p, q) / p.size


def counts_to_probs(counts: dict[str, int], n: int) -> np.ndarray:
    """Turn a Qiskit counts dict into a length-2**n probability vector.

    Assumes the bitstring key reads z_1 z_2 ... z_n left to right, which is what
    `grpy.circuit.build_circuit` guarantees via its qubit-to-clbit mapping.
    """
    probs = np.zeros(2**n, dtype=float)
    total = 0
    for key, c in counts.items():
        bits = key.replace(" ", "")
        if len(bits) != n:
            raise ValueError(f"counts key {key!r} is not {n} bits wide")
        probs[int(bits, 2)] += c
        total += c
    if total == 0:
        raise ValueError("empty counts")
    return probs / total


def report(ideal, measured, *, n: int | None = None) -> dict[str, float]:
    """All metrics at once, for dumping into a results JSON."""
    return {
        "tvd": tvd(ideal, measured),
        "w1": wasserstein1(ideal, measured),
        "w1_norm": wasserstein1_norm(ideal, measured),
    }
