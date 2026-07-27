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


def signal(ideal, measured) -> float:
    """Fraction of the distribution's structure that survived, on W1.

        S = 1 - W1n(ideal, measured) / W1n(ideal, uniform)

    1.0 is a perfect preparation; 0.0 means the result is as far from the
    target as a flat distribution would be, i.e. the circuit no longer
    carries any information about the density.

    Two normalisations are happening at once, and both are necessary. The
    denominator makes shapes comparable -- the five densities are not
    equally distinguishable from uniform, so raw distances cannot be
    compared across them. Building on W1 rather than TVD makes register
    sizes comparable, because W1's sampling floor is flat in n while TVD's
    grows like sqrt(2**n / shots).
    """
    ideal = _as_prob(ideal)
    uniform = np.full(ideal.size, 1.0 / ideal.size)
    reference = wasserstein1_norm(ideal, uniform)
    if reference <= 0:
        return float("nan")
    return 1.0 - wasserstein1_norm(ideal, measured) / reference


def sampling_floor(
    ideal, shots: int, *, repeats: int = 200, seed: int = 20260727
) -> dict[str, float]:
    """What each metric reads for a PERFECT circuit, given finite shots.

    Draws `repeats` multinomial samples of size `shots` from the ideal
    distribution and averages each metric over them. Nothing here is noisy
    except the sampling, so whatever comes back is the floor below which a
    measurement cannot distinguish hardware error from counting statistics.

    Always plot this alongside TVD. At n = 9 with 4096 shots the TVD floor
    is about 0.136 -- larger than most of the hardware effect being looked
    for -- so a TVD-versus-n curve without its floor drawn on the same axes
    is not interpretable.
    """
    ideal = _as_prob(ideal)
    rng = np.random.default_rng(seed)
    t = w = s = 0.0
    for _ in range(repeats):
        sampled = rng.multinomial(shots, ideal) / shots
        t += tvd(ideal, sampled)
        w += wasserstein1_norm(ideal, sampled)
        s += signal(ideal, sampled)
    return {
        "tvd_floor": t / repeats,
        "w1_norm_floor": w / repeats,
        "signal_ceiling": s / repeats,
        "shots": shots,
        "repeats": repeats,
    }


def shots_for_tvd_floor(n: int, target_floor: float = 0.02) -> int:
    """Shots needed to hold the TVD sampling floor at `target_floor`.

    The floor scales as c*sqrt(2**n / shots); c ~ 0.385 was calibrated
    empirically on these densities. Grows with 2**n, which is why a
    constant-shot sweep in n measures mostly counting statistics.
    """
    if target_floor <= 0:
        raise ValueError("target_floor must be positive")
    return int(np.ceil(0.385**2 * 2**n / target_floor**2))


def report(ideal, measured, *, shots: int | None = None) -> dict[str, float]:
    """All metrics at once, for dumping into a results JSON."""
    out = {
        "tvd": tvd(ideal, measured),
        "w1": wasserstein1(ideal, measured),
        "w1_norm": wasserstein1_norm(ideal, measured),
        "signal": signal(ideal, measured),
    }
    if shots is not None:
        out.update(sampling_floor(ideal, shots, repeats=60))
    return out
