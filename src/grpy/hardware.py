"""Read a raw hardware record and ask it the questions the protocol poses.

Everything here works off the committed JSON in `data/raw/`, never off a live
connection. A hardware run is a historical object: the calibration that
produced it is gone, so the file is the experiment and this module is the only
thing allowed to interpret it.

The central quantity is the mean Hamming weight, `mean_hamming`. A measured
distribution that carries fewer |1> than the ideal has had mass fall towards
|00...0>, which is the signature of a device biased in that direction. It is
what turns "the mirror pair separated" into "the mirror pair separated because
the device drops excitations".
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from .metrics import counts_to_probs, signal, tvd, wasserstein1_norm


def load(path, processed=None) -> dict:
    """Load a raw record, keyed by (distribution, n).

    If a `gate_counts_<backend>.json` sits in the processed directory, its
    values are merged in. Those counts are a reconstruction, not a measurement,
    which is exactly why they live outside the raw record: `data/raw/` holds
    what the device returned and nothing else.
    """
    path = pathlib.Path(path)
    data = json.loads(path.read_text())

    reconstructed = {}
    processed = pathlib.Path(processed) if processed else path.parents[1] / "processed"
    counts_file = processed / f"gate_counts_{data.get('backend', '')}.json"
    if counts_file.exists():
        reconstructed = json.loads(counts_file.read_text()).get("counts", {})

    runs = {}
    for run in data["runs"]:
        ideal = np.asarray(run["ideal"], dtype=float)
        measured = counts_to_probs(run["counts"], run["n"])
        extra = reconstructed.get(f"{run['distribution']}|{run['n']}", {})
        runs[(run["distribution"], run["n"])] = {
            **run,
            "ideal": ideal,
            "measured": measured,
            "two_qubit_gates": run.get("two_qubit_gates")
            or run.get("two_qubit_gates_reference")
            or extra.get("two_qubit_gates"),
            "depth": run.get("depth") or extra.get("depth"),
        }
    return {"meta": {k: v for k, v in data.items() if k != "runs"}, "runs": runs}


def latest(directory="data/raw") -> pathlib.Path:
    """Most recent raw record in a directory."""
    files = sorted(pathlib.Path(directory).glob("hardware_*.json"))
    if not files:
        raise FileNotFoundError(f"no hay registros de hardware en {directory}")
    return files[-1]


# ------------------------------------------------------------------ Hamming
def mean_hamming(p) -> float:
    """Expected number of |1> in the register, under distribution p."""
    p = np.asarray(p, dtype=float)
    return float(sum(pi * bin(k).count("1") for k, pi in enumerate(p)))


def hamming_drift(ideal, measured) -> float:
    """Measured minus ideal mean Hamming weight.

    Negative means the register came back with fewer excitations than it
    should have: mass fell towards |00...0>. Both T1 relaxation during the
    circuit and an asymmetric readout (P(0|1) > P(1|0)) produce this, and
    counts alone cannot tell them apart -- see `docs` in the results section.
    """
    return mean_hamming(measured) - mean_hamming(ideal)


def bias_excess(ideal, measured, n: int) -> float:
    """Drift beyond what mixing towards the uniform distribution explains.

    This separation is essential and easy to get wrong. Depolarising noise
    pulls any state towards the maximally mixed one, whose mean Hamming weight
    is n/2. A distribution starting above n/2 therefore *must* lose weight, and
    one starting below *must* gain it, with no directional bias involved at
    all. Reading a raw drift as evidence of relaxation double-counts that.

    What is left after subtracting the mixing target is the genuine bias. The
    cleanest cases are densities whose ideal weight is exactly n/2 -- the
    symmetric ones -- because mixing predicts no drift for them, so anything
    measured is bias.
    """
    ideal_w = mean_hamming(ideal)
    floor = min(ideal_w, n / 2) if ideal_w <= n / 2 else n / 2
    return mean_hamming(measured) - floor


def symmetric_bias(record) -> list[dict]:
    """Bias measured on the densities that sit exactly at n/2.

    For these, mixing towards uniform predicts zero drift, so the measured
    drift is the device bias with no correction needed. This is the load-
    bearing evidence: no modelling assumptions, just a distribution that
    should not move and does.
    """
    rows = []
    for (name, n), run in sorted(record["runs"].items()):
        ideal_w = mean_hamming(run["ideal"])
        if abs(ideal_w - n / 2) > 1e-9:
            continue
        rows.append(
            {
                "distribution": name,
                "n": n,
                "hamming_ideal": ideal_w,
                "hamming_measured": mean_hamming(run["measured"]),
                "bias": mean_hamming(run["measured"]) - ideal_w,
            }
        )
    return rows


def damping_correlation(record, n: int) -> tuple[float, list[str]]:
    """Correlation, across densities, between ideal Hamming weight and loss.

    If the device drops excitations at a roughly constant per-qubit rate, a
    distribution sitting on heavy states loses proportionally more. A high
    correlation is therefore evidence for that mechanism and against a
    shape-specific explanation.
    """
    names, weights, losses = [], [], []
    for (name, size), run in sorted(record["runs"].items()):
        if size != n:
            continue
        names.append(name)
        weights.append(mean_hamming(run["ideal"]))
        losses.append(-hamming_drift(run["ideal"], run["measured"]))
    if len(names) < 3:
        return float("nan"), names
    return float(np.corrcoef(weights, losses)[0, 1]), names


# ------------------------------------------------------------------ summary
def summarise(record) -> list[dict]:
    """One row per (distribution, n), with everything the protocol asks for."""
    rows = []
    for (name, n), run in sorted(record["runs"].items()):
        ideal, measured = run["ideal"], run["measured"]
        rows.append(
            {
                "distribution": name,
                "n": n,
                "shots": run.get("shots"),
                "two_qubit_gates": run.get("two_qubit_gates")
                or run.get("two_qubit_gates_reference"),
                "tvd": tvd(ideal, measured),
                "w1_norm": wasserstein1_norm(ideal, measured),
                "signal": signal(ideal, measured),
                "hamming_ideal": mean_hamming(ideal),
                "hamming_measured": mean_hamming(measured),
                "hamming_drift": hamming_drift(ideal, measured),
            }
        )
    return rows


def mirror_contrast(record, pair=("lognormal", "lognormal_espejo")) -> list[dict]:
    """The H3 test: same circuit reflected, so any gap is the device.

    Returns one row per register size with both members' signal and drift.
    """
    left, right = pair
    sizes = sorted({n for (name, n) in record["runs"] if name == left})
    rows = []
    for n in sizes:
        a = record["runs"].get((left, n))
        b = record["runs"].get((right, n))
        if a is None or b is None:
            continue
        rows.append(
            {
                "n": n,
                "signal_a": signal(a["ideal"], a["measured"]),
                "signal_b": signal(b["ideal"], b["measured"]),
                "gap": signal(a["ideal"], a["measured"]) - signal(b["ideal"], b["measured"]),
                "drift_a": hamming_drift(a["ideal"], a["measured"]),
                "drift_b": hamming_drift(b["ideal"], b["measured"]),
            }
        )
    return rows


def n_star(record, name: str, threshold: float = 0.10) -> int | None:
    """Smallest register size whose signal has dropped below `threshold`."""
    sizes = sorted(n for (dist, n) in record["runs"] if dist == name)
    for n in sizes:
        run = record["runs"][(name, n)]
        if signal(run["ideal"], run["measured"]) < threshold:
            return n
    return None
