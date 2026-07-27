"""Regression check: does this reimplementation reproduce Chapter 5?

The code in this repository was rebuilt from the text of the memoir, not
inherited from the original scripts. Before trusting any new number, it has to
land on the old ones. This script runs the n = 3 noisy simulation for all three
distributions and compares against the values printed in Chapter 5.

Expect agreement to a couple of thousandths -- the published figures come from a
finite-shot run with an unrecorded seed, so exact equality is not the target.

    python experiments/00_reproduce_memoir.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from grpy import build_circuit, counts_to_probs, statevector_probs, target  # noqa: E402
from grpy.metrics import tvd, wasserstein1  # noqa: E402
from grpy.noise import triangulum_noise_model  # noqa: E402

# Values as printed in Chapter 5, noisy-simulation subsections.
PUBLISHED = {
    "gaussiana": {"tvd": 0.039, "w1": 0.093},
    "lognormal": {"tvd": 0.061, "w1": 0.258},
    "bimodal": {"tvd": 0.054, "w1": 0.061},
}

N = 3
SHOTS = 100_000
SEED = 20260727
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> int:
    model = triangulum_noise_model(0.99, 0.97)
    sim = AerSimulator(noise_model=model, seed_simulator=SEED)

    rows = []
    worst = 0.0
    print(f"n = {N}, {SHOTS} shots, depolarising 1% / 3% (Triangulum spec)\n")
    print(f"{'distribution':<14}{'TVD':>9}{'(memoir)':>11}{'W1':>9}{'(memoir)':>11}")

    for name, ref in PUBLISHED.items():
        p = target(name, N)

        # The circuit must be exact before noise is added.
        exact_err = float(np.abs(statevector_probs(p) - p).max())
        assert exact_err < 1e-12, f"{name}: circuit is not exact ({exact_err:.2e})"

        qc, info = build_circuit(p)
        tqc = transpile(qc, sim, optimization_level=0)
        counts = sim.run(tqc, shots=SHOTS).result().get_counts()
        measured = counts_to_probs(counts, N)

        got = {"tvd": tvd(p, measured), "w1": wasserstein1(p, measured)}
        worst = max(worst, abs(got["tvd"] - ref["tvd"]), abs(got["w1"] - ref["w1"]))

        print(
            f"{name:<14}{got['tvd']:>9.4f}{ref['tvd']:>11.3f}"
            f"{got['w1']:>9.4f}{ref['w1']:>11.3f}"
        )
        rows.append(
            {
                "distribution": name,
                "n": N,
                "shots": SHOTS,
                "measured": got,
                "published": ref,
                "ideal": p.tolist(),
                "simulated": measured.tolist(),
                "gates": info,
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "00_reproduce_memoir.json").write_text(json.dumps(rows, indent=2))

    print(f"\nlargest deviation from the published values: {worst:.4f}")
    if worst > 0.02:
        print(
            "\nThat is larger than finite-shot noise explains. Something in the "
            "reimplementation differs from the original scripts -- investigate "
            "before running anything on hardware."
        )
        return 1
    print("Reimplementation agrees with Chapter 5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
