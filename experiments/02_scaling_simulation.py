"""Where noise destroys the prepared state, as a function of register size.

This is the simulated half of the scaling study, and it is the dress rehearsal
for the hardware run: it tells you which n are still worth spending Open Plan
minutes on, and which are already indistinguishable from a uniform distribution.

Two noise models are swept side by side, and the gap between them is the point:

  triangulum  flat depolarising 1% / 3% off the SpinQ spec sheet -- the model
              Chapter 5 showed does *not* reproduce real hardware
  ibm         calibrated from a live IBM backend, if one is reachable

The reference line is `uniform`: the TVD between the target and a flat
distribution. Once the measured TVD reaches it, the circuit has stopped
carrying any information about the density and the register size is past the
useful limit.

    python experiments/02_scaling_simulation.py --max-n 9
    python experiments/02_scaling_simulation.py --max-n 9 --calibrated
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from grpy import build_circuit, counts_to_probs, target  # noqa: E402
from grpy.costs import HERON_BASIS, heavy_hex_coupling  # noqa: E402
from grpy.distributions import DENSITIES  # noqa: E402
from grpy.metrics import tvd, wasserstein1_norm  # noqa: E402
from grpy.noise import ibm_noise_model, triangulum_noise_model  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"


def load_calibrated(backend_name: str | None):
    """Fetch a live IBM backend and build a calibrated noise model from it."""
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        print("qiskit-ibm-runtime is not installed; skipping the calibrated model")
        return None, None
    try:
        service = QiskitRuntimeService()
        backend = (
            service.backend(backend_name)
            if backend_name
            else service.least_busy(operational=True, simulator=False)
        )
        print(f"calibrated model from {backend.name}")
        return ibm_noise_model(backend), backend
    except Exception as exc:  # noqa: BLE001 - credentials, network, quota, all the same here
        print(f"could not reach IBM ({exc}); skipping the calibrated model")
        return None, None


def run_one(p, sim, coupling_map, basis_gates, shots, seed) -> np.ndarray:
    n = int(np.log2(p.size))
    qc, _ = build_circuit(p)
    tqc = transpile(
        qc,
        coupling_map=coupling_map,
        basis_gates=basis_gates,
        optimization_level=3,
        seed_transpiler=seed,
    )
    counts = sim.run(tqc, shots=shots).result().get_counts()
    return counts_to_probs(counts, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--max-n", type=int, default=9)
    ap.add_argument("--shots", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=20260727)
    ap.add_argument("--calibrated", action="store_true", help="also use a live IBM backend")
    ap.add_argument("--backend", default=None)
    args = ap.parse_args()

    ns = list(range(args.min_n, args.max_n + 1))
    cmap = heavy_hex_coupling(max(ns))

    models = {"triangulum": triangulum_noise_model(0.99, 0.97)}
    if args.calibrated:
        calibrated, _ = load_calibrated(args.backend)
        if calibrated is not None:
            models["ibm_calibrated"] = calibrated

    rows = []
    for label, model in models.items():
        sim = AerSimulator(noise_model=model, seed_simulator=args.seed)
        print(f"\n=== noise model: {label}   ({args.shots} shots)")
        for name in sorted(DENSITIES):
            print(f"--- {name}")
            print(f"{'n':>3}{'TVD':>10}{'W1_norm':>10}{'TVD_uniform':>14}{'signal':>9}")
            for n in ns:
                p = target(name, n)
                measured = run_one(p, sim, cmap, HERON_BASIS, args.shots, args.seed)
                uniform = np.full(p.size, 1.0 / p.size)

                d = tvd(p, measured)
                d_unif = tvd(p, uniform)
                # 1.0 = perfect, 0.0 = no better than a flat distribution.
                signal = max(0.0, 1.0 - d / d_unif) if d_unif > 0 else float("nan")

                print(f"{n:>3}{d:>10.4f}{wasserstein1_norm(p, measured):>10.4f}"
                      f"{d_unif:>14.4f}{signal:>9.3f}")
                rows.append(
                    {
                        "noise_model": label,
                        "distribution": name,
                        "n": n,
                        "shots": args.shots,
                        "tvd": d,
                        "w1_norm": wasserstein1_norm(p, measured),
                        "tvd_uniform_reference": d_unif,
                        "signal": signal,
                        "measured": measured.tolist(),
                        "ideal": p.tolist(),
                    }
                )

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "02_scaling_simulation.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {path.relative_to(path.parents[2])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
