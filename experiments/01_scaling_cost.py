"""How the circuit cost really scales once it has to live on a heavy-hex chip.

This experiment costs zero quantum runtime. Run it first and run it often.

Chapter 3 proves the ancilla-free circuit needs 2**n - 1 Ry and 2**n - 2 CNOT.
That count silently assumes all-to-all connectivity, which is true of a
three-spin NMR register and false of a superconducting lattice. Here we measure
three different numbers and watch them diverge:

  theory    2**n - 2, the bound from the memoir
  routed    two-qubit gates after mapping onto heavy-hex with no optimisation
            (optimization_level=0) -- this is the pure cost of routing
  optimised the same after full optimisation (optimization_level=3)

`routed` is the bad news: the Gray ladder aims CNOTs from every control qubit
at a single target, a star on a degree-3 lattice, so the router inserts SWAPs
and each SWAP is three more two-qubit gates.

`optimised` is the surprise: it can fall *below* theory. Symmetric densities
produce Walsh-Hadamard coefficients that are exactly zero, the transpiler drops
those Ry, and the CNOTs on either side then cancel in pairs. The last column
counts those exact zeros. This matters for the pruning model of Chapter 3: at
tau = 0, a stock transpiler is already doing exact pruning for free, so any
claimed benefit has to be measured against `optimised`, not against `theory`.

    python experiments/01_scaling_cost.py --max-n 10
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from grpy.angles import physical_angles, walsh_hadamard_angles  # noqa: E402
from grpy.costs import circuit_cost, heavy_hex_coupling  # noqa: E402
from grpy.distributions import DENSITIES, target  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"


def angle_profile(p: np.ndarray, n: int, tau: float = 0.05) -> dict:
    """How many ladder angles are exactly zero, and how many are merely small."""
    phis = physical_angles(p)
    total = exact_zero = below_tau = 0
    for j in range(1, n + 1):
        alpha = walsh_hadamard_angles(phis[j])
        total += alpha.size
        exact_zero += int((np.abs(alpha) < 1e-12).sum())
        below_tau += int((np.abs(alpha) <= tau).sum())
    return {
        "angles_total": total,
        "angles_exact_zero": exact_zero,
        "angles_below_tau": below_tau,
        "tau": tau,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--max-n", type=int, default=10)
    ap.add_argument(
        "--distributions", nargs="*", default=sorted(DENSITIES), choices=sorted(DENSITIES)
    )
    args = ap.parse_args()

    ns = list(range(args.min_n, args.max_n + 1))
    cmap = heavy_hex_coupling(max(ns))
    print(f"heavy-hex lattice: {cmap.size()} qubits, {len(cmap.get_edges())//2} couplings\n")

    rows = []
    for name in args.distributions:
        print(f"--- {name}")
        print(
            f"{'n':>3}{'theory':>9}{'routed':>9}{'optim':>9}"
            f"{'route x':>9}{'optim x':>9}{'depth':>8}{'zero angles':>14}"
        )
        for n in ns:
            p = target(name, n)
            routed = circuit_cost(p, coupling_map=cmap, optimization_level=0)
            optim = circuit_cost(p, coupling_map=cmap, optimization_level=3)
            prof = angle_profile(p, n)

            theory = routed["theory_cx"]
            r2, o2 = routed["two_qubit_mapped"], optim["two_qubit_mapped"]
            print(
                f"{n:>3}{theory:>9}{r2:>9}{o2:>9}"
                f"{r2/theory:>9.2f}{o2/theory:>9.2f}{optim['depth_mapped']:>8}"
                f"{prof['angles_exact_zero']:>7}/{prof['angles_total']:<6}"
            )
            rows.append(
                {
                    "distribution": name,
                    "n": n,
                    "theory_cx": theory,
                    "routed_2q": r2,
                    "optimised_2q": o2,
                    "routing_factor": r2 / theory,
                    "optimised_factor": o2 / theory,
                    "depth_routed": routed["depth_mapped"],
                    "depth_optimised": optim["depth_mapped"],
                    "ops_optimised": optim["ops_mapped"],
                    **prof,
                }
            )
        print()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "01_scaling_cost.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"wrote {path.relative_to(path.parents[2])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
