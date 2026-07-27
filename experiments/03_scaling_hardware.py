"""The scaling sweep on real IBM hardware. This one spends money.

Read this before running it.

The Open Plan allowance is 10 minutes of quantum runtime per rolling 28-day
window. This script therefore does three things that the simulator scripts do
not: it submits every circuit as a single batched job, it estimates the cost and
asks for confirmation before submitting, and it writes the raw counts to
data/raw/ the instant they arrive. That last point matters more than it looks --
a hardware run is not reproducible. The calibration that produced it is gone
within hours. The counts file *is* the experimental record, so it is committed
to the repository and every figure is regenerated from it.

Pick your n range using 02_scaling_simulation.py first. If the simulation says
the signal is already zero at n = 8, there is no reason to buy n = 9.

    python experiments/03_scaling_hardware.py --max-n 7 --shots 4096
    python experiments/03_scaling_hardware.py --max-n 7 --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

import numpy as np
from qiskit import transpile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from grpy import build_circuit, counts_to_probs, target  # noqa: E402
from grpy.budget import BudgetExceeded, estimate, guard  # noqa: E402
from grpy.costs import heavy_hex_coupling  # noqa: E402
from grpy.distributions import DENSITIES  # noqa: E402
from grpy.metrics import tvd, wasserstein1_norm  # noqa: E402

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def build_all(names, ns, backend, optimization_level: int = 3):
    """Transpile every (distribution, n) pair against the real backend Target."""
    circuits, labels = [], []
    for name in names:
        for n in ns:
            p = target(name, n)
            qc, _ = build_circuit(p)
            qc.name = f"{name}_n{n}"
            tqc = transpile(qc, backend=backend, optimization_level=optimization_level)
            circuits.append(tqc)
            labels.append({"distribution": name, "n": n, "ideal": p.tolist()})
    return circuits, labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--max-n", type=int, default=7)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--backend", default=None, help="default: least busy operational QPU")
    ap.add_argument(
        "--distributions", nargs="*", default=sorted(DENSITIES), choices=sorted(DENSITIES)
    )
    ap.add_argument(
        "--fractional",
        action="store_true",
        help="enable Heron fractional gates (native RX/RZZ)",
    )
    ap.add_argument(
        "--limit-seconds",
        type=float,
        default=120.0,
        help="refuse to submit if the estimate exceeds this",
    )
    ap.add_argument("--dry-run", action="store_true", help="cost the job, submit nothing")
    args = ap.parse_args()

    ns = list(range(args.min_n, args.max_n + 1))

    # ------------------------------------------------------------ dry run path
    if args.dry_run:
        cmap = heavy_hex_coupling(max(ns))
        from grpy.costs import HERON_BASIS

        circuits = []
        for name in args.distributions:
            for n in ns:
                qc, _ = build_circuit(target(name, n))
                circuits.append(
                    transpile(
                        qc,
                        coupling_map=cmap,
                        basis_gates=HERON_BASIS,
                        optimization_level=3,
                        seed_transpiler=1234,
                    )
                )
        est = estimate(circuits, args.shots)
        print(f"[dry-run] {est}")
        print(f"[dry-run] ~{100*est.seconds/600:.1f}% of the monthly Open Plan allowance")
        print("[dry-run] estimated against a synthetic heavy-hex map, not a real backend")
        return 0

    # ------------------------------------------------------------- hardware path
    try:
        from qiskit_ibm_runtime import Batch, QiskitRuntimeService, SamplerV2
    except ImportError:
        print("qiskit-ibm-runtime is required. pip install -e '.[ibm]'")
        return 1

    service = QiskitRuntimeService()
    backend = (
        service.backend(args.backend, use_fractional_gates=args.fractional)
        if args.backend
        else service.least_busy(operational=True, simulator=False)
    )
    print(f"backend: {backend.name} ({backend.num_qubits} qubits)")

    circuits, labels = build_all(args.distributions, ns, backend)
    for tqc, lab in zip(circuits, labels, strict=True):
        two_q = sum(v for k, v in tqc.count_ops().items() if k in {"cz", "ecr", "rzz"})
        print(f"  {lab['distribution']:<11} n={lab['n']}  2q={two_q:<6} depth={tqc.depth()}")

    try:
        guard(circuits, args.shots, limit_seconds=args.limit_seconds)
    except BudgetExceeded as exc:
        print(f"\n[budget] not submitting: {exc}")
        return 1

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with Batch(backend=backend) as batch:
        sampler = SamplerV2(mode=batch)
        job = sampler.run(circuits, shots=args.shots)
        print(f"job id: {job.job_id()}  -- waiting for results")
        result = job.result()

    # Write raw counts before doing anything else with them.
    RAW.mkdir(parents=True, exist_ok=True)
    record = {
        "job_id": job.job_id(),
        "backend": backend.name,
        "timestamp_utc": stamp,
        "shots": args.shots,
        "fractional_gates": args.fractional,
        "runs": [],
    }
    for res, lab, tqc in zip(result, labels, circuits, strict=True):
        counts = res.data.c.get_counts() if hasattr(res.data, "c") else res.data.meas.get_counts()
        record["runs"].append(
            {
                **lab,
                "counts": counts,
                "two_qubit_gates": sum(
                    v for k, v in tqc.count_ops().items() if k in {"cz", "ecr", "rzz"}
                ),
                "depth": tqc.depth(),
            }
        )
    path = RAW / f"hardware_scaling_{backend.name}_{stamp}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nraw counts written to {path.name} -- commit this file")

    print(f"\n{'distribution':<13}{'n':>3}{'TVD':>10}{'W1_norm':>10}{'signal':>9}")
    for run in record["runs"]:
        p = np.asarray(run["ideal"])
        measured = counts_to_probs(run["counts"], run["n"])
        uniform = np.full(p.size, 1.0 / p.size)
        d, d_unif = tvd(p, measured), tvd(p, uniform)
        signal = max(0.0, 1.0 - d / d_unif) if d_unif > 0 else float("nan")
        print(
            f"{run['distribution']:<13}{run['n']:>3}{d:>10.4f}"
            f"{wasserstein1_norm(p, measured):>10.4f}{signal:>9.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
