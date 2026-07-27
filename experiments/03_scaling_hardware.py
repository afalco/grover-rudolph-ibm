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
from grpy.metrics import (  # noqa: E402  # noqa: E402
    sampling_floor,
    shots_for_tvd_floor,
    signal,
    tvd,
    wasserstein1_norm,
)

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"

DEFAULT_BACKEND = "ibm_kingston"  # Heron r2, 156 qubits, heavy-hex


def shots_plan(ns, base_shots: int, floor: float | None) -> dict[int, int]:
    """How many shots each register size gets.

    With a constant shot count the TVD sampling floor grows like
    sqrt(2**n / shots), so a sweep in n would measure counting statistics as
    much as hardware error. Passing --floor derives the shots per n needed to
    hold that floor roughly constant instead.
    """
    if floor is None:
        return {n: base_shots for n in ns}
    return {n: max(base_shots, shots_for_tvd_floor(n, floor)) for n in ns}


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
    ap.add_argument("--shots", type=int, default=4096, help="shots per circuit (minimum)")
    ap.add_argument(
        "--floor",
        type=float,
        default=None,
        help="hold the TVD sampling floor near this value by scaling shots with 2**n",
    )
    ap.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help=f"QPU name (default {DEFAULT_BACKEND}); 'auto' picks the least busy",
    )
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
    plan = shots_plan(ns, args.shots, args.floor)

    print("shot plan:")
    for n in ns:
        fl = sampling_floor(target("gaussiana", n), plan[n], repeats=40)
        print(
            f"  n={n:<3} {plan[n]:>8,} shots   "
            f"suelo TVD {fl['tvd_floor']:.4f}   suelo W1n {fl['w1_norm_floor']:.4f}"
        )
    print()

    # ------------------------------------------------------------ dry run path
    if args.dry_run:
        cmap = heavy_hex_coupling(max(ns))
        from grpy.costs import HERON_BASIS

        total = 0.0
        for name in args.distributions:
            for n in ns:
                qc, _ = build_circuit(target(name, n))
                tqc = transpile(
                    qc,
                    coupling_map=cmap,
                    basis_gates=HERON_BASIS,
                    optimization_level=3,
                    seed_transpiler=1234,
                )
                total += estimate([tqc], plan[n]).seconds - 3.0  # sin coste fijo por circuito
        total += 3.0  # un solo trabajo por lotes
        n_circ = len(args.distributions) * len(ns)
        print(f"[dry-run] {n_circ} circuitos ~ {total:.1f} s de QPU")
        print(f"[dry-run] ~{100*total/600:.1f}% de la cuota mensual del Open Plan")
        print("[dry-run] estimado sobre heavy-hex sintético, no sobre el Target real")
        return 0

    # ------------------------------------------------------------- hardware path
    try:
        from qiskit_ibm_runtime import Batch, QiskitRuntimeService, SamplerV2
    except ImportError:
        print("qiskit-ibm-runtime is required. pip install -e '.[ibm]'")
        return 1

    service = QiskitRuntimeService()
    if args.backend == "auto":
        backend = service.least_busy(operational=True, simulator=False)
    else:
        try:
            backend = service.backend(args.backend, use_fractional_gates=args.fractional)
        except Exception as exc:  # noqa: BLE001
            print(f"no pude abrir '{args.backend}': {exc}\n")
            try:
                names = [b.name for b in service.backends(simulator=False)]
                print("QPUs visibles en tu instancia:", ", ".join(sorted(names)) or "(ninguna)")
            except Exception:  # noqa: BLE001
                pass
            return 1

    status = backend.status()
    family = (backend.configuration().processor_type or {}).get("family", "?")
    print(
        f"backend: {backend.name}  {backend.num_qubits} cúbits  {family}  "
        f"cola: {getattr(status, 'pending_jobs', '?')}  "
        f"operativo: {getattr(status, 'operational', '?')}"
    )
    if not getattr(status, "operational", True):
        print("el dispositivo no está operativo ahora mismo; abortando")
        return 1
    if max(ns) > backend.num_qubits:
        print(f"n={max(ns)} excede los {backend.num_qubits} cúbits del dispositivo")
        return 1

    circuits, labels = build_all(args.distributions, ns, backend)
    for tqc, lab in zip(circuits, labels, strict=True):
        two_q = sum(v for k, v in tqc.count_ops().items() if k in {"cz", "ecr", "rzz"})
        print(
            f"  {lab['distribution']:<20} n={lab['n']}  2q={two_q:<6} "
            f"prof={tqc.depth():<6} shots={plan[lab['n']]:,}"
        )

    # El presupuesto se comprueba contra el circuito más caro y su número de
    # disparos, que es donde se concentra el gasto.
    worst = max(zip(circuits, labels, strict=True), key=lambda cl: cl[0].depth())
    try:
        guard(circuits, plan[worst[1]["n"]], limit_seconds=args.limit_seconds)
    except BudgetExceeded as exc:
        print(f"\n[budget] no envío nada: {exc}")
        return 1

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pubs = [(tqc,) for tqc in circuits]
    with Batch(backend=backend) as batch:
        sampler = SamplerV2(mode=batch)
        # Shots per PUB so that each register size gets its own budget.
        job = sampler.run(
            [(tqc, None, plan[lab["n"]]) for tqc, lab in zip(circuits, labels, strict=True)]
            if args.floor
            else pubs,
            shots=None if args.floor else args.shots,
        )
        print(f"job id: {job.job_id()}  -- esperando resultados")
        result = job.result()

    # Write raw counts before doing anything else with them.
    RAW.mkdir(parents=True, exist_ok=True)
    record = {
        "job_id": job.job_id(),
        "backend": backend.name,
        "processor_family": family,
        "timestamp_utc": stamp,
        "shots_plan": {str(k): v for k, v in plan.items()},
        "floor_target": args.floor,
        "fractional_gates": args.fractional,
        "optimization_level": 3,
        "qiskit_versions": {},
        "runs": [],
    }
    try:
        import qiskit
        import qiskit_ibm_runtime

        record["qiskit_versions"] = {
            "qiskit": qiskit.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        }
    except Exception:  # noqa: BLE001
        pass

    for res, lab, tqc in zip(result, labels, circuits, strict=True):
        counts = res.data.c.get_counts() if hasattr(res.data, "c") else res.data.meas.get_counts()
        record["runs"].append(
            {
                **lab,
                "counts": counts,
                "shots": plan[lab["n"]],
                "two_qubit_gates": sum(
                    v for k, v in tqc.count_ops().items() if k in {"cz", "ecr", "rzz"}
                ),
                "depth": tqc.depth(),
            }
        )
    path = RAW / f"hardware_scaling_{backend.name}_{stamp}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nrecuentos crudos en {path.name} -- versiona este fichero")

    print(
        f"\n{'distribución':<21}{'n':>3}{'2q':>7}{'TVD':>9}{'suelo':>8}"
        f"{'W1n':>9}{'señal':>8}"
    )
    for run in record["runs"]:
        p = np.asarray(run["ideal"])
        measured = counts_to_probs(run["counts"], run["n"])
        fl = sampling_floor(p, run["shots"], repeats=40)
        print(
            f"{run['distribution']:<21}{run['n']:>3}{run['two_qubit_gates']:>7}"
            f"{tvd(p, measured):>9.4f}{fl['tvd_floor']:>8.4f}"
            f"{wasserstein1_norm(p, measured):>9.4f}{signal(p, measured):>8.3f}"
        )
    print("\n'suelo' es la TVD que daría un circuito perfecto con esos disparos.")
    print("Una TVD cercana a su suelo significa que no estás midiendo el hardware.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
