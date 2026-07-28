"""Compare the available QPUs on calibration, not on queue length.

Costs nothing: calibration data is metadata, not execution.

Queue depth is a bad way to choose a device. It is not wait time -- that
depends on the size of the jobs ahead of you and on fair-share scheduling --
and it says nothing about the quality of the data you will get back. Median
two-qubit error does, and on a circuit with a thousand CZ gates it is the
number that decides whether anything survives.

    python experiments/compare_backends.py
    python experiments/compare_backends.py --n 9   # cost the sweep on each
"""
from __future__ import annotations

import argparse
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from grpy import build_circuit, target  # noqa: E402


def gate_errors(backend, gate_names) -> list[float]:
    """Every calibrated error rate for the given gates, across the chip."""
    errors = []
    target_ = backend.target
    for name in gate_names:
        if name not in target_.operation_names:
            continue
        for props in (target_[name] or {}).values():
            if props is not None and props.error is not None:
                errors.append(props.error)
    return errors


def coherence(backend) -> tuple[list[float], list[float]]:
    t1s, t2s = [], []
    for q in range(backend.num_qubits):
        try:
            props = backend.qubit_properties(q)
        except Exception:  # noqa: BLE001
            continue
        if props is None:
            continue
        if getattr(props, "t1", None):
            t1s.append(props.t1 * 1e6)
        if getattr(props, "t2", None):
            t2s.append(props.t2 * 1e6)
    return t1s, t2s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="also transpile this size on each QPU")
    ap.add_argument("--distribution", default="lognormal")
    args = ap.parse_args()

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        print("qiskit-ibm-runtime required.  pip install -e '.[ibm]'")
        return 1

    service = QiskitRuntimeService()
    backends = service.backends(simulator=False)
    if not backends:
        print("no QPUs visible on this instance")
        return 1

    # Nota sobre el percentil 90 en vez del máximo: en estos chips siempre hay
    # parejas marcadas con error 1.0, que son acopladores muertos que el
    # transpilador evita. El máximo por tanto vale 1.0 en todas las máquinas y
    # no informa de nada. El p90 sí describe la cola mala real.
    print(
        f"{'backend':<16}{'cúbits':>7}{'cola':>6}"
        f"{'CZ med.':>10}{'CZ p90':>9}{'muertos':>9}{'1q med.':>10}"
        f"{'lect. med.':>12}{'T1 us':>8}{'T2 us':>8}"
    )
    print("-" * 95)

    rows = []
    for backend in sorted(backends, key=lambda b: b.name):
        try:
            two_q = gate_errors(backend, ("cz", "ecr", "cx"))
            one_q = gate_errors(backend, ("sx", "x"))
            readout = gate_errors(backend, ("measure",))
            t1s, t2s = coherence(backend)
            state = backend.status()
            queued = getattr(state, "pending_jobs", "?")
            msg = str(getattr(state, "status_msg", "") or "?")
            if msg.lower() != "active":
                print(f"{backend.name:<16} FUERA DE SERVICIO: {msg}")
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"{backend.name:<16} no pude leer la calibración: {type(exc).__name__}")
            continue

        # Acopladores muertos: error exactamente 1.0. Se cuentan aparte y se
        # excluyen de los percentiles, o contaminan toda la estadística.
        dead = sum(1 for e in two_q if e >= 0.999)
        live = [e for e in two_q if e < 0.999]
        med2 = statistics.median(live) if live else float("nan")
        p90 = (
            sorted(live)[min(int(0.9 * len(live)), len(live) - 1)] if live else float("nan")
        )
        rows.append((backend.name, med2))
        print(
            f"{backend.name:<16}{backend.num_qubits:>7}{queued:>6}"
            f"{med2:>10.4f}{p90:>9.4f}{dead:>9}"
            f"{(statistics.median(one_q) if one_q else float('nan')):>10.5f}"
            f"{(statistics.median(readout) if readout else float('nan')):>12.4f}"
            f"{(statistics.median(t1s) if t1s else float('nan')):>8.0f}"
            f"{(statistics.median(t2s) if t2s else float('nan')):>8.0f}"
        )

    if rows:
        best = min(rows, key=lambda r: r[1])
        print(f"\nmejor error CZ mediano: {best[0]} ({best[1]:.4f})")
        worst = max(rows, key=lambda r: r[1])
        if worst[1] > 0 and best[1] > 0:
            print(f"peor: {worst[0]} ({worst[1]:.4f}), un factor {worst[1]/best[1]:.2f} más")

    # ------------------------------------------------------- coste del circuito
    if args.n:
        from qiskit import transpile

        print(f"\nTranspilación de {args.distribution} con n={args.n} en cada QPU:")
        p = target(args.distribution, args.n)
        qc, _ = build_circuit(p)
        for backend in sorted(backends, key=lambda b: b.name):
            try:
                tqc = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=7)
            except Exception as exc:  # noqa: BLE001
                print(f"  {backend.name:<16} falló: {type(exc).__name__}")
                continue
            ops = tqc.count_ops()
            two_q = sum(v for k, v in ops.items() if k in {"cz", "ecr", "rzz"})
            print(f"  {backend.name:<16} 2q={two_q:<6} profundidad={tqc.depth()}")
        print(
            "\nEl producto (puertas 2q) x (error CZ mediano) es la estimación rápida\n"
            "de cuánto sobrevive. Menor es mejor."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
