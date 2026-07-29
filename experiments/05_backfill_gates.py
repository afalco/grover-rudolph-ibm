"""Reconstruct the two-qubit gate counts for an already-recorded hardware run.

Why this can be done at all: the sweep transpiles with a fixed seed and a
layout shared per register size, so re-running the same transpilation against
the same backend reproduces the same circuits. The gate count is therefore
recoverable even though an older version of recover_job.py failed to store it.

Why it goes in a separate file: `data/raw/` is the experimental record. It is
what the device returned, and nothing computed afterwards belongs in it. The
counts land in `data/processed/` instead, and `grpy.hardware.load` merges them
when present.

    python experiments/05_backfill_gates.py
    python experiments/05_backfill_gates.py --offline   # heavy-hex sintético
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from grpy import build_circuit, hardware, target  # noqa: E402
from grpy.distributions import DENSITIES  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default=None, help="registro crudo; por defecto el más reciente")
    ap.add_argument("--seed", type=int, default=20260728)
    ap.add_argument("--reference", default="lognormal", help="densidad que fija el layout")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument(
        "--offline",
        action="store_true",
        help="usar heavy-hex sintético en vez del Target real (aproximado)",
    )
    args = ap.parse_args()

    from qiskit import transpile

    path = pathlib.Path(args.record) if args.record else hardware.latest(ROOT / "data" / "raw")
    record = json.loads(path.read_text())
    backend_name = record.get("backend", "desconocido")
    sizes = sorted({run["n"] for run in record["runs"]})
    names = sorted({run["distribution"] for run in record["runs"]})
    print(f"registro: {path.name}  backend: {backend_name}  n = {sizes}")

    # ------------------------------------------------------------ el backend
    backend = None
    if not args.offline:
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService

            backend = QiskitRuntimeService().backend(backend_name)
            print(f"transpilando contra el Target real de {backend.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"no pude abrir {backend_name} ({type(exc).__name__}); usa --offline")
            return 1

    kwargs = {}
    if backend is not None:
        kwargs["backend"] = backend
    else:
        from grpy.costs import HERON_BASIS, heavy_hex_coupling

        kwargs["coupling_map"] = heavy_hex_coupling(max(sizes))
        kwargs["basis_gates"] = HERON_BASIS
        print("transpilando contra heavy-hex sintético: los valores son aproximados")

    def two_q(circuit):
        return sum(v for k, v in circuit.count_ops().items() if k in {"cz", "ecr", "rzz"})

    # ---------------------------------------------- layout compartido por n
    layouts = {}
    for n in sizes:
        qc, _ = build_circuit(target(args.reference, n))
        best, best_cost = None, None
        for trial in range(args.trials):
            tqc = transpile(
                qc, optimization_level=3, seed_transpiler=args.seed + trial, **kwargs
            )
            cost = two_q(tqc)
            if best_cost is None or cost < best_cost:
                best, best_cost = tqc, cost
        try:
            layouts[n] = list(best.layout.initial_index_layout(filter_ancillas=True))
        except Exception:  # noqa: BLE001
            layouts[n] = None

    # -------------------------------------------------- recuento por circuito
    counts = {}
    print(f"\n{'densidad':<22}" + "".join(f"{'n='+str(n):>8}" for n in sizes))
    for name in names:
        row = f"{name:<22}"
        for n in sizes:
            qc, _ = build_circuit(target(name, n))
            tqc = transpile(
                qc,
                optimization_level=3,
                seed_transpiler=args.seed,
                initial_layout=layouts.get(n),
                **kwargs,
            )
            counts[f"{name}|{n}"] = {"two_qubit_gates": two_q(tqc), "depth": tqc.depth()}
            row += f"{two_q(tqc):>8}"
        print(row)

    out = ROOT / "data" / "processed" / f"gate_counts_{backend_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "source_record": path.name,
                "backend": backend_name,
                "seed": args.seed,
                "reference": args.reference,
                "offline": args.offline,
                "counts": counts,
            },
            indent=2,
        )
    )
    print(f"\nescrito {out.name}")
    print("Ahora `python experiments/04_figures.py` dibujará el panel de coste.")
    if args.offline:
        print(
            "\nAVISO: valores de heavy-hex sintético. Sirven para la figura, pero\n"
            "los que vayan a la memoria deben salir del Target real."
        )
    if set(names) - set(DENSITIES):
        print(f"aviso: densidades no reconocidas {set(names) - set(DENSITIES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
