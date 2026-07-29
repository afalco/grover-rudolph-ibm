"""Recover a job that was submitted but whose results were never collected.

The submission and the polling are separate API calls, and the second one can
fail on its own -- a 401 on `job.result()` after a clean submit does not mean
the job is lost. It is queued, it will run, and the quota will be spent whether
or not anyone is listening. So never re-run the sweep to "try again": that
submits a second job and pays twice.

    python experiments/recover_job.py <job_id>
    python experiments/recover_job.py <job_id> --wait

Writes exactly the same data/raw/ record the sweep would have written, so the
figures and analysis downstream cannot tell the difference.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from grpy import counts_to_probs, target  # noqa: E402
from grpy.distributions import DENSITIES  # noqa: E402
from grpy.metrics import sampling_floor, signal, tvd, wasserstein1_norm  # noqa: E402

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def open_job(job_id: str, attempts: int = 3):
    """Fetch the job, retrying: the 401 that loses results is often transient."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    last = None
    for i in range(attempts):
        try:
            # A fresh service each time, so a stale auth token is re-minted.
            return QiskitRuntimeService().job(job_id)
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"  intento {i+1}/{attempts} falló: {type(exc).__name__}")
            if i < attempts - 1:
                time.sleep(5)
    raise SystemExit(
        f"no pude abrir el trabajo {job_id}: {last}\n"
        "Si es un 401, comprueba el token con check_ibm_access.py. El trabajo\n"
        "sigue existiendo: puedes verlo en https://quantum.cloud.ibm.com/jobs"
    )


def report_queue(job) -> None:
    """Whatever IBM will tell us about when this thing is going to run.

    A job can sit in QUEUED while `backend.status().pending_jobs` reads zero.
    That counter is not a promise: Open Plan work is scheduled at the lowest
    priority, so an empty visible queue only means nobody else is *waiting*,
    not that the device is about to pick you up. The metrics below are the
    only honest estimate available from the client.
    """
    try:
        metrics = job.metrics() or {}
    except Exception as exc:  # noqa: BLE001
        print(f"  (sin métricas de cola: {type(exc).__name__})")
        return

    position = metrics.get("position_in_queue")
    if position is not None:
        print(f"  posición en cola: {position}")

    ts = metrics.get("timestamps") or {}
    for key, label in (
        ("created", "creado"),
        ("estimated_start_time", "arranque estimado"),
        ("estimated_completion_time", "fin estimado"),
    ):
        value = metrics.get(key) or ts.get(key)
        if value:
            print(f"  {label}: {value}")

    for key, label in (("usage", "uso"), ("qiskit_version", "versión qiskit")):
        if metrics.get(key):
            print(f"  {label}: {metrics[key]}")

    session_id = getattr(job, "session_id", None)
    if session_id:
        print(f"  sesión/lote: {session_id}")


def labels_from_job(job, names, ns):
    """Recover which circuit is which.

    Preferred route is the circuit names carried in the job inputs, since that
    survives any change of ordering. Falls back to regenerating the same
    deterministic order the sweep used.
    """
    try:
        pubs = job.inputs["pubs"]
        recovered = []
        for pub in pubs:
            circuit = pub[0]
            name = circuit.name
            dist, _, n_str = name.rpartition("_n")
            recovered.append({"distribution": dist, "n": int(n_str)})
        if recovered:
            print(f"  etiquetas leídas de los nombres de circuito ({len(recovered)})")
            return recovered
    except Exception as exc:  # noqa: BLE001
        print(f"  no pude leer los inputs del trabajo ({type(exc).__name__}); reconstruyo")

    recovered = [{"distribution": name, "n": n} for name in names for n in ns]
    print(f"  etiquetas reconstruidas por orden determinista ({len(recovered)})")
    return recovered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    ap.add_argument("--wait", action="store_true", help="poll until it finishes")
    ap.add_argument("--poll", type=int, default=30, help="seconds between polls")
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--max-n", type=int, default=9)
    ap.add_argument("--distributions", nargs="*", default=sorted(DENSITIES))
    ap.add_argument("--seed", type=int, default=20260728, help="semilla usada al enviar")
    ap.add_argument("--reference", default="lognormal", help="densidad para recontar puertas")
    ap.add_argument("--no-recount", action="store_true", help="no rehacer la transpilación")
    args = ap.parse_args()

    ns = list(range(args.min_n, args.max_n + 1))

    print(f"abriendo {args.job_id}")
    job = open_job(args.job_id)

    while True:
        try:
            status = job.status()
        except Exception as exc:  # noqa: BLE001
            print(f"  fallo al consultar estado ({type(exc).__name__}); reintento")
            time.sleep(args.poll)
            job = open_job(args.job_id)
            continue

        status_name = getattr(status, "name", str(status))
        print(f"  estado: {status_name}")
        if status_name in {"QUEUED", "INITIALIZING", "VALIDATING"}:
            report_queue(job)
        if status_name in {"DONE", "COMPLETED"}:
            break
        if status_name in {"ERROR", "CANCELLED", "FAILED"}:
            try:
                print(f"  motivo: {job.error_message()}")
            except Exception:  # noqa: BLE001
                pass
            return 1
        if not args.wait:
            print("\nTodavía no ha terminado. Vuelve luego, o usa --wait para esperar.")
            print(f"  python experiments/recover_job.py {args.job_id} --wait")
            return 0
        time.sleep(args.poll)

    print("\nrecogiendo resultados")
    result = job.result()
    labels = labels_from_job(job, args.distributions, ns)

    backend_name = "desconocido"
    try:
        backend_name = job.backend().name
    except Exception:  # noqa: BLE001
        pass

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = {
        "job_id": args.job_id,
        "backend": backend_name,
        "timestamp_utc": stamp,
        "recovered": True,
        "runs": [],
    }

    # Reconstruir el coste del circuito. La transpilación de la campaña usa
    # semilla fija y layout compartido, así que rehacerla reproduce el mismo
    # circuito. Sin esto el registro pierde el número de puertas, que es el
    # eje contra el que hay que leer los resultados para contrastar H2.
    gate_counts = {}
    if not args.no_recount:
        try:
            from qiskit import transpile

            from grpy import build_circuit

            backend = job.backend()
            for n in ns:
                qc, _ = build_circuit(target(args.reference, n))
                tqc = transpile(
                    qc, backend=backend, optimization_level=3, seed_transpiler=args.seed
                )
                gate_counts[n] = sum(
                    v for k, v in tqc.count_ops().items() if k in {"cz", "ecr", "rzz"}
                )
            print(f"  coste recalculado con semilla {args.seed}: {gate_counts}")
        except Exception as exc:  # noqa: BLE001
            print(f"  no pude recalcular el coste ({type(exc).__name__}); se omite")

    for res, lab in zip(result, labels, strict=False):
        data = res.data
        counts = data.c.get_counts() if hasattr(data, "c") else data.meas.get_counts()
        n = lab["n"]
        p = target(lab["distribution"], n)
        record["runs"].append(
            {
                "distribution": lab["distribution"],
                "n": n,
                "ideal": p.tolist(),
                "counts": counts,
                "shots": int(sum(counts.values())),
                "two_qubit_gates_reference": gate_counts.get(n),
            }
        )

    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"hardware_scaling_{backend_name}_{stamp}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"recuentos crudos en {path.name} -- versiona este fichero\n")

    print(f"{'distribución':<21}{'n':>3}{'shots':>9}{'TVD':>9}{'suelo':>8}{'W1n':>9}{'señal':>8}")
    for run in record["runs"]:
        p = np.asarray(run["ideal"])
        measured = counts_to_probs(run["counts"], run["n"])
        fl = sampling_floor(p, run["shots"], repeats=40)
        print(
            f"{run['distribution']:<21}{run['n']:>3}{run['shots']:>9,}"
            f"{tvd(p, measured):>9.4f}{fl['tvd_floor']:>8.4f}"
            f"{wasserstein1_norm(p, measured):>9.4f}{signal(p, measured):>8.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
