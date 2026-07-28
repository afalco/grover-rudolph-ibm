"""List recent jobs. Run this before resubmitting anything.

When a submission fails with a 500, the client has already retried several
times, and any one of those attempts may have created a job server-side before
the error came back. Resubmitting blind can leave two or three copies of the
same sweep queued, each of which will happily spend quota.

So: inventory first, then act.

    python experiments/list_jobs.py
    python experiments/list_jobs.py --limit 20 --cancel-queued
"""
from __future__ import annotations

import argparse
import sys


def status_name(job) -> str:
    """Normalise the status across client versions.

    Older clients return an enum with a .name; 0.48 returns a plain string.
    Reading `.name` off a string silently yields the default, which is how a
    filter for ERROR jobs can match nothing while the table right above it
    prints ERROR on six rows.
    """
    try:
        value = job.status()
    except Exception:  # noqa: BLE001
        return "?"
    return getattr(value, "name", None) or str(value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument(
        "--cancel-queued",
        action="store_true",
        help="cancelar TODOS los que estén en cola (pide confirmación)",
    )
    args = ap.parse_args()

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        print("qiskit-ibm-runtime no instalado")
        return 1

    service = QiskitRuntimeService()
    try:
        jobs = service.jobs(limit=args.limit, descending=True)
    except Exception as exc:  # noqa: BLE001
        print(f"no pude listar trabajos: {type(exc).__name__}: {exc}")
        print("Mira https://quantum.cloud.ibm.com/jobs directamente.")
        return 1

    if not jobs:
        print("no hay trabajos recientes en esta instancia")
        return 0

    print(f"{'job id':<26}{'estado':<12}{'backend':<16}{'creado':<26}{'uso s':>7}")
    print("-" * 88)
    queued = []
    total_used = 0.0
    for job in jobs:
        status = status_name(job)
        try:
            metrics = job.metrics() or {}
            used = (metrics.get("usage") or {}).get("quantum_seconds", 0) or 0
            created = (metrics.get("timestamps") or {}).get("created", "?")
        except Exception:  # noqa: BLE001
            used, created = 0, "?"
        try:
            backend_name = job.backend().name
        except Exception:  # noqa: BLE001
            backend_name = "?"
        total_used += used
        if status in {"QUEUED", "INITIALIZING", "VALIDATING", "RUNNING"}:
            queued.append(job)
        print(f"{job.job_id():<26}{status:<12}{backend_name:<16}{str(created)[:25]:<26}{used:>7.1f}")

    # Por qué fallaron. Un lote de trabajos ERROR creados con segundos de
    # diferencia es el bucle de reintentos del cliente, y si TODOS fallan igual
    # el problema casi nunca es transitorio: es el payload. El mensaje del
    # servidor lo dice, así que hay que leerlo antes de teorizar.
    failed = [j for j in jobs if status_name(j) == "ERROR"]
    if failed:
        print(f"\n--- motivos de fallo ({len(failed)} trabajos en ERROR) ---")
        seen = set()
        for job in failed:
            try:
                message = str(job.error_message() or "(sin mensaje)")
            except Exception as exc:  # noqa: BLE001
                message = f"(no pude leerlo: {type(exc).__name__})"
            short = message[:400]
            if short in seen:
                continue
            seen.add(short)
            print(f"\n[{job.job_id()}]\n{short}")
        if len(seen) == 1 and len(failed) > 1:
            print(f"\nLos {len(failed)} fallaron por lo mismo. No es transitorio.")

    print(f"\nsegundos de QPU consumidos en estos {len(jobs)} trabajos: {total_used:.1f}")
    if queued:
        print(f"\nEN VUELO ({len(queued)}): " + ", ".join(j.job_id() for j in queued))
        print("Si hay más de uno del mismo barrido, sobran: cancela los repetidos.")
    else:
        # El alcance importa: si el listado se trunca, "ninguno en vuelo" solo
        # habla de la ventana consultada, no de la cuenta. Un trabajo antiguo
        # atascado puede haber quedado fuera y seguir ocupando plaza.
        print(f"\nNinguno en vuelo entre los {len(jobs)} más recientes.")
        if len(jobs) >= args.limit:
            print(
                f"El listado se ha truncado en {args.limit}. Puede haber trabajos\n"
                "más antiguos aún activos: repite con --limit mayor antes de fiarte."
            )
        else:
            print("Es el historial completo: seguro enviar.")

    if args.cancel_queued and queued:
        reply = input(f"\n¿cancelar los {len(queued)} en cola? [y/N] ").strip().lower()
        if reply == "y":
            for job in queued:
                try:
                    job.cancel()
                    print(f"  {job.job_id()} cancelado")
                except Exception as exc:  # noqa: BLE001
                    print(f"  {job.job_id()} NO se pudo cancelar: {type(exc).__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
