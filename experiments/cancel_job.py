"""Cancel a queued job, saying out loud what it is doing at each step.

A bare `job.cancel()` can hang on a network call and print nothing at all,
which leaves you unable to tell a slow call from a dead one. Every step here
announces itself before it blocks and flushes immediately, and each one is
capped by a timeout, so silence always has a location.

    python experiments/cancel_job.py <job_id>
    python experiments/cancel_job.py <job_id> --timeout 60

If this still hangs, cancel from https://quantum.cloud.ibm.com/jobs instead.
The dashboard talks to the same API without going through this client, and
the client is the part misbehaving.
"""
from __future__ import annotations

import argparse
import signal
import sys


class StepTimeout(Exception):
    pass


def _alarm(signum, frame):  # noqa: ARG001
    raise StepTimeout()


def step(label: str, fn, timeout: int):
    """Run `fn` with a hard timeout, narrating before and after."""
    print(f"  {label} ...", end="", flush=True)
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(timeout)
    try:
        result = fn()
    except StepTimeout:
        print(f" COLGADO tras {timeout}s")
        return None, False
    except Exception as exc:  # noqa: BLE001
        print(f" error: {type(exc).__name__}: {exc}")
        return None, False
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
    print(" ok")
    return result, True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    ap.add_argument("--timeout", type=int, default=45, help="segundos por paso")
    args = ap.parse_args()

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        print("qiskit-ibm-runtime no instalado")
        return 1

    service, ok = step("conectando al servicio", QiskitRuntimeService, args.timeout)
    if not ok:
        return 1

    job, ok = step(f"abriendo {args.job_id}", lambda: service.job(args.job_id), args.timeout)
    if not ok:
        return 1

    before, ok = step("estado actual", job.status, args.timeout)
    if ok:
        print(f"    -> {getattr(before, 'name', before)}")

    usage, ok = step("uso consumido", lambda: job.metrics().get("usage"), args.timeout)
    if ok:
        print(f"    -> {usage}")
        consumed = (usage or {}).get("quantum_seconds", 0)
        if consumed:
            print(f"    AVISO: ya ha consumido {consumed}s; cancelar no los recupera")

    _, ok = step("cancelando", job.cancel, args.timeout)
    if not ok:
        print(
            "\nNo he podido cancelar desde el cliente.\n"
            "Hazlo desde https://quantum.cloud.ibm.com/jobs (botón Cancel).\n"
            "\n"
            "Y si tampoco se deja: no es grave. Un trabajo en cola consume 0 s,\n"
            "y aunque acabara ejecutándose, dos barridos completos son 224 s de\n"
            "los 598 disponibles. Puedes relanzar sin cancelar."
        )
        return 1

    after, ok = step("estado tras cancelar", job.status, args.timeout)
    if ok:
        print(f"    -> {getattr(after, 'name', after)}")

    print("\nCancelado. Ya puedes relanzar:")
    print("  python experiments/03_scaling_hardware.py --max-n 9 --floor 0.03 --detach")
    return 0


if __name__ == "__main__":
    sys.exit(main())
