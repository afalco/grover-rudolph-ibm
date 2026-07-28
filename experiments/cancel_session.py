"""Cancel a stuck session/batch -- after checking what is inside it.

Cancelling a session cancels every queued job it contains. That is the point,
but it is also the danger: if a job you care about happens to share the
session, it dies too. So this refuses to act until it has listed the members
and confirmed the job you want to protect is not among them.

    python experiments/cancel_session.py <session_id> --protect <job_id>
    python experiments/cancel_session.py <session_id> --protect <job_id> --yes
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument(
        "--protect",
        action="append",
        default=[],
        help="job id que NO debe estar en la sesión; aborta si aparece",
    )
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--yes", action="store_true", help="no preguntar")
    args = ap.parse_args()

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        print("qiskit-ibm-runtime no instalado")
        return 1

    service = QiskitRuntimeService()

    # --------------------------------------------------- qué hay en la sesión
    print(f"inspeccionando la sesión {args.session_id}")
    members = []
    try:
        for job in service.jobs(limit=args.limit, descending=True):
            if str(getattr(job, "session_id", "") or "") == args.session_id:
                try:
                    state = job.status()
                    state = getattr(state, "name", None) or str(state)
                except Exception:  # noqa: BLE001
                    state = "?"
                members.append((job.job_id(), state))
    except Exception as exc:  # noqa: BLE001
        print(f"no pude listar trabajos: {type(exc).__name__}: {exc}")
        return 1

    if not members:
        print(
            f"  ningún trabajo de los {args.limit} más recientes pertenece a esa sesión.\n"
            "  Puede estar más atrás en el historial: sube --limit para verlo."
        )
    for job_id, state in members:
        print(f"  {job_id}  {state}")

    # ------------------------------------------------------ comprobar seguros
    protected = set(args.protect)
    collisions = protected.intersection({job_id for job_id, _ in members})
    if collisions:
        print(
            f"\nABORTO: {', '.join(sorted(collisions))} está en esta sesión.\n"
            "Cancelarla lo mataría también."
        )
        return 1
    if protected:
        print(f"\nlos trabajos protegidos ({', '.join(sorted(protected))}) no están dentro: ok")

    # -------------------------------------------------------------- cancelar
    if not args.yes:
        reply = input(f"\n¿cancelar la sesión {args.session_id}? [y/N] ").strip().lower()
        if reply != "y":
            print("no hago nada")
            return 0

    try:
        from qiskit_ibm_runtime import Session

        session = Session.from_id(session_id=args.session_id, service=service)
        session.cancel()
        print("sesión cancelada")
    except Exception as exc:  # noqa: BLE001
        print(f"no pude cancelarla: {type(exc).__name__}: {exc}")
        print(
            "\nNo es grave: un trabajo en cola consume 0 s. Lo único que pierdes\n"
            "si acabara ejecutándose son ~129 s de cuota en datos peores que los\n"
            "de hoy, porque ese barrido se transpiló sin semilla ni layout\n"
            "compartido."
        )
        return 1

    print("\nComprueba que el trabajo de hoy sigue vivo:")
    for job_id in sorted(protected) or ["<job id de hoy>"]:
        print(f"  python experiments/recover_job.py {job_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
