"""Check IBM credentials and quota before spending anything. Run this first.

Reads whatever account qiskit-ibm-runtime already has saved -- normally
~/.qiskit/qiskit-ibm.json, written by QiskitRuntimeService.save_account(). You
do not need a .env file if that is already set up.

This script never prints a token. Anything that looks like a credential is
masked before it reaches stdout.

The specific thing it is looking for: IBM Quantum Platform Classic was sunset on
1 July 2025, and the `ibm_quantum` channel went with it. Accounts saved before
that date are on the dead channel and will fail no matter how valid the token
looks. If that is what you have, the fix is a new API key from
https://quantum.cloud.ibm.com and a fresh save_account() on the
`ibm_quantum_platform` channel.

    python experiments/check_ibm_access.py
"""
from __future__ import annotations

import json
import pathlib

ACCOUNT_FILE = pathlib.Path.home() / ".qiskit" / "qiskit-ibm.json"
RETIRED_CHANNELS = {"ibm_quantum"}
SENSITIVE = ("token", "key", "secret", "password", "apikey")


def mask(value) -> str:
    """Never let a credential reach the terminal."""
    if not isinstance(value, str) or not value:
        return "<empty>"
    return f"<{len(value)} chars, ending {value[-4:]}>"


def scrub(config: dict) -> dict:
    out = {}
    for key, value in config.items():
        if any(s in key.lower() for s in SENSITIVE):
            out[key] = mask(value)
        else:
            out[key] = value
    return out


def main() -> int:
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        print("qiskit-ibm-runtime is not installed.  pip install -e '.[ibm]'")
        return 1

    # ------------------------------------------------------- what is saved
    #
    # Read the file ourselves as well as asking the library, because
    # saved_accounts() silently DROPS entries on retired channels. An account
    # file containing nothing but an old `ibm_quantum` entry comes back as an
    # empty dict, which reads as "you never saved anything" when the truth is
    # "what you saved is no longer supported". Those need different fixes.
    print("=== saved accounts ===")
    print(f"file: {ACCOUNT_FILE}")

    on_disk: dict = {}
    if ACCOUNT_FILE.exists():
        try:
            on_disk = json.loads(ACCOUNT_FILE.read_text())
        except json.JSONDecodeError as exc:
            print(f"  file exists but is not valid JSON: {exc}")
    else:
        print("  file does not exist")

    try:
        usable = QiskitRuntimeService.saved_accounts()
    except Exception as exc:  # noqa: BLE001
        print(f"  the library could not parse it: {exc}")
        usable = {}

    retired, ignored = [], []
    for name, config in on_disk.items():
        channel = config.get("channel", "?")
        accepted = name in usable
        if channel in RETIRED_CHANNELS:
            status, note = "RETIRED", "  <-- channel sunset 2025-07-01"
            retired.append(name)
        elif accepted:
            status, note = "ok", ""
        else:
            status, note = "IGNORED", "  <-- present on disk, rejected by the library"
            ignored.append(name)
        print(f"\n  [{name}] channel={channel}  status={status}{note}")
        for key, value in scrub(config).items():
            if key != "channel":
                print(f"      {key}: {value}")

    if not on_disk:
        print("\nNothing saved. Create one with:")
        print("  from qiskit_ibm_runtime import QiskitRuntimeService")
        print("  QiskitRuntimeService.save_account(")
        print("      channel='ibm_quantum_platform', token='...', overwrite=True)")
        return 1

    if retired or ignored:
        print(
            "\n!! "
            + ", ".join(retired + ignored)
            + " cannot be used. IBM Quantum Platform Classic and its `ibm_quantum`\n"
            "   channel were sunset on 1 July 2025; accounts and job history on it\n"
            "   are gone, and a token from that era will not work however valid it\n"
            "   looks. Get a new API key at https://quantum.cloud.ibm.com, then:\n\n"
            "     QiskitRuntimeService.save_account(\n"
            "         channel='ibm_quantum_platform',\n"
            "         token='<new key>',\n"
            "         instance='<CRN from the dashboard>',\n"
            "         overwrite=True)\n"
        )

    if not usable:
        print("No usable account remains. Stopping here.")
        return 1

    # ------------------------------------------------------ does it work
    print("\n=== connecting ===")
    try:
        service = QiskitRuntimeService()
    except Exception as exc:  # noqa: BLE001
        print(f"failed: {exc}")
        return 1
    print(f"ok, channel={service.channel}")

    # ---------------------------------------------------------- the quota
    print("\n=== usage ===")
    try:
        usage = service.usage()
    except Exception as exc:  # noqa: BLE001
        print(f"  not reported by this plan/version ({type(exc).__name__})")
        print("  check https://quantum.cloud.ibm.com for the current balance")
        usage = None

    if usage:
        # Shape seen on the Open Plan (July 2026):
        #   usage_consumed_seconds / usage_limit_seconds / usage_remaining_seconds
        # Older clients returned a "byInstance" list instead, so handle both.
        used = usage.get("usage_consumed_seconds")
        limit = usage.get("usage_limit_seconds")
        left = usage.get("usage_remaining_seconds")
        if used is not None and limit:
            pct = 100.0 * used / limit
            print(f"  {used} s used of {limit} s  ({pct:.1f}%)   {left} s remaining")
            period = usage.get("usage_period") or {}
            if period:
                print(f"  window: {period.get('start_time','?')} -> {period.get('end_time','?')}")
            if usage.get("usage_limit_reached"):
                print("  !! quota exhausted for this window")
            elif left is not None and left < 60:
                print("  !! under a minute left; do not start a sweep")
        elif usage.get("byInstance"):
            for entry in usage["byInstance"]:
                print(f"  {entry.get('instance','?')}: {entry.get('usage',0)}s")
        else:
            print(f"  unrecognised shape: {usage}")

    # ------------------------------------------------------- the hardware
    print("\n=== backends ===")
    try:
        backends = service.backends(operational=True, simulator=False)
    except Exception as exc:  # noqa: BLE001
        print(f"could not list backends: {exc}")
        return 1

    if not backends:
        print("no operational QPUs visible on this instance")
        return 1

    print(f"{'name':<20}{'qubits':>7}{'queued':>8}   processor")
    for backend in backends:
        try:
            queued = backend.status().pending_jobs
        except Exception:  # noqa: BLE001
            queued = "?"
        family = (backend.configuration().processor_type or {}).get("family", "?")
        print(f"{backend.name:<20}{backend.num_qubits:>7}{queued:>8}   {family}")

    least = min(
        backends,
        key=lambda b: getattr(b.status(), "pending_jobs", 10**9),
    )
    print(f"\nleast busy: {least.name}")
    print("\nNext:  python experiments/03_scaling_hardware.py --max-n 7 --dry-run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
