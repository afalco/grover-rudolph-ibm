"""Estimate QPU seconds before submitting, and refuse to overspend.

The Open Plan gives 10 minutes of quantum runtime per rolling 28-day window.
That is enough for this project only if nothing is wasted, so every hardware
script in `experiments/` calls `guard()` before it submits anything.

The estimate is deliberately crude and deliberately pessimistic. Billed runtime
depends on scheduling details we cannot see from the client, so treat the number
as an order of magnitude and a tripwire, not a prediction. What matters is that
a script cannot silently submit a job fifty times larger than intended.
"""
from __future__ import annotations

from dataclasses import dataclass

# Rough Heron instruction durations. Sources vary by device and calibration;
# these are conservative round numbers, not measurements.
SX_NS = 40.0
CZ_NS = 90.0
MEASURE_NS = 1_400.0
RESET_NS = 1_000.0

# Per-job fixed cost: compilation, load, and readout pipeline overhead.
JOB_OVERHEAD_S = 3.0

OPEN_PLAN_SECONDS = 10 * 60


@dataclass
class Estimate:
    circuits: int
    shots: int
    seconds: float
    per_circuit_us: float

    def __str__(self) -> str:
        return (
            f"{self.circuits} circuito(s), hasta {self.shots:,} disparos cada uno "
            f"~ {self.seconds:.1f} s de QPU "
            f"({self.per_circuit_us:.1f} us por disparo en el más largo)"
        )


def circuit_duration_us(circuit) -> float:
    """Very rough single-shot duration from the critical path.

    Uses depth rather than gate count, since gates on disjoint qubits run in
    parallel. Assumes the slowest instruction dominates each layer, which
    overestimates -- that is the intended direction of error.
    """
    ops = circuit.count_ops()
    has_2q = any(k in ops for k in ("cz", "cx", "ecr", "rzz"))
    layer_ns = CZ_NS if has_2q else SX_NS
    depth = circuit.depth()
    total_ns = depth * layer_ns + MEASURE_NS + RESET_NS
    return total_ns / 1_000.0


def estimate(circuits, shots) -> Estimate:
    """QPU seconds for a batch of already-transpiled circuits.

    `shots` may be a single number, or one number per circuit. The per-circuit
    form matters once shots are scaled with 2**n: charging every circuit the
    largest shot count overstates the bill by a factor of several.
    """
    if isinstance(circuits, (list, tuple)):
        durations = [circuit_duration_us(c) for c in circuits]
    else:
        durations = [circuit_duration_us(circuits)]

    if isinstance(shots, (list, tuple)):
        if len(shots) != len(durations):
            raise ValueError(f"{len(shots)} shot counts for {len(durations)} circuits")
        per_circuit = list(shots)
    else:
        per_circuit = [int(shots)] * len(durations)

    total_us = sum(d * s for d, s in zip(per_circuit, durations, strict=True))
    seconds = total_us / 1e6 + JOB_OVERHEAD_S
    return Estimate(
        circuits=len(durations),
        shots=max(per_circuit) if per_circuit else 0,
        seconds=seconds,
        per_circuit_us=max(durations) if durations else 0.0,
    )


class BudgetExceeded(RuntimeError):
    pass


def guard(
    circuits,
    shots: int,
    *,
    limit_seconds: float = 120.0,
    interactive: bool = True,
) -> Estimate:
    """Estimate, print, and stop if the job looks too expensive.

    `limit_seconds` defaults to 120 s -- a fifth of the monthly Open Plan
    allowance -- so a single accidental run cannot burn the month. Raise it
    explicitly, per script, when you mean to spend more.
    """
    est = estimate(circuits, shots)
    pct = 100.0 * est.seconds / OPEN_PLAN_SECONDS
    print(f"[budget] {est}")
    print(f"[budget] ~{pct:.1f}% of the 10 min / 28 day Open Plan allowance")

    if est.seconds > limit_seconds:
        raise BudgetExceeded(
            f"estimated {est.seconds:.1f} s exceeds the {limit_seconds:.0f} s limit. "
            "Reduce shots, reduce the number of circuits, or pass a higher "
            "limit_seconds if you really mean to spend this."
        )

    if interactive:
        reply = input("[budget] submit to hardware? [y/N] ").strip().lower()
        if reply != "y":
            raise BudgetExceeded("cancelled at the prompt")
    return est
