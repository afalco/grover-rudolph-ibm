"""Build the ancilla-free Grover-Rudolph circuit over {Ry, CX}."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from .angles import gray_flip_positions, physical_angles, walsh_hadamard_angles


def stage_controls_and_target(n: int, j: int) -> tuple[list[int], int]:
    """Qubits used by stage j (1-indexed). Level j lives on qubit n - j."""
    target = n - j
    # control pattern u = z_1 ... z_{j-1}, with z_1 the MSB.
    # bit position p of u (p = 0 is the LSB) corresponds to level j-1-p,
    # i.e. qubit n - (j - 1 - p) = n - j + 1 + p.
    controls = [n - j + 1 + p for p in range(j - 1)]
    return controls, target


def build_circuit(p, *, prune_tau: float = 0.0, measure: bool = True):
    """Transpiled Grover-Rudolph circuit for target distribution `p`.

    Uses only Ry and CX, no ancillas. Returns (circuit, info) where info
    records the logical gate budget and the effect of pruning.
    """
    p = np.asarray(p, dtype=float)
    n = int(np.log2(p.size))
    phis = physical_angles(p)

    qc = QuantumCircuit(n, n if measure else 0)
    n_ry = n_ry_pruned = n_cx = 0
    kept_angles: list[float] = []

    for j in range(1, n + 1):
        controls, target = stage_controls_and_target(n, j)
        m = j - 1
        alpha = walsh_hadamard_angles(phis[j])
        flips = gray_flip_positions(m)

        for i in range(1 << m):
            a = float(alpha[i])
            n_ry += 1
            if abs(a) > prune_tau:
                qc.ry(a, target)
                kept_angles.append(a)
            else:
                n_ry_pruned += 1
            if m > 0:
                qc.cx(controls[flips[i]], target)
                n_cx += 1

    if measure:
        # qubit n-1 holds z_1; Qiskit prints clbit high-index first, so mapping
        # qubit q -> clbit q makes the counts key read as z_1 z_2 ... z_n.
        qc.measure(range(n), range(n))

    info = {
        "n": n,
        "n_ry_logical": n_ry,
        "n_ry_pruned": n_ry_pruned,
        "n_ry_kept": n_ry - n_ry_pruned,
        "n_cx": n_cx,
        "tau": prune_tau,
        "expected_ry": 2 ** n - 1,
        "expected_cx": 2 ** n - 2,
    }
    return qc, info


def statevector_probs(p) -> np.ndarray:
    """Exact output distribution of the unmeasured circuit, indexed like `p`."""
    from qiskit.quantum_info import Statevector

    qc, _ = build_circuit(p, measure=False)
    sv = Statevector.from_instruction(qc)
    probs = np.abs(np.asarray(sv)) ** 2
    # Statevector index is sum_q bit_q * 2**q with qubit 0 the LSB. Qubit n-1
    # holds z_1, so the statevector index already equals k. No permutation.
    return probs
