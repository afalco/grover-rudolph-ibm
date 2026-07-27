"""Circuit cost under a real coupling map.

This is the module that answers the scaling question, and it costs zero quantum
runtime -- everything here runs on a laptop.

The memoir proves the ancilla-free Gray-ladder circuit needs exactly 2**n - 1
Ry and 2**n - 2 CNOT. That count assumes any qubit can talk to any other, which
is true of a three-spin NMR register and false of a heavy-hex superconducting
lattice. The Gray ladder is in fact close to the worst case for heavy-hex: every
stage points CNOTs from *all* control qubits at *one* target, a star pattern on
a degree-3 lattice. The router has to insert SWAPs, and each SWAP is three more
two-qubit gates.

`sweep` measures how far the realised cost drifts from the theoretical bound as
n grows.
"""
from __future__ import annotations

import numpy as np
from qiskit import transpile
from qiskit.transpiler import CouplingMap

from .circuit import build_circuit

# Heron R2 instruction set. `rx` and `rzz` are the optional fractional gates.
HERON_BASIS = ["cz", "rz", "sx", "x", "measure"]
HERON_BASIS_FRACTIONAL = ["cz", "rz", "sx", "x", "rx", "rzz", "measure"]


def heavy_hex_coupling(min_qubits: int) -> CouplingMap:
    """Smallest heavy-hex lattice with at least `min_qubits` qubits.

    A stand-in for a real IBM Target when you are offline or do not want to
    spend an API call. Distances 3, 5, 7, 9 give 19, 65, 137, 241 qubits.

    It reproduces the degree-3 connectivity that drives the routing overhead,
    which is what we are measuring, but it is not a specific IBM device. Use a
    real backend Target for any number that goes in the memoir.
    """
    for distance in range(3, 30, 2):
        cmap = CouplingMap.from_heavy_hex(distance)
        if cmap.size() >= min_qubits:
            return cmap
    raise ValueError(f"no heavy-hex lattice large enough for {min_qubits} qubits")


def two_qubit_count(circuit) -> int:
    ops = circuit.count_ops()
    return sum(v for k, v in ops.items() if k in {"cz", "cx", "ecr", "rzz", "swap"})


def circuit_cost(
    p,
    *,
    coupling_map: CouplingMap | None = None,
    basis_gates: list[str] | None = None,
    optimization_level: int = 3,
    seed: int = 1234,
    prune_tau: float = 0.0,
) -> dict:
    """Logical cost, and realised cost after mapping onto a coupling map."""
    p = np.asarray(p, dtype=float)
    n = int(np.log2(p.size))
    logical, info = build_circuit(p, prune_tau=prune_tau)

    basis_gates = basis_gates or HERON_BASIS
    if coupling_map is None:
        coupling_map = heavy_hex_coupling(n)

    mapped = transpile(
        logical,
        coupling_map=coupling_map,
        basis_gates=basis_gates,
        optimization_level=optimization_level,
        seed_transpiler=seed,
    )

    theory_2q = info["expected_cx"]
    realised_2q = two_qubit_count(mapped)
    return {
        "n": n,
        "tau": prune_tau,
        "ry_logical": info["n_ry_kept"],
        "cx_logical": info["n_cx"],
        "theory_ry": info["expected_ry"],
        "theory_cx": theory_2q,
        "depth_logical": logical.depth(),
        "depth_mapped": mapped.depth(),
        "two_qubit_mapped": realised_2q,
        "routing_overhead": (realised_2q / theory_2q) if theory_2q else float("nan"),
        "ops_mapped": {k: int(v) for k, v in mapped.count_ops().items()},
        "basis_gates": list(basis_gates),
        "optimization_level": optimization_level,
    }


def sweep(
    distribution: str,
    n_values,
    *,
    coupling_map: CouplingMap | None = None,
    basis_gates: list[str] | None = None,
    optimization_level: int = 3,
) -> list[dict]:
    """Cost of one distribution across a range of register sizes."""
    from .distributions import target

    rows = []
    for n in n_values:
        p = target(distribution, n)
        row = circuit_cost(
            p,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            optimization_level=optimization_level,
        )
        row["distribution"] = distribution
        rows.append(row)
    return rows
