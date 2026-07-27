"""Noise models.

Two very different things live here, and the difference is the point of the
IBM leg of this project:

`triangulum_noise_model` is a *guess*. It takes two fidelity numbers off a
spec sheet and turns them into a uniform depolarising channel. Chapter 5 found
it does not reproduce the SpinQ Triangulum: the hardware showed a directional
bias that white noise cannot produce.

`ibm_noise_model` is *calibrated*. It reads the per-qubit and per-pair error
rates that IBM measures and republishes continuously, including readout error
and T1/T2. If a simulator is ever going to predict hardware, it is this one.
"""
from __future__ import annotations


def triangulum_noise_model(
    fidelity_1q: float = 0.99,
    fidelity_2q: float = 0.97,
    basis_1q: tuple[str, ...] = ("ry", "rx", "rz", "u", "sx", "x"),
    basis_2q: tuple[str, ...] = ("cx", "cz", "ecr"),
):
    """Uniform depolarising model from two gate fidelities.

    Defaults are the SpinQ Triangulum spec figures used in Chapter 4 (99% on
    one-qubit gates, 97% on two-qubit gates). Chapter 5's pruning study instead
    uses 0.85 / 0.99, to make rotation noise dominate and the pruning effect
    visible; pass those explicitly to reproduce it.
    """
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    if not (0.0 < fidelity_1q <= 1.0 and 0.0 < fidelity_2q <= 1.0):
        raise ValueError("fidelities must lie in (0, 1]")

    model = NoiseModel()
    model.add_all_qubit_quantum_error(
        depolarizing_error(1.0 - fidelity_1q, 1), list(basis_1q)
    )
    model.add_all_qubit_quantum_error(
        depolarizing_error(1.0 - fidelity_2q, 2), list(basis_2q)
    )
    return model


def ibm_noise_model(backend):
    """Calibrated noise model built from a live IBM backend's properties."""
    from qiskit_aer.noise import NoiseModel

    return NoiseModel.from_backend(backend)


def describe(model) -> dict:
    """Small summary suitable for dropping into a results JSON."""
    return {
        "basis_gates": sorted(model.basis_gates),
        "noise_instructions": sorted(model.noise_instructions),
        "noise_qubits": sorted(model.noise_qubits),
    }
