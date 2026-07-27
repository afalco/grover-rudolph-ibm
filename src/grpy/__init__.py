"""Grover-Rudolph amplitude encoding: ancilla-free transpilation and scaling.

Companion code for the TFG "Implementación y evaluación empírica del algoritmo
de preparación de estados Grover-Rudolph", extended from SpinQ Triangulum to
IBM Quantum hardware.
"""

from .angles import dyadic_masses, physical_angles, walsh_hadamard_angles
from .circuit import build_circuit, statevector_probs
from .distributions import DENSITIES, DESIGN_2X2, MIRROR_PAIR, discretise, target
from .metrics import (
    counts_to_probs,
    report,
    sampling_floor,
    shots_for_tvd_floor,
    signal,
    tvd,
    wasserstein1,
    wasserstein1_norm,
)

__version__ = "0.2.0"

__all__ = [
    "dyadic_masses",
    "physical_angles",
    "walsh_hadamard_angles",
    "build_circuit",
    "statevector_probs",
    "discretise",
    "target",
    "DENSITIES",
    "DESIGN_2X2",
    "MIRROR_PAIR",
    "counts_to_probs",
    "report",
    "sampling_floor",
    "shots_for_tvd_floor",
    "signal",
    "tvd",
    "wasserstein1",
    "wasserstein1_norm",
]
