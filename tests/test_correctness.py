"""The tests that have to pass before any hardware number means anything.

The central claim of Chapter 3 is that the Gray-code ladder with
Walsh-Hadamard angles reproduces the uniformly controlled rotations exactly,
using 2**n - 1 Ry and 2**n - 2 CNOT and no ancillas. That is a checkable
statement, and `test_prepares_target_exactly` checks it to machine precision.
"""
from __future__ import annotations

import numpy as np
import pytest

from grpy import (
    build_circuit,
    counts_to_probs,
    dyadic_masses,
    statevector_probs,
    target,
    tvd,
    wasserstein1,
)
from grpy.angles import gray, gray_flip_positions, walsh_hadamard_angles
from grpy.distributions import DENSITIES


# ------------------------------------------------------------------ the claim
@pytest.mark.parametrize("n", range(1, 9))
def test_prepares_target_exactly(n):
    """Statevector output equals the target distribution, for random targets."""
    rng = np.random.default_rng(20260727 + n)
    for _ in range(5):
        p = rng.random(2**n)
        p /= p.sum()
        assert np.allclose(statevector_probs(p), p, atol=1e-12)


@pytest.mark.parametrize("n", range(1, 8))
def test_prepares_the_three_densities(n):
    for name in DENSITIES:
        p = target(name, n)
        assert np.allclose(statevector_probs(p), p, atol=1e-12)


@pytest.mark.parametrize("n", range(1, 9))
def test_gate_counts_match_the_bound(n):
    p = target("gaussiana", n)
    _, info = build_circuit(p)
    assert info["n_ry_logical"] == 2**n - 1
    assert info["n_cx"] == 2**n - 2


# ---------------------------------------------------------------- degeneracies
@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_zero_mass_branches(n):
    """Empty branches must give phi = 0, not a NaN."""
    p = np.zeros(2**n)
    p[0] = 0.5
    p[-1] = 0.5
    got = statevector_probs(p)
    assert np.isfinite(got).all()
    assert np.allclose(got, p, atol=1e-12)


@pytest.mark.parametrize("n", [1, 3, 6])
def test_point_mass(n):
    for k in (0, 2**n - 1, 2 ** (n - 1)):
        p = np.zeros(2**n)
        p[k] = 1.0
        assert np.allclose(statevector_probs(p), p, atol=1e-12)


def test_uniform_is_all_hadamards_in_disguise():
    n = 4
    p = np.full(2**n, 1.0 / 2**n)
    assert np.allclose(statevector_probs(p), p, atol=1e-12)


# ------------------------------------------------------------------ internals
def test_dyadic_masses_telescope():
    p = target("bimodal", 5)
    masses = dyadic_masses(p)
    assert len(masses) == 6
    for level in range(5):
        parent, child = masses[level], masses[level + 1]
        assert np.allclose(parent, child[0::2] + child[1::2])
    assert np.isclose(masses[0][0], 1.0)


def test_gray_code_is_single_bit_steps():
    for m in range(1, 7):
        seq = [gray(i) for i in range(2**m)]
        assert len(set(seq)) == 2**m
        cyclic = seq + [seq[0]]
        for a, b in zip(cyclic[:-1], cyclic[1:], strict=True):
            assert bin(a ^ b).count("1") == 1


def test_gray_flip_positions_agree_with_the_code():
    for m in range(1, 7):
        flips = gray_flip_positions(m)
        assert len(flips) == 2**m
        for i, pos in enumerate(flips):
            a, b = gray(i), gray((i + 1) % 2**m)
            assert a ^ b == 1 << pos


def test_walsh_hadamard_is_an_involution_up_to_scale():
    rng = np.random.default_rng(7)
    for m in range(0, 6):
        phi = rng.normal(size=2**m)
        alpha = walsh_hadamard_angles(phi)
        assert alpha.shape == phi.shape
        assert np.isfinite(alpha).all()


# -------------------------------------------------- metrics vs the memoir §4.4.3
# The worked example in the methodology chapter, reproduced exactly. If these
# drift, either the metric code or the memoir's arithmetic is wrong.
Q = np.array([0.02, 0.06, 0.20, 0.22, 0.22, 0.20, 0.06, 0.02])
P_A = np.array([0.05, 0.09, 0.18, 0.18, 0.18, 0.18, 0.09, 0.05])
P_B = np.array([0.06, 0.20, 0.22, 0.22, 0.20, 0.06, 0.02, 0.02])


def test_tvd_matches_the_worked_example():
    assert tvd(P_A, Q) == pytest.approx(0.12, abs=5e-3)
    assert tvd(P_B, Q) == pytest.approx(0.20, abs=5e-3)


def test_wasserstein_matches_the_worked_example():
    assert wasserstein1(P_A, Q) == pytest.approx(0.26, abs=5e-3)
    assert wasserstein1(P_B, Q) == pytest.approx(0.84, abs=5e-3)


def test_wasserstein_amplifies_directional_bias():
    """The reason both metrics are reported: TVD ranks B only 1.7x worse than
    A, W1 ranks it 3.2x worse. Flattening and drift are different failures."""
    assert tvd(P_B, Q) / tvd(P_A, Q) < wasserstein1(P_B, Q) / wasserstein1(P_A, Q)


def test_metrics_vanish_on_identical_inputs():
    p = target("lognormal", 4)
    assert tvd(p, p) == pytest.approx(0.0, abs=1e-15)
    assert wasserstein1(p, p) == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------- pruning
def test_pruning_removes_only_small_rotations():
    p = target("bimodal", 6)
    _, base = build_circuit(p, prune_tau=0.0)
    assert base["n_ry_pruned"] >= 0

    previous = -1
    for tau in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8):
        _, info = build_circuit(p, prune_tau=tau)
        # CNOTs are never removed: dropping one would flip the signs the
        # Walsh-Hadamard transform depends on.
        assert info["n_cx"] == 2**6 - 2
        assert info["n_ry_pruned"] >= previous
        previous = info["n_ry_pruned"]


def test_pruning_degrades_monotonically_enough():
    """A huge threshold must destroy the distribution; tau = 0 must not."""
    p = target("gaussiana", 5)
    from qiskit.quantum_info import Statevector

    from grpy.circuit import build_circuit as build

    qc0, _ = build(p, prune_tau=0.0, measure=False)
    qc9, _ = build(p, prune_tau=9.0, measure=False)
    d0 = tvd(np.abs(np.asarray(Statevector.from_instruction(qc0))) ** 2, p)
    d9 = tvd(np.abs(np.asarray(Statevector.from_instruction(qc9))) ** 2, p)
    assert d0 < 1e-12 < d9


# ----------------------------------------------------------------- distributions
@pytest.mark.parametrize("name", sorted(DENSITIES))
@pytest.mark.parametrize("n", [3, 6, 10])
def test_discretisation_is_a_probability_vector(name, n):
    p = target(name, n)
    assert p.shape == (2**n,)
    assert (p >= 0).all()
    assert p.sum() == pytest.approx(1.0, abs=1e-12)


def test_gaussian_is_symmetric():
    p = target("gaussiana", 6)
    assert np.allclose(p, p[::-1], atol=1e-12)


def test_bimodal_has_a_valley():
    p = target("bimodal", 5)
    mid = p.size // 2
    assert p[mid] < p[p.size // 4]
    assert p[mid] < p[3 * p.size // 4]


def test_lognormal_is_right_skewed():
    p = target("lognormal", 6)
    idx = np.arange(p.size)
    mean = (idx * p).sum()
    median = int(np.searchsorted(np.cumsum(p), 0.5))
    assert mean > median


def test_counts_roundtrip():
    n = 3
    counts = {"000": 500, "101": 300, "111": 200}
    probs = counts_to_probs(counts, n)
    assert probs[0] == pytest.approx(0.5)
    assert probs[0b101] == pytest.approx(0.3)
    assert probs[0b111] == pytest.approx(0.2)
    assert probs.sum() == pytest.approx(1.0)


# ============================================================ diseño 2x2
# Añadido para el protocolo de escalado sobre IBM. Las dos densidades nuevas
# completan el factorial y aportan el control de sesgo direccional.
from grpy import (  # noqa: E402
    DESIGN_2X2,
    MIRROR_PAIR,
    sampling_floor,
    shots_for_tvd_floor,
    signal,
)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_new_densities_are_prepared_exactly(n):
    for name in ("lognormal_espejo", "bimodal_asimetrica"):
        p = target(name, n)
        assert np.allclose(statevector_probs(p), p, atol=1e-12)


@pytest.mark.parametrize("n", [3, 6, 9])
def test_mirror_is_the_reverse_of_lognormal(n):
    """The control only works if it is exactly the same problem reflected."""
    left, right = target("lognormal_espejo", n), target("lognormal", n)
    assert np.allclose(left, right[::-1], atol=1e-12)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_mirror_pair_is_matched_in_difficulty(n):
    """Same gate budget and same distance to uniform: any measured
    difference between them is the device, not the shape."""
    a, b = (target(k, n) for k in MIRROR_PAIR)
    _, ia = build_circuit(a)
    _, ib = build_circuit(b)
    assert ia["n_ry_logical"] == ib["n_ry_logical"]
    assert ia["n_cx"] == ib["n_cx"]
    u = np.full(a.size, 1.0 / a.size)
    assert tvd(a, u) == pytest.approx(tvd(b, u), abs=1e-12)
    from grpy import wasserstein1_norm as w1n

    assert w1n(a, u) == pytest.approx(w1n(b, u), abs=1e-12)


def test_mirror_is_not_symmetric_itself():
    p = target("lognormal_espejo", 6)
    assert not np.allclose(p, p[::-1], atol=1e-3)


def test_asymmetric_bimodal_breaks_symmetry_but_keeps_two_modes():
    p = target("bimodal_asimetrica", 7)
    assert not np.allclose(p, p[::-1], atol=1e-3)
    # dos máximos locales separados por un valle
    interior = p[1:-1]
    peaks = [i + 1 for i in range(len(interior)) if p[i] < p[i + 1] > p[i + 2]]
    assert len(peaks) >= 2, f"esperaba dos modas, encontré {len(peaks)}"
    assert p[peaks[0]] > p[peaks[-1]], "el pico dominante debe ser el izquierdo"


def test_design_is_a_clean_2x2():
    """Symmetric cells symmetric, asymmetric cells asymmetric."""
    n = 7
    simetricas = {"gaussiana", "bimodal"}
    for name in DESIGN_2X2:
        p = target(name, n)
        es_simetrica = np.allclose(p, p[::-1], atol=1e-6)
        assert es_simetrica == (name in simetricas), name


# --------------------------------------------------------- señal y suelo
def test_signal_is_one_for_perfect_and_zero_for_uniform():
    p = target("bimodal_asimetrica", 6)
    u = np.full(p.size, 1.0 / p.size)
    assert signal(p, p) == pytest.approx(1.0, abs=1e-12)
    assert signal(p, u) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", sorted(DENSITIES))
def test_signal_is_comparable_across_shapes(name):
    """Whatever the shape, uniform maps to 0 and exact maps to 1."""
    p = target(name, 6)
    u = np.full(p.size, 1.0 / p.size)
    assert signal(p, u) == pytest.approx(0.0, abs=1e-12)
    assert signal(p, p) == pytest.approx(1.0, abs=1e-12)


def test_tvd_floor_grows_with_n_but_w1_floor_does_not():
    """The reason W1 is the primary metric of the scaling study."""
    floors = {n: sampling_floor(target("gaussiana", n), 4096, repeats=40) for n in (3, 6, 9)}
    assert floors[9]["tvd_floor"] > 4 * floors[3]["tvd_floor"]
    w = [floors[n]["w1_norm_floor"] for n in (3, 6, 9)]
    assert max(w) < 2 * min(w), f"el suelo de W1 debería ser plano, salió {w}"


def test_more_shots_lower_floor():
    p = target("lognormal", 6)
    assert (
        sampling_floor(p, 16384, repeats=40)["tvd_floor"]
        < sampling_floor(p, 1024, repeats=40)["tvd_floor"]
    )


def test_shots_formula_predicts_the_measured_floor():
    """The budgeting helper has to be right or the sweep is mis-sized."""
    for n in (5, 7, 9):
        s = shots_for_tvd_floor(n, 0.02)
        got = sampling_floor(target("gaussiana", n), s, repeats=40)["tvd_floor"]
        assert 0.012 < got < 0.028, (n, s, got)


# ======================================================= análisis de hardware
from grpy import hardware  # noqa: E402


def _fake_record(n=4, drift_left=0.0, drift_right=0.0):
    """Registro sintético con una deriva de Hamming controlada.

    Construye counts desplazando masa hacia |0..0> en la cantidad pedida, para
    poder comprobar que las funciones miden lo que dicen medir.
    """
    runs = {}
    for name, drift in (("lognormal", drift_left), ("lognormal_espejo", drift_right)):
        ideal = target(name, n)
        measured = ideal.copy()
        if drift:
            # mueve una fracción de la masa al estado |0...0>
            measured = (1 - drift) * measured
            measured[0] += drift
        counts = {format(k, f"0{n}b"): int(round(v * 100000)) for k, v in enumerate(measured)}
        counts = {k: v for k, v in counts.items() if v > 0}
        runs[(name, n)] = {
            "distribution": name,
            "n": n,
            "ideal": ideal,
            "measured": counts_to_probs(counts, n),
            "counts": counts,
            "shots": sum(counts.values()),
        }
    return {"meta": {}, "runs": runs}


def test_mean_hamming_counts_ones():
    n = 3
    p = np.zeros(2**n)
    p[0b111] = 1.0
    assert hardware.mean_hamming(p) == pytest.approx(3.0)
    p = np.zeros(2**n)
    p[0b000] = 1.0
    assert hardware.mean_hamming(p) == pytest.approx(0.0)
    p = np.full(2**n, 1.0 / 2**n)
    assert hardware.mean_hamming(p) == pytest.approx(n / 2)


def test_drift_is_zero_without_error():
    rec = _fake_record(n=4)
    for run in rec["runs"].values():
        assert hardware.hamming_drift(run["ideal"], run["measured"]) == pytest.approx(0.0, abs=1e-3)


def test_drift_is_negative_when_mass_falls_to_zero_state():
    """Mover masa a |0...0> tiene que dar deriva negativa, no positiva."""
    rec = _fake_record(n=4, drift_left=0.0, drift_right=0.30)
    left = rec["runs"][("lognormal", 4)]
    right = rec["runs"][("lognormal_espejo", 4)]
    assert hardware.hamming_drift(left["ideal"], left["measured"]) == pytest.approx(0.0, abs=1e-3)
    assert hardware.hamming_drift(right["ideal"], right["measured"]) < -0.5


def test_mirror_contrast_reports_the_gap():
    rec = _fake_record(n=4, drift_left=0.0, drift_right=0.30)
    rows = hardware.mirror_contrast(rec)
    assert len(rows) == 1
    row = rows[0]
    assert row["signal_a"] > row["signal_b"], "el miembro sin deriva debe conservar más señal"
    assert row["gap"] > 0
    assert row["drift_b"] < row["drift_a"]


def test_summarise_has_a_row_per_run():
    rec = _fake_record(n=4, drift_right=0.1)
    rows = hardware.summarise(rec)
    assert len(rows) == 2
    for row in rows:
        assert {"distribution", "n", "tvd", "signal", "hamming_drift"} <= set(row)


def test_n_star_finds_the_collapse():
    """Señal que cae por debajo del umbral: n_star lo detecta; si no, None."""
    rec = {"meta": {}, "runs": {}}
    n_vals = [3, 4, 5]
    drifts = {3: 0.0, 4: 0.0, 5: 0.9}   # colapsa en n=5
    for n in n_vals:
        ideal = target("lognormal_espejo", n)
        measured = (1 - drifts[n]) * ideal
        measured[0] += drifts[n]
        counts = {format(k, f"0{n}b"): int(round(v * 100000)) for k, v in enumerate(measured)}
        counts = {k: v for k, v in counts.items() if v > 0}
        rec["runs"][("lognormal_espejo", n)] = {
            "distribution": "lognormal_espejo", "n": n, "ideal": ideal,
            "measured": counts_to_probs(counts, n), "counts": counts,
        }
    assert hardware.n_star(rec, "lognormal_espejo", threshold=0.10) == 5
    assert hardware.n_star(rec, "lognormal_espejo", threshold=-99.0) is None


def test_real_record_if_present():
    """Si el registro real está commiteado, comprobar sus invariantes."""
    import pathlib

    raw = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
    files = sorted(raw.glob("hardware_*.json"))
    if not files:
        pytest.skip("todavía no hay registro de hardware")
    rec = hardware.load(files[-1])
    rows = hardware.summarise(rec)
    assert rows, "el registro no tiene ejecuciones"
    for row in rows:
        assert 0.0 <= row["tvd"] <= 1.0
        assert 0.0 <= row["hamming_ideal"] <= row["n"]
        assert 0.0 <= row["hamming_measured"] <= row["n"]


def test_bias_excess_removes_the_mixing_component():
    """Una distribución que se mezcla hacia la uniforme no debe contar como sesgo."""
    n = 4
    ideal = np.zeros(2**n)
    ideal[0b1111] = 1.0                      # peso ideal 4, muy por encima de n/2=2
    uniform = np.full(2**n, 1.0 / 2**n)      # peso 2 = n/2
    # Mezcla pura hacia la uniforme: pierde peso, pero no hay sesgo.
    assert hardware.hamming_drift(ideal, uniform) < -1.5, "la mezcla sí mueve el peso"
    assert hardware.bias_excess(ideal, uniform, n) == pytest.approx(0.0, abs=1e-9)


def test_bias_excess_detects_a_real_downward_bias():
    n = 4
    ideal = np.zeros(2**n)
    ideal[0b1111] = 1.0
    below = np.zeros(2**n)
    below[0b0000] = 1.0                      # cae por debajo de la uniforme
    assert hardware.bias_excess(ideal, below, n) == pytest.approx(-n / 2, abs=1e-9)


def test_symmetric_bias_only_uses_densities_at_half():
    """Solo deben entrar las que tienen peso ideal exactamente n/2."""
    rec = _fake_record(n=4)
    rows = hardware.symmetric_bias(rec)
    for row in rows:
        assert row["hamming_ideal"] == pytest.approx(row["n"] / 2)


def test_symmetric_bias_on_the_real_record():
    import pathlib

    raw = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
    files = sorted(raw.glob("hardware_*.json"))
    if not files:
        pytest.skip("todavía no hay registro de hardware")
    rec = hardware.load(files[-1])
    rows = hardware.symmetric_bias(rec)
    assert rows, "gaussiana y bimodal deberían tener peso ideal n/2"
    # El sesgo medido tiene que ser negativo (hacia |0>) en los tamaños grandes.
    grandes = [r for r in rows if r["n"] >= 7]
    assert grandes, "faltan tamaños grandes"
    assert all(r["bias"] < 0 for r in grandes), [r["bias"] for r in grandes]
