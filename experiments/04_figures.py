"""Regenerate every figure from the committed result files.

No figure in this repository is drawn by hand or saved out of a notebook. If a
number changes, the plot changes with it, and `git diff` on data/ shows why.

    python experiments/04_figures.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

sys.path.insert(0, str(ROOT / "src"))


def _load(name: str):
    path = PROCESSED / name
    if not path.exists():
        print(f"  skipping {name} (not generated yet)")
        return None
    return json.loads(path.read_text())


def figure_cost():
    rows = _load("01_scaling_cost.json")
    if not rows:
        return
    names = sorted({r["distribution"] for r in rows})
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), sharey=True)
    axes = [axes] if len(names) == 1 else list(axes)

    for ax, name in zip(axes, names, strict=True):
        sub = sorted((r for r in rows if r["distribution"] == name), key=lambda r: r["n"])
        ns = [r["n"] for r in sub]
        ax.plot(ns, [r["theory_cx"] for r in sub], "k--", marker="o", label=r"teoría $2^n-2$")
        ax.plot(ns, [r["routed_2q"] for r in sub], marker="s", label="enrutado (heavy-hex)")
        ax.plot(ns, [r["optimised_2q"] for r in sub], marker="^", label="enrutado + optimizado")
        ax.set_yscale("log")
        ax.set_xlabel("$n$ (cúbits)")
        ax.set_title(name)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("puertas de dos cúbits")
    axes[0].legend(fontsize=8)
    fig.suptitle("Coste real del circuito de Grover-Rudolph sobre topología heavy-hex")
    fig.tight_layout()
    out = FIGURES / "coste_escalado.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  {out.name}")


def figure_signal():
    rows = _load("02_scaling_simulation.json")
    if not rows:
        return
    models = sorted({r["noise_model"] for r in rows})
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4), sharey=True)
    axes = [axes] if len(models) == 1 else list(axes)

    for ax, model in zip(axes, models, strict=True):
        for name in sorted({r["distribution"] for r in rows}):
            sub = sorted(
                (r for r in rows if r["noise_model"] == model and r["distribution"] == name),
                key=lambda r: r["n"],
            )
            ax.plot([r["n"] for r in sub], [r["signal"] for r in sub], marker="o", label=name)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel("$n$ (cúbits)")
        ax.set_title(f"modelo de ruido: {model}")
        ax.set_ylim(-0.05, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"señal  $1 - \mathrm{TVD}/\mathrm{TVD}_{\mathrm{uniforme}}$")
    axes[0].legend(fontsize=8)
    fig.suptitle("Pérdida de información de la distribución preparada al crecer el registro")
    fig.tight_layout()
    out = FIGURES / "senal_escalado.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  {out.name}")


def figure_metrics():
    rows = _load("02_scaling_simulation.json")
    if not rows:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name in sorted({r["distribution"] for r in rows}):
        sub = sorted(
            (r for r in rows if r["distribution"] == name and r["noise_model"] == "triangulum"),
            key=lambda r: r["n"],
        )
        ns = [r["n"] for r in sub]
        ax1.plot(ns, [r["tvd"] for r in sub], marker="o", label=name)
        ax2.plot(ns, [r["w1_norm"] for r in sub], marker="o", label=name)
    ax1.set_xlabel("$n$ (cúbits)")
    ax1.set_ylabel("TVD")
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("$n$ (cúbits)")
    ax2.set_ylabel("$W_1$ normalizada")
    ax2.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.suptitle("TVD y Wasserstein-1 frente al tamaño del registro")
    fig.tight_layout()
    out = FIGURES / "metricas_escalado.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  {out.name}")




# =====================================================================
# Figuras de hardware. Leen el registro crudo de data/raw/, nunca una
# conexión: la ejecución es un objeto histórico y el fichero es el dato.
# =====================================================================
COLORS = {
    "gaussiana": "#1f77b4",
    "lognormal": "#d62728",
    "lognormal_espejo": "#ff7f0e",
    "bimodal": "#2ca02c",
    "bimodal_asimetrica": "#9467bd",
}


def _hardware_record():
    from grpy import hardware

    try:
        path = hardware.latest(ROOT / "data" / "raw")
    except FileNotFoundError:
        print("  sin registro de hardware todavía")
        return None
    print(f"  usando {path.name}")
    return hardware.load(path)


def figure_mirror():
    """El contraste de H3: mismo circuito reflejado."""
    from grpy import hardware

    rec = _hardware_record()
    if rec is None:
        return
    rows = hardware.mirror_contrast(rec)
    if not rows:
        return
    ns = [r["n"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(ns, [r["signal_a"] for r in rows], marker="o",
             color=COLORS["lognormal"], label="log-normal (cola a la derecha)")
    ax1.plot(ns, [r["signal_b"] for r in rows], marker="s",
             color=COLORS["lognormal_espejo"], label="reflejada (cola a la izquierda)")
    ax1.axhline(0.0, color="k", lw=0.8)
    ax1.set_xlabel("$n$ (cúbits)")
    ax1.set_ylabel("señal conservada")
    ax1.set_title("Par espejo: mismo circuito, geometría invertida")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(ns, [r["drift_a"] for r in rows], marker="o",
             color=COLORS["lognormal"], label="log-normal")
    ax2.plot(ns, [r["drift_b"] for r in rows], marker="s",
             color=COLORS["lognormal_espejo"], label="reflejada")
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xlabel("$n$ (cúbits)")
    ax2.set_ylabel(r"deriva del peso de Hamming")
    ax2.set_title(r"Masa que cae hacia $|0\ldots0\rangle$")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle("Sesgo direccional del dispositivo (H3)")
    fig.tight_layout()
    out = FIGURES / "hw_par_espejo.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  {out.name}")


def figure_shape_vs_cost():
    """H2: a coste idéntico, la forma decide."""
    from grpy import hardware

    rec = _hardware_record()
    if rec is None:
        return
    rows = hardware.summarise(rec)
    names = sorted({r["distribution"] for r in rows})

    # Un panel sin datos debe decirlo, no quedarse en blanco. El registro
    # recuperado con versiones antiguas de recover_job.py no lleva el número
    # de puertas, y sin él este panel no puede dibujarse.
    missing = [r for r in rows if not r.get("two_qubit_gates")]
    if missing:
        print(
            f"  !! {len(missing)} de {len(rows)} ejecuciones sin número de puertas.\n"
            "     El panel de coste no puede dibujarse. Reconstrúyelo con:\n"
            "       python experiments/05_backfill_gates.py"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in names:
        sub = sorted((r for r in rows if r["distribution"] == name), key=lambda r: r["n"])
        ax1.plot([r["n"] for r in sub], [r["signal"] for r in sub],
                 marker="o", color=COLORS.get(name), label=name)
        gates = [r["two_qubit_gates"] for r in sub]
        if all(g for g in gates):
            ax2.plot(gates, [r["signal"] for r in sub],
                     marker="o", color=COLORS.get(name), label=name)
    if missing:
        ax2.text(
            0.5, 0.5,
            "sin número de puertas en el registro\n"
            "ejecuta 05_backfill_gates.py",
            transform=ax2.transAxes, ha="center", va="center",
            fontsize=9, color="crimson",
            bbox={"boxstyle": "round", "fc": "white", "ec": "crimson"},
        )
    for ax, xlabel, title in (
        (ax1, "$n$ (cúbits)", "frente al tamaño del registro"),
        (ax2, "puertas de dos cúbits ejecutadas", "frente al coste real del circuito"),
    ):
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    ax2.set_xscale("log")
    ax1.set_ylabel("señal conservada")
    ax1.legend(fontsize=8)
    fig.suptitle("La forma de la densidad importa a coste de circuito igual (H2)")
    fig.tight_layout()
    out = FIGURES / "hw_forma_vs_coste.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  {out.name}")


def figure_damping():
    """El mecanismo: pérdida proporcional al peso de Hamming ideal."""
    from grpy import hardware

    rec = _hardware_record()
    if rec is None:
        return
    rows = hardware.summarise(rec)
    ns = sorted({r["n"] for r in rows})
    big = [n for n in ns if n >= max(ns) - 2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in sorted({r["distribution"] for r in rows}):
        sub = sorted((r for r in rows if r["distribution"] == name), key=lambda r: r["n"])
        ax1.plot([r["n"] for r in sub], [r["hamming_drift"] for r in sub],
                 marker="o", color=COLORS.get(name), label=name)
    ax1.axhline(0.0, color="k", lw=0.8)
    ax1.set_xlabel("$n$ (cúbits)")
    ax1.set_ylabel("deriva del peso de Hamming")
    ax1.set_title("Todas las densidades pierden excitaciones")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7)

    markers = ["o", "s", "^"]
    for marker, n in zip(markers, big, strict=False):
        sub = [r for r in rows if r["n"] == n]
        x = [r["hamming_ideal"] for r in sub]
        y = [-r["hamming_drift"] for r in sub]
        r_corr, _ = hardware.damping_correlation(rec, n)
        ax2.scatter(x, y, marker=marker, label=f"n={n}  (r={r_corr:+.2f})")
    ax2.set_xlabel("peso de Hamming de la distribución ideal")
    ax2.set_ylabel("excitaciones perdidas")
    ax2.set_title("Cuanto más pesa en unos, más pierde")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle(r"Sesgo hacia $|0\ldots0\rangle$: compatible con amortiguamiento de amplitud")
    fig.tight_layout()
    out = FIGURES / "hw_amortiguamiento.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  {out.name}")


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("regenerating figures:")
    figure_cost()
    figure_signal()
    figure_metrics()
    figure_mirror()
    figure_shape_vs_cost()
    figure_damping()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
