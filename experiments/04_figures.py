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


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("regenerating figures:")
    figure_cost()
    figure_signal()
    figure_metrics()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
