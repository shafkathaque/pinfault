"""Figures drawn from the study results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import locate, placement
from .grid import ieee118
from .measure import simulate

INK, MUTED, GRID = "#1f1f1f", "#666666", "#e6e6e6"
METHODS = {
    "l1": ("L1 sparse recovery", "#257de0", "o"),
    "one_bus": ("Free-current fit", "#f47230", "s"),
    "checked": ("Resistive fit with self-check", "#6a4ce2", "D"),
    "resistive": ("Resistive fit, no check", "#008a17", "^"),
}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#aaaaaa",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
})


def _line(ax, x, y, name):
    label, color, marker = METHODS[name]
    ax.plot(x, y, color=color, marker=marker, ms=7, lw=2, mec="white", mew=1, label=label,
            clip_on=False)


def tie(_results):
    """One fault, seen by both fits."""
    grid = ieee118()
    pmus = placement.cover(grid)
    r = simulate(grid, 11, 0.0, pmus, 0.005, np.random.default_rng(0))
    free, tied = locate.one_bus(grid, pmus, r)[0], locate.resistive(grid, pmus, r)[0]
    top = np.argsort(free)[:5]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained", sharey=True)
    for ax, misfit, title in ((axes[0], free, "Any fault current allowed"),
                              (axes[1], tied, "Only currents a resistance can draw")):
        colors = ["#257de0" if b == 11 else "#b8bcc4" for b in top]
        ax.bar([f"Bus {b + 1}" for b in top], misfit[top], 0.55, color=colors)
        for i, b in enumerate(top):
            ax.annotate(f"{misfit[b]:,.0f}", (i, misfit[b]), (0, 3),
                        textcoords="offset points", ha="center")
        ax.set(yscale="log", title=title, ylim=(10, max(tied[top].max(), 1e4) * 3))
    axes[0].set_ylabel("Misfit (log scale, lower is better)")
    fig.suptitle("Fault at bus 12: buses 12 and 117 tie until the current is constrained",
                 x=0.01, ha="left", fontsize=12)
    return fig


def accuracy(results):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained", sharey=True)
    rows = [r for r in results["compare"] if not r["unreported_outage"]]
    noise = sorted({r["sigma"] for r in rows})
    for ax, count in zip(axes, (32, 20, 12), strict=True):
        for name in ("l1", "one_bus", "checked"):
            y = [np.mean([r[name] for r in rows if r["pmus"] == count and r["sigma"] == s])
                 for s in noise]
            _line(ax, [f"{100 * s:g} %" for s in noise], y, name)
        ax.set(title=f"{count} PMUs", ylim=(0, 100))
    axes[0].set_ylabel("Faults located exactly (%)")
    axes[1].set_xlabel("Measurement noise")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=3,
               frameon=False)
    return fig


def reactance(results):
    rows = results["reactive"]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    x = [f"{r['reactance']:g}" for r in rows]
    for name in ("one_bus", "resistive", "checked"):
        _line(ax, x, [r[name] for r in rows], name)
    ax.set(ylim=(0, 100), xlabel="Fault reactance (pu, uneven steps)",
           ylabel="Faults located exactly (%)")
    fig.legend(loc="outside upper left", ncols=3, frameon=False)
    return fig


def pmus(results):
    rows = results["placement"]["rows"]
    x = [r["pmus"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.fill_between(x, [r["low"] for r in rows], [r["high"] for r in rows],
                    color="#f47230", alpha=0.18, lw=0, label="Range of 20 random subsets")
    ax.plot(x, [r["coverage"] for r in rows], color="#f47230", marker="s", ms=7, lw=2,
            mec="white", label="Random part of the coverage placement (mean)")
    ax.plot(x, [r["planned"] for r in rows], color="#257de0", marker="o", ms=7, lw=2,
            mec="white", label="Sites chosen for locating faults")
    ax.set(ylim=(0, 100), xticks=x, xlabel="Number of PMUs",
           ylabel="Faults located exactly (%)")
    ax.legend(loc="lower right", frameon=False)
    return fig


FIGURES = {"tie": tie, "accuracy": accuracy, "reactance": reactance, "pmus": pmus}


def save_all(results, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        fig = draw(results)
        fig.savefig(folder / f"{name}.png", dpi=160)
        plt.close(fig)
