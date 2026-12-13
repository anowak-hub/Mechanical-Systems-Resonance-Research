"""
Plots for the natural-frequency experiment (experiments/natural_frequency.py).
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from experiments.natural_frequency import (
    NaturalFrequencyResult,
    NaturalFrequencySweep,
    run_natural_frequency_experiment,
)
from parameters import DEFAULT_PARAMETERS, GRAPHS_DIR

TRACE_WINDOW = 2.0  # seconds of each free-vibration trace to show

# Labels and settings for each sweep
_STYLE = {
    "mass": dict(
        vary="m", other="k", symbol="m", unit="kg", fixed_symbol="k", fixed_unit="N/m",
        axis_label="Mass $m$ (kg)", title_word="Mass",
        filename="mass_vs_natural_frequency.png",
    ),
    "stiffness": dict(
        vary="k", other="m", symbol="k", unit="N/m", fixed_symbol="m", fixed_unit="kg",
        axis_label="Stiffness $k$ (N/m)", title_word="Stiffness",
        filename="stiffness_vs_natural_frequency.png",
    ),
}


def plot_natural_frequency_sweep(
    sweep: NaturalFrequencySweep,
    *,
    save: bool = True,
    show: bool = False,
    filename: str | None = None,
) -> Figure:
    """Plot one sweep: free-vibration traces (left) and frequency vs. parameter (right)."""
    style = _STYLE[sweep.name]
    filename = filename or style["filename"]

    fig, (ax_t, ax_w) = plt.subplots(1, 2, figsize=(13, 5.3))

    # --- Left: displacement traces for every other case ---
    chosen = range(0, len(sweep.values), 2)
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(chosen)))
    for color, i in zip(colors, chosen):
        window = sweep.t[i] <= TRACE_WINDOW
        ax_t.plot(
            sweep.t[i][window], sweep.x[i][window], color=color, lw=1.8,
            label=(rf"${style['symbol']}$ = {sweep.values[i]:.3g} {style['unit']} "
                   rf"($\omega_n$ = {sweep.omega_theoretical[i]:.2f} rad/s)"),
        )
    ax_t.axhline(0.0, color="black", lw=0.8)
    ax_t.set_xlim(0.0, TRACE_WINDOW)
    ax_t.set_xlabel("Time $t$ (s)")
    ax_t.set_ylabel("Displacement $x$ (m)")
    ax_t.set_title("Undamped Free Vibration")
    ax_t.grid(True, alpha=0.3)
    amplitude = max(float(np.max(np.abs(sweep.x[i]))) for i in chosen)
    ax_t.set_ylim(-1.1 * amplitude, 2.3 * amplitude)
    ax_t.legend(fontsize=9, loc="upper right")

    # --- Right: natural frequency vs. swept parameter ---
    # Smooth theoretical curve from the SystemParameters natural_frequency property
    fine = np.geomspace(sweep.values[0], sweep.values[-1], 200)
    omega_curve = [
        replace(
            DEFAULT_PARAMETERS, c=0.0, **{style["vary"]: float(v), style["other"]: sweep.fixed_value}
        ).natural_frequency
        for v in fine
    ]
    ax_w.plot(fine, omega_curve, color="tab:blue", lw=2, label=r"Theory: $\omega_n = \sqrt{k/m}$")
    ax_w.plot(
        sweep.values, sweep.omega_numerical, "o", ms=8, mfc="none", mec="tab:red", mew=1.8,
        ls="none", label="Numerical (zero crossings)",
    )

    label_at_top = sweep.name == "mass"
    ax_w.text(
        0.97, 0.95 if label_at_top else 0.05,
        rf"log-log slope: {sweep.slope_numerical:+.4f} (theory {sweep.slope_theoretical:+.1f})",
        transform=ax_w.transAxes, ha="right", va="top" if label_at_top else "bottom",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
    )
    ax_w.set_xlabel(style["axis_label"])
    ax_w.set_ylabel(r"Natural frequency $\omega_n$ (rad/s)")
    ax_w.set_title(f"Natural Frequency vs. {style['title_word']}")
    ax_w.grid(True, alpha=0.3)
    ax_w.legend(loc="center right")

    fig.suptitle(
        f"Effect of {style['title_word']} on Natural Frequency "
        rf"(${style['fixed_symbol']}$ = {sweep.fixed_value:g} {style['fixed_unit']}, undamped)",
        fontsize=13,
    )
    fig.tight_layout()

    if save:
        GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
        path = GRAPHS_DIR / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"  saved {path}")
    if show:
        plt.show()
    return fig


def plot_natural_frequency_experiment(
    result: NaturalFrequencyResult, *, save: bool = True, show: bool = False
) -> list[Figure]:
    """Plot both the mass sweep and the stiffness sweep."""
    return [
        plot_natural_frequency_sweep(result.mass, save=save, show=False),
        plot_natural_frequency_sweep(result.stiffness, save=save, show=False),
    ]


if __name__ == "__main__":
    print("Running natural-frequency experiment for plotting...")
    experiment = run_natural_frequency_experiment(save=False)
    plot_natural_frequency_experiment(experiment)
    plt.show()