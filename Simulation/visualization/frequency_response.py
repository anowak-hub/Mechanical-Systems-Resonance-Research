"""
frequency_response.py
=====================
Plots for the resonance experiment (experiments/resonance.py).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from experiments.resonance import ResonanceCurve
from parameters import DATA_DIR, DEFAULT_PARAMETERS, GRAPHS_DIR

# Show every Nth numerical point as a marker so the analytical line stays visible
MARKER_STRIDE = 6


def plot_frequency_response(
    curves: list[ResonanceCurve],
    *,
    log_y: bool = False,
    save: bool = True,
    show: bool = False,
    filename: str = "resonance_frequency_response.png",
) -> Figure:
    """Plot amplitude and phase response for several damping ratios.

    Parameters
    ----------
    curves   : results from experiments.resonance.run_resonance_experiment.
    log_y    : use a logarithmic amplitude axis.
    save     : write the figure to results/graphs/<filename>.
    show     : open an interactive window.
    """
    if not curves:
        raise ValueError("No curves to plot.")

    params = curves[0].params
    wn = params.natural_frequency
    colors = plt.cm.plasma(np.linspace(0.05, 0.8, len(curves)))

    fig, (ax_amp, ax_phase) = plt.subplots(
        2, 1, figsize=(9, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )

    zeta_handles = []
    for curve, color in zip(curves, colors):
        # --- Amplitude panel ---
        (line,) = ax_amp.plot(
            curve.omega, curve.amplitude_analytical, color=color, lw=2,
            label=rf"$\zeta$ = {curve.zeta:.3g}",
        )
        zeta_handles.append(line)
        ax_amp.plot(
            curve.omega[::MARKER_STRIDE], curve.amplitude_numerical[::MARKER_STRIDE],
            "o", ms=4.5, mfc="none", mec=color, mew=1.2, ls="none",
        )
        if curve.peak_omega_analytical is not None:
            ax_amp.plot(
                curve.peak_omega_analytical, curve.peak_amplitude_analytical,
                "*", ms=14, color=color, mec="black", zorder=5,
            )
        if curve.peak_omega_numerical is not None:
            ax_amp.plot(
                curve.peak_omega_numerical, curve.peak_amplitude_numerical,
                "x", ms=8, mew=2, color="black", zorder=6,
            )

        # --- Phase panel ---
        ax_phase.plot(curve.omega, np.degrees(curve.phase_analytical), color=color, lw=2)
        ax_phase.plot(
            curve.omega[::MARKER_STRIDE], np.degrees(curve.phase_numerical[::MARKER_STRIDE]),
            "o", ms=4.5, mfc="none", mec=color, mew=1.2, ls="none",
        )

    # Reference lines
    for ax in (ax_amp, ax_phase):
        ax.axvline(wn, color="gray", ls="--", lw=1)
        ax.grid(True, alpha=0.3)
    ax_amp.axhline(params.static_deflection, color="gray", ls=":", lw=1)
    ax_phase.axhline(90.0, color="gray", ls=":", lw=1)

    if log_y:
        ax_amp.set_yscale("log")

    # --- Labels and titles ---
    ax_amp.set_ylabel("Steady-state amplitude $X$ (m)")
    ax_amp.set_title(
        "Frequency Response of a Forced, Damped Oscillator\n"
        rf"$m$ = {params.m:g} kg, $k$ = {params.k:g} N/m, $F_0$ = {params.F0:g} N"
    )
    ax_phase.set_xlabel(r"Forcing frequency $\omega$ (rad/s)")
    ax_phase.set_ylabel(r"Phase lag $\varphi$ (degrees)")
    ax_phase.set_yticks([0, 45, 90, 135, 180])
    ax_phase.set_ylim(-5, 185)
    ax_phase.set_xlim(curves[0].omega[0], curves[0].omega[-1])

    # --- Legends: damping ratios, then plot-element key ---
    damping_legend = ax_amp.legend(handles=zeta_handles, title="Damping ratio", loc="upper right")
    ax_amp.add_artist(damping_legend)
    key_handles = [
        Line2D([0], [0], color="black", lw=2, label="Analytical"),
        Line2D([0], [0], marker="o", color="black", mfc="none", ls="none", label="Numerical (simulation)"),
        Line2D([0], [0], marker="*", color="gray", mec="black", ms=12, ls="none",
               label=r"Resonant peak $\omega_r$ (analytical)"),
        Line2D([0], [0], marker="x", color="black", mew=2, ls="none", label="Peak (numerical)"),
        Line2D([0], [0], color="gray", ls="--", label=rf"$\omega_n$ = {wn:.2f} rad/s"),
        Line2D([0], [0], color="gray", ls=":", label=rf"Static deflection $F_0/k$ = {params.static_deflection:.3g} m"),
    ]
    ax_amp.legend(handles=key_handles, loc="center right", fontsize=9)

    fig.tight_layout()

    if save:
        GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
        path = GRAPHS_DIR / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"  saved {path}")
    if show:
        plt.show()
    return fig


def load_resonance_curves(directory: Path = DATA_DIR) -> list[ResonanceCurve]:
    """Rebuild ResonanceCurve objects from the CSVs saved by experiments/resonance.py.

    Lets you replot without rerunning the sweep. Assumes the experiment used the
    default parameters (the plot labels are built from DEFAULT_PARAMETERS).
    """
    comparison_path = directory / "resonance_comparison.csv"
    peaks_path = directory / "resonance_peaks.csv"
    if not comparison_path.exists() or not peaks_path.exists():
        raise FileNotFoundError(
            "Saved results not found. Run the experiment first: python -m experiments.resonance"
        )

    rows_by_zeta: dict[str, list[dict[str, str]]] = {}
    with open(comparison_path, newline="") as f:
        for row in csv.DictReader(f):
            rows_by_zeta.setdefault(row["zeta"], []).append(row)

    with open(peaks_path, newline="") as f:
        peak_rows = {row["zeta"]: row for row in csv.DictReader(f)}

    def optional(text: str) -> float | None:
        return float(text) if text else None  # empty cell means "no peak"

    curves = []
    for key, rows in rows_by_zeta.items():
        def column(name: str) -> np.ndarray:
            return np.array([float(r[name]) for r in rows])

        zeta = float(key)
        peak = peak_rows[key]
        curves.append(
            ResonanceCurve(
                zeta=zeta,
                params=DEFAULT_PARAMETERS.with_damping_ratio(zeta),
                omega=column("omega_rad_s"),
                amplitude_numerical=column("amplitude_numerical_m"),
                amplitude_analytical=column("amplitude_analytical_m"),
                phase_numerical=column("phase_numerical_rad"),
                phase_analytical=column("phase_analytical_rad"),
                peak_omega_numerical=optional(peak["peak_omega_numerical_rad_s"]),
                peak_amplitude_numerical=optional(peak["peak_amplitude_numerical_m"]),
                peak_omega_analytical=optional(peak["peak_omega_analytical_rad_s"]),
                peak_amplitude_analytical=optional(peak["peak_amplitude_analytical_m"]),
            )
        )
    return curves


if __name__ == "__main__":
    plot_frequency_response(load_resonance_curves(), show=True)