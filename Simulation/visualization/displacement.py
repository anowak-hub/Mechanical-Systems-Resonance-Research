"""
Plotting the displacement and damping behavior.
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from experiments.damping import (
    SETTLING_BAND,
    ForcedDampingCase,
    FreeVibrationCase,
    SettlingSweep,
    run_damping_experiment,
)
from models.single_dof import SimulationResult, simulate, steady_state_response
from parameters import DEFAULT_PARAMETERS, GRAPHS_DIR
from matplotlib.ticker import NullFormatter, ScalarFormatter

# Show every Nth numerical sample as a marker so the analytical line stays visible
MARKER_STRIDE = 50


def _save(fig: Figure, filename: str) -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    path = GRAPHS_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 1: free-vibration comparison
# ---------------------------------------------------------------------------
def plot_free_vibration_comparison(
    cases: list[FreeVibrationCase],
    *,
    t_max: float = 4.0,
    save: bool = True,
    show: bool = False,
    filename: str = "damping_displacement_comparison.png",
) -> Figure:
    """Plot displacement vs. time for each free-vibration case, up to t_max seconds."""
    if not cases:
        raise ValueError("No cases to plot.")

    params = cases[0].params
    band = SETTLING_BAND * abs(params.x0)
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(cases)))

    fig, ax = plt.subplots(figsize=(11, 6))
    zeta_handles = []
    for case, color in zip(cases, colors):
        window = case.t <= t_max
        t = case.t[window]
        (line,) = ax.plot(
            t, case.x_analytical[window], color=color, lw=2,
            label=rf"$\zeta$ = {case.zeta:.3g} ({case.params.regime})",
        )
        zeta_handles.append(line)
        ax.plot(
            t[::MARKER_STRIDE], case.x_numerical[window][::MARKER_STRIDE],
            "o", ms=4.5, mfc="none", mec=color, mew=1.2, ls="none",
        )
        ts = case.settling_time_numerical
        if np.isfinite(ts) and ts <= t_max:
            ax.plot(ts, 0.0, "D", ms=8, color=color, mec="black", zorder=5)

    ax.axhline(band, color="gray", ls="--", lw=1)
    ax.axhline(-band, color="gray", ls="--", lw=1)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlim(0.0, t_max)
    ax.grid(True, alpha=0.3)

    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Displacement $x$ (m)")
    ax.set_title(
        "Free Vibration for Different Damping Ratios\n"
        rf"$m$ = {params.m:g} kg, $k$ = {params.k:g} N/m, "
        rf"$x_0$ = {params.x0:g} m, $v_0$ = {params.v0:g} m/s"
    )

    damping_legend = ax.legend(
        handles=zeta_handles, title="Damping ratio",
        loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0,
    )
    ax.add_artist(damping_legend)
    key_handles = [
        Line2D([0], [0], color="black", lw=2, label="Analytical"),
        Line2D([0], [0], marker="o", color="black", mfc="none", ls="none", label="Numerical (simulation)"),
        Line2D([0], [0], marker="D", color="gray", mec="black", ls="none", label=f"{SETTLING_BAND:.0%} settling time"),
        Line2D([0], [0], color="gray", ls="--", label=f"$\\pm${SETTLING_BAND:.0%} of $x_0$ band"),
    ]
    ax.legend(handles=key_handles, loc="upper left", bbox_to_anchor=(1.01, 0.45), borderaxespad=0.0)

    fig.tight_layout(rect=(0, 0, 0.78, 1))
    if save:
        _save(fig, filename)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: settling time and resonance amplification vs. damping ratio
# ---------------------------------------------------------------------------
def plot_damping_summary(
    settling: SettlingSweep,
    forced_cases: list[ForcedDampingCase],
    *,
    save: bool = True,
    show: bool = False,
    filename: str = "damping_settling_and_amplification.png",
) -> Figure:
    """Left: settling time vs. zeta. Right: resonance amplification vs. zeta (log-log)."""
    fig, (ax_s, ax_a) = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- Left: settling time ---
    ax_s.plot(settling.zeta, settling.settling_time_numerical, color="tab:blue", lw=2,
              label="Numerical (simulation)")
    ax_s.plot(settling.zeta, settling.settling_time_estimate, color="gray", ls="--", lw=1.5,
              label="Envelope estimate (underdamped)")
    best = int(np.argmin(settling.settling_time_numerical))
    ax_s.plot(
        settling.zeta[best], settling.settling_time_numerical[best], "*", ms=16,
        color="gold", mec="black", zorder=5,
        label=rf"Fastest: $\zeta$ = {settling.zeta[best]:.2f}, {settling.settling_time_numerical[best]:.3f} s",
    )
    ax_s.axvline(1.0, color="gray", ls=":", lw=1)
    ax_s.text(1.03, 0.97, "critical damping", transform=ax_s.get_xaxis_transform(),
              rotation=90, va="top", ha="left", color="gray")
    ax_s.set_xlabel(r"Damping ratio $\zeta$")
    ax_s.set_ylabel(f"{settling.band:.0%} settling time (s)")
    ax_s.set_title("Settling Time vs. Damping Ratio")
    ax_s.set_xlim(0.0, settling.zeta[-1])
    ax_s.set_ylim(bottom=0.0)
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(loc="upper right")

    # --- Right: resonance amplification ---
    zetas = np.array([c.zeta for c in forced_cases])
    ax_a.plot(zetas, [c.amplification_analytical for c in forced_cases],
              color="tab:blue", lw=2, label=r"At $\omega_n$ (analytical, $1/2\zeta$)")
    ax_a.plot(zetas, [c.amplification_numerical for c in forced_cases],
              "o", ms=7, mfc="none", mec="tab:blue", mew=1.5, ls="none", label=r"At $\omega_n$ (numerical)")

    with_peak = [c for c in forced_cases if c.peak_amplitude_analytical is not None]
    if with_peak:
        z_pk = [c.zeta for c in with_peak]
        ax_a.plot(z_pk, [c.peak_amplitude_analytical / c.params.static_deflection for c in with_peak],
                  color="tab:red", lw=2, label=r"At peak $\omega_r$ (analytical)")
        ax_a.plot(z_pk, [c.peak_amplitude_numerical / c.params.static_deflection for c in with_peak],
                  "x", ms=8, mew=2, color="tab:red", ls="none", label=r"At peak $\omega_r$ (numerical)")

    ax_a.axhline(1.0, color="gray", ls=":", lw=1.2, label=r"Static deflection ($F_0/k$)")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
    ax_a.xaxis.set_major_formatter(ScalarFormatter())
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel(r"Damping ratio $\zeta$")
    ax_a.set_ylabel(r"Amplification $X/(F_0/k)$")
    ax_a.set_title("Resonance Amplification vs. Damping Ratio")
    ax_a.grid(True, which="both", alpha=0.3)
    ax_a.legend(loc="upper right")

    fig.tight_layout()
    if save:
        _save(fig, filename)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Figure 3: transient vs. steady state
# ---------------------------------------------------------------------------
def plot_transient_and_steady_state(
    result: SimulationResult,
    *,
    decay_fraction: float = 0.01,
    save: bool = True,
    show: bool = False,
    filename: str = "transient_steady_state.png",
) -> Figure:
    """Split a forced simulation into its steady-state and transient parts.

    Top    : simulated x(t) and the analytical steady-state response X cos(wt - phi).
    Bottom : the transient, x(t) minus the steady-state response, which decays at the
             free-vibration decay rate.
    The vertical dotted line marks when the transient envelope has fallen to
    `decay_fraction` of its initial size (params.transient_decay_time).
    """
    if not result.forced:
        raise ValueError("This plot needs a forced simulation.")

    params = result.params
    steady = steady_state_response(result.t, params)
    transient = result.x - steady
    t_decay = params.transient_decay_time(decay_fraction)

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )

    ax_top.plot(result.t, result.x, color="tab:blue", lw=1.8, label="Simulated response $x(t)$")
    ax_top.plot(result.t, steady, color="tab:red", ls="--", lw=1.5,
                label=r"Steady state $X\cos(\omega t - \varphi)$")
    ax_bottom.plot(result.t, transient, color="tab:green", lw=1.8, label=r"Transient $x(t) - x_{ss}(t)$")

    for ax in (ax_top, ax_bottom):
        ax.axhline(0.0, color="black", lw=0.8)
        ax.grid(True, alpha=0.3)
        if np.isfinite(t_decay) and t_decay <= result.t[-1]:
            ax.axvline(t_decay, color="gray", ls=":", lw=1.5,
                       label=f"Transient at {decay_fraction:.0%} (t = {t_decay:.1f} s)")
        ax.legend(loc="upper right")

    ax_top.set_ylabel("Displacement $x$ (m)")
    ax_bottom.set_ylabel("Transient (m)")
    ax_bottom.set_xlabel("Time $t$ (s)")
    ax_bottom.set_xlim(0.0, result.t[-1])
    ax_top.set_title(
        "Forced Response from Rest: Transient and Steady State\n"
        rf"$\omega$ = {params.omega:g} rad/s, $\zeta$ = {params.damping_ratio:.3g}, "
        rf"$F_0$ = {params.F0:g} N"
    )

    fig.tight_layout()
    if save:
        _save(fig, filename)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    print("Running damping experiment for plotting...")
    experiment = run_damping_experiment(save=False)
    plot_free_vibration_comparison(experiment.free_cases)
    plot_damping_summary(experiment.settling, experiment.forced_cases)

    # One forced run from rest at the natural frequency, for the transient/steady-state figure
    rest = replace(DEFAULT_PARAMETERS, x0=0.0, v0=0.0)
    plot_transient_and_steady_state(simulate(rest, forced=True, t_end=10.0))
    plt.show()