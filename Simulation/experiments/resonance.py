"""
Experiment: How does the forcing frequency affect the vibration amplitude?
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from models.single_dof import simulate, steady_state_amplitude, steady_state_phase
from parameters import (
    DATA_DIR,
    DEFAULT_PARAMETERS,
    RESONANCE_DAMPING_RATIOS,
    SystemParameters,
)

FloatArray = NDArray[np.float64]

# If the analytical wr is below this fraction of wn, treat it as "no peak"
# (zeta is at or numerically indistinguishable from 1/sqrt(2)).
PEAK_FREQUENCY_TOLERANCE = 1e-3


@dataclass(frozen=True, eq=False)
class ResonanceCurve:
    """Frequency-response results for one damping ratio."""

    zeta: float
    params: SystemParameters           # parameters with this damping ratio applied
    omega: FloatArray                  # forcing frequencies [rad/s]
    amplitude_numerical: FloatArray    # measured steady-state amplitude [m]
    amplitude_analytical: FloatArray   # analytical X(omega) [m]
    phase_numerical: FloatArray        # measured phase lag [rad]
    phase_analytical: FloatArray       # analytical phase lag [rad]
    peak_omega_numerical: float | None       # None if no interior peak in the sweep
    peak_amplitude_numerical: float | None
    peak_omega_analytical: float | None      # wr, None if zeta >= 1/sqrt(2)
    peak_amplitude_analytical: float | None

    @property
    def relative_error(self) -> FloatArray:
        """|numerical - analytical| / analytical amplitude at each frequency."""
        return np.abs(self.amplitude_numerical - self.amplitude_analytical) / self.amplitude_analytical

    @property
    def max_relative_error(self) -> float:
        return float(np.max(self.relative_error))


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
def measure_steady_state(
    params: SystemParameters,
    omega: float,
    *,
    settle_fraction: float = 1e-8,
    n_periods: int = 5,
    samples_per_period: int = 100,
) -> tuple[float, float]:
    """Simulate at one forcing frequency and return (amplitude [m], phase lag [rad]).

    The system starts from rest. The simulation runs for the settling time plus
    n_periods forcing periods, and the steady-state fit uses only the last n_periods.
    """
    t_settle = params.transient_decay_time(settle_fraction)
    if not math.isfinite(t_settle):
        raise ValueError("The system needs some damping (c > 0) for the transient to decay.")

    period = 2.0 * math.pi / omega
    t_end = t_settle + n_periods * period
    run_params = replace(params, omega=omega, x0=0.0, v0=0.0)
    result = simulate(run_params, forced=True, t_end=t_end, dt=period / samples_per_period)

    # Least-squares fit of a cos(wt) + b sin(wt) over the steady-state window
    window = result.t >= t_settle
    t, x = result.t[window], result.x[window]
    design = np.column_stack((np.cos(omega * t), np.sin(omega * t)))
    (a, b), *_ = np.linalg.lstsq(design, x, rcond=None)
    return float(math.hypot(a, b)), float(math.atan2(b, a))


def _refine_peak(omega: FloatArray, amplitude: FloatArray) -> tuple[float, float] | None:
    """Locate the maximum of a sampled curve by fitting a parabola through the top 3 points.

    Returns (omega_peak, amplitude_peak), or None if the maximum is at the edge of the
    sweep (no interior peak).
    """
    i = int(np.argmax(amplitude))
    if i == 0 or i == len(omega) - 1:
        return None
    a2, a1, a0 = np.polyfit(omega[i - 1 : i + 2], amplitude[i - 1 : i + 2], 2)
    if a2 >= 0.0:
        return None
    omega_peak = -a1 / (2.0 * a2)
    return float(omega_peak), float(np.polyval([a2, a1, a0], omega_peak))


def _analytical_peak(params: SystemParameters) -> tuple[float, float] | None:
    """Analytical (wr, X(wr)), or None if the amplitude has no peak for this damping."""
    wr = params.resonant_frequency
    if wr is None or wr < PEAK_FREQUENCY_TOLERANCE * params.natural_frequency:
        return None
    return wr, float(steady_state_amplitude(params, omega=wr))


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def frequency_sweep(params: SystemParameters, omegas: FloatArray) -> ResonanceCurve:
    """Measure the steady-state response at every frequency in `omegas` for one system."""
    amp_num = np.empty(len(omegas))
    phase_num = np.empty(len(omegas))
    for i, w in enumerate(omegas):
        amp_num[i], phase_num[i] = measure_steady_state(params, float(w))

    peak_num = _refine_peak(omegas, amp_num)
    peak_ana = _analytical_peak(params)
    return ResonanceCurve(
        zeta=params.damping_ratio,
        params=params,
        omega=omegas,
        amplitude_numerical=amp_num,
        amplitude_analytical=np.asarray(steady_state_amplitude(params, omega=omegas)),
        phase_numerical=phase_num,
        phase_analytical=np.asarray(steady_state_phase(params, omega=omegas)),
        peak_omega_numerical=None if peak_num is None else peak_num[0],
        peak_amplitude_numerical=None if peak_num is None else peak_num[1],
        peak_omega_analytical=None if peak_ana is None else peak_ana[0],
        peak_amplitude_analytical=None if peak_ana is None else peak_ana[1],
    )


def run_resonance_experiment(
    params: SystemParameters = DEFAULT_PARAMETERS,
    zetas: tuple[float, ...] = RESONANCE_DAMPING_RATIOS,
    omegas: FloatArray | None = None,
    n_points: int = 200,
    save: bool = True,
    verbose: bool = True,
) -> list[ResonanceCurve]:
    """Run the frequency sweep for each damping ratio.

    By default the sweep covers 0.1 wn to 3 wn (the same range as the notebook plots).
    zeta = 0 is not allowed: the amplitude at wn is infinite and the transient never decays.
    """
    if omegas is None:
        wn = params.natural_frequency
        omegas = np.linspace(0.1 * wn, 3.0 * wn, n_points)

    curves = []
    for zeta in zetas:
        if verbose:
            print(f"  sweeping zeta = {zeta:.3f} ({len(omegas)} frequencies)...", flush=True)
        curves.append(frequency_sweep(params.with_damping_ratio(zeta), omegas))

    if save:
        save_curves(curves)
    return curves


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _fmt(value: float | None, digits: int = 6) -> str:
    return "" if value is None else f"{value:.{digits}e}"


def save_curves(curves: list[ResonanceCurve], directory: Path = DATA_DIR) -> None:
    """Write resonance_comparison.csv (full curves) and resonance_peaks.csv (peak summary)."""
    directory.mkdir(parents=True, exist_ok=True)

    comparison_path = directory / "resonance_comparison.csv"
    with open(comparison_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "zeta", "omega_rad_s", "amplitude_numerical_m", "amplitude_analytical_m",
            "relative_error", "phase_numerical_rad", "phase_analytical_rad",
        ])
        for c in curves:
            for i in range(len(c.omega)):
                writer.writerow([
                    f"{c.zeta:.6f}", _fmt(c.omega[i], 8), _fmt(c.amplitude_numerical[i], 10),
                    _fmt(c.amplitude_analytical[i], 10), _fmt(c.relative_error[i]),
                    _fmt(c.phase_numerical[i], 10), _fmt(c.phase_analytical[i], 10),
                ])

    peaks_path = directory / "resonance_peaks.csv"
    with open(peaks_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "zeta", "peak_omega_analytical_rad_s", "peak_omega_numerical_rad_s",
            "peak_amplitude_analytical_m", "peak_amplitude_numerical_m", "max_relative_error",
        ])
        for c in curves:
            writer.writerow([
                f"{c.zeta:.6f}", _fmt(c.peak_omega_analytical, 8), _fmt(c.peak_omega_numerical, 8),
                _fmt(c.peak_amplitude_analytical, 8), _fmt(c.peak_amplitude_numerical, 8),
                _fmt(c.max_relative_error),
            ])

    print(f"  saved {comparison_path}")
    print(f"  saved {peaks_path}")


def print_summary(curves: list[ResonanceCurve]) -> None:
    """Print a comparison of analytical and numerical resonance peaks."""

    def f(value: float | None, width: int, digits: int) -> str:
        return f"{'-':>{width}}" if value is None else f"{value:>{width}.{digits}f}"

    print("\nResonance peaks (analytical vs. numerical)")
    print(f"  {'zeta':>6} {'wr analytic':>12} {'wr numeric':>11} {'Xmax analytic':>14} "
          f"{'Xmax numeric':>13} {'max rel. err':>13}")
    for c in curves:
        print(f"  {c.zeta:>6.3f} {f(c.peak_omega_analytical, 12, 4)} {f(c.peak_omega_numerical, 11, 4)} "
              f"{f(c.peak_amplitude_analytical, 14, 6)} {f(c.peak_amplitude_numerical, 13, 6)} "
              f"{c.max_relative_error:>13.2e}")
    print("  ('-' means no resonance peak: the amplitude decreases from omega = 0)")


if __name__ == "__main__":
    print("Running resonance experiment (this takes a minute or so)...")
    results = run_resonance_experiment()
    print_summary(results)