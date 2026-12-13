"""
Experiment: How does damping affect vibration amplitude and decay?
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from experiments.resonance import measure_steady_state
from models.single_dof import free_vibration_analytical, simulate, steady_state_amplitude
from parameters import DAMPING_RATIO_CASES, DATA_DIR, DEFAULT_PARAMETERS, SystemParameters

FloatArray = NDArray[np.float64]

# Damping ratios for the forced-resonance comparison (zeta = 0 excluded: infinite amplitude at wn)
FORCED_DAMPING_RATIOS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

# Damping ratios for the settling-time sweep: 0.05, 0.10, ..., 3.00
SETTLING_SWEEP_ZETAS = tuple(round(0.05 * i, 10) for i in range(1, 61))

SETTLING_BAND = 0.02          # settled when |x| stays within 2% of |x0|
PEAK_AMPLITUDE_FLOOR = 1e-4   # ignore peaks below this fraction of |x0| (solver noise level)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class FreeVibrationCase:
    """Free-vibration results for one damping ratio."""

    zeta: float
    params: SystemParameters
    t: FloatArray
    x_numerical: FloatArray
    x_analytical: FloatArray
    max_error: float                           # max |numerical - analytical| [m]
    decay_rate_numerical: float | None         # from peak fit [1/s]; None if not underdamped
    decay_rate_analytical: float               # zeta wn (or the slowest root if zeta >= 1) [1/s]
    log_decrement_numerical: float | None
    log_decrement_analytical: float | None
    settling_time_numerical: float             # [s]; inf if it never settles within t_end
    settling_time_estimate: float | None       # envelope estimate (0 < zeta < 1 only) [s]


@dataclass(frozen=True, eq=False)
class SettlingSweep:
    """Settling time as a function of damping ratio."""

    zeta: FloatArray
    settling_time_numerical: FloatArray        # [s]
    settling_time_estimate: FloatArray         # [s]; NaN where no estimate exists (zeta >= 1)
    band: float


@dataclass(frozen=True, eq=False)
class ForcedDampingCase:
    """Steady-state resonance amplitudes for one damping ratio."""

    zeta: float
    params: SystemParameters
    amplitude_at_wn_numerical: float           # [m]
    amplitude_at_wn_analytical: float          # [m]
    amplification_numerical: float             # X(wn) / (F0/k)
    amplification_analytical: float            # equals 1/(2 zeta)
    peak_omega_analytical: float | None        # wr [rad/s]
    peak_amplitude_numerical: float | None     # measured at wr [m]
    peak_amplitude_analytical: float | None    # [m]


@dataclass(frozen=True, eq=False)
class DampingExperimentResult:
    free_cases: list[FreeVibrationCase]
    settling: SettlingSweep
    forced_cases: list[ForcedDampingCase]


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def log_decrement(zeta: float) -> float:
    """Logarithmic decrement delta = 2 pi zeta / sqrt(1 - zeta^2) for 0 <= zeta < 1.

    The envelope shrinks by a factor e^(-delta) every damped period.
    """
    return 2.0 * math.pi * zeta / math.sqrt(1.0 - zeta**2)


def settling_time(t: FloatArray, x: FloatArray, reference: float, band: float = SETTLING_BAND) -> float:
    """Last time |x| is outside +/- band * |reference|; inf if still outside at the final sample."""
    outside = np.nonzero(np.abs(x) > band * abs(reference))[0]
    if outside.size == 0:
        return 0.0
    last = int(outside[-1])
    return math.inf if last == len(t) - 1 else float(t[last])


def settling_time_estimate(params: SystemParameters, band: float = SETTLING_BAND) -> float | None:
    """Envelope estimate of the settling time for 0 < zeta < 1; None otherwise.

    Time for the envelope A e^(-sigma t) to fall to band * |x0|. Because the actual
    displacement stays inside the envelope, this is an upper-bound style estimate.
    """
    zeta = params.damping_ratio
    if not 0.0 < zeta < 1.0:
        return None
    wd = params.damped_frequency
    sigma = params.decay_rate
    amplitude = math.sqrt(params.x0**2 + ((params.v0 + sigma * params.x0) / wd) ** 2)
    return math.log(amplitude / (band * abs(params.x0))) / sigma


def _decay_from_peaks(t: FloatArray, x: FloatArray, x0: float) -> tuple[float, float] | None:
    """Fit the decay of successive positive displacement peaks.

    Returns (decay rate [1/s], log decrement) or None if there are too few peaks.
    A straight-line fit of ln(peak) vs. peak time has slope -sigma.
    """
    peaks, _ = find_peaks(x)
    peaks = peaks[x[peaks] > PEAK_AMPLITUDE_FLOOR * abs(x0)]
    if len(peaks) < 3:
        return None
    t_peaks, x_peaks = t[peaks], x[peaks]
    slope, _ = np.polyfit(t_peaks, np.log(x_peaks), 1)
    decay_rate = -float(slope)
    return decay_rate, decay_rate * float(np.mean(np.diff(t_peaks)))


# ---------------------------------------------------------------------------
# Part 1: free-vibration decay
# ---------------------------------------------------------------------------
def run_free_vibration_case(params: SystemParameters) -> FreeVibrationCase:
    """Simulate free vibration and extract decay metrics (params.x0 must be nonzero)."""
    if params.x0 == 0.0:
        raise ValueError("Free-vibration decay metrics need a nonzero initial displacement x0.")

    result = simulate(params, forced=False)
    x_exact = free_vibration_analytical(result.t, params)
    zeta = params.damping_ratio

    decay = _decay_from_peaks(result.t, result.x, params.x0) if zeta < 1.0 else None
    return FreeVibrationCase(
        zeta=zeta,
        params=params,
        t=result.t,
        x_numerical=result.x,
        x_analytical=x_exact,
        max_error=float(np.max(np.abs(result.x - x_exact))),
        decay_rate_numerical=None if decay is None else decay[0],
        decay_rate_analytical=params.decay_rate,
        log_decrement_numerical=None if decay is None else decay[1],
        log_decrement_analytical=log_decrement(zeta) if zeta < 1.0 else None,
        settling_time_numerical=settling_time(result.t, result.x, params.x0),
        settling_time_estimate=settling_time_estimate(params),
    )


# ---------------------------------------------------------------------------
# Part 2: settling time vs. damping ratio
# ---------------------------------------------------------------------------
def run_settling_sweep(
    params: SystemParameters = DEFAULT_PARAMETERS,
    zetas: tuple[float, ...] = SETTLING_SWEEP_ZETAS,
    t_end: float = 15.0,
    dt: float = 0.005,
) -> SettlingSweep:
    """Measure the settling time from simulations over a range of damping ratios."""
    numerical = np.empty(len(zetas))
    estimate = np.full(len(zetas), np.nan)
    for i, zeta in enumerate(zetas):
        p = params.with_damping_ratio(zeta)
        result = simulate(p, forced=False, t_end=t_end, dt=dt)
        numerical[i] = settling_time(result.t, result.x, p.x0)
        est = settling_time_estimate(p)
        if est is not None:
            estimate[i] = est
    return SettlingSweep(
        zeta=np.array(zetas), settling_time_numerical=numerical,
        settling_time_estimate=estimate, band=SETTLING_BAND,
    )


# ---------------------------------------------------------------------------
# Part 3: forced resonance amplitude vs. damping
# ---------------------------------------------------------------------------
def run_forced_case(params: SystemParameters) -> ForcedDampingCase:
    """Measure steady-state amplitude at wn and at the resonant frequency wr."""
    wn = params.natural_frequency
    amp_wn_num, _ = measure_steady_state(params, wn)
    amp_wn_ana = float(steady_state_amplitude(params, omega=wn))

    wr = params.resonant_frequency
    peak_num = peak_ana = None
    if wr is not None:
        peak_num, _ = measure_steady_state(params, wr)
        peak_ana = float(steady_state_amplitude(params, omega=wr))

    return ForcedDampingCase(
        zeta=params.damping_ratio,
        params=params,
        amplitude_at_wn_numerical=amp_wn_num,
        amplitude_at_wn_analytical=amp_wn_ana,
        amplification_numerical=amp_wn_num / params.static_deflection,
        amplification_analytical=amp_wn_ana / params.static_deflection,
        peak_omega_analytical=wr,
        peak_amplitude_numerical=peak_num,
        peak_amplitude_analytical=peak_ana,
    )


# ---------------------------------------------------------------------------
# Full experiment
# ---------------------------------------------------------------------------
def run_damping_experiment(
    params: SystemParameters = DEFAULT_PARAMETERS,
    free_zetas: tuple[float, ...] = DAMPING_RATIO_CASES,
    forced_zetas: tuple[float, ...] = FORCED_DAMPING_RATIOS,
    save: bool = True,
    verbose: bool = True,
) -> DampingExperimentResult:
    """Run all three parts of the damping experiment."""
    if verbose:
        print("  part 1: free-vibration decay...", flush=True)
    free_cases = [run_free_vibration_case(params.with_damping_ratio(z)) for z in free_zetas]

    if verbose:
        print("  part 2: settling time vs. damping ratio...", flush=True)
    settling = run_settling_sweep(params)

    if verbose:
        print("  part 3: forced resonance amplitude vs. damping...", flush=True)
    forced_cases = [run_forced_case(params.with_damping_ratio(z)) for z in forced_zetas]

    result = DampingExperimentResult(free_cases, settling, forced_cases)
    if save:
        save_results(result)
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _fmt(value: float | None, digits: int = 6) -> str:
    """CSV cell: empty for None, otherwise scientific notation."""
    return "" if value is None else f"{value:.{digits}e}"


def save_results(result: DampingExperimentResult, directory: Path = DATA_DIR) -> None:
    """Write damping_decay_comparison.csv, damping_settling_time.csv, damping_amplitude_comparison.csv."""
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / "damping_decay_comparison.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "zeta", "regime", "max_error_m", "decay_rate_numerical_1_s", "decay_rate_analytical_1_s",
            "log_decrement_numerical", "log_decrement_analytical",
            "settling_time_numerical_s", "settling_time_estimate_s",
        ])
        for c in result.free_cases:
            writer.writerow([
                f"{c.zeta:.6f}", c.params.regime, _fmt(c.max_error),
                _fmt(c.decay_rate_numerical), _fmt(c.decay_rate_analytical),
                _fmt(c.log_decrement_numerical), _fmt(c.log_decrement_analytical),
                _fmt(c.settling_time_numerical), _fmt(c.settling_time_estimate),
            ])
    print(f"  saved {path}")

    path = directory / "damping_settling_time.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["zeta", "settling_time_numerical_s", "settling_time_estimate_s"])
        s = result.settling
        for i in range(len(s.zeta)):
            estimate = None if math.isnan(s.settling_time_estimate[i]) else s.settling_time_estimate[i]
            writer.writerow([f"{s.zeta[i]:.6f}", _fmt(s.settling_time_numerical[i]), _fmt(estimate)])
    print(f"  saved {path}")

    path = directory / "damping_amplitude_comparison.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "zeta", "amplitude_at_wn_numerical_m", "amplitude_at_wn_analytical_m",
            "amplification_numerical", "amplification_analytical", "peak_omega_analytical_rad_s",
            "peak_amplitude_numerical_m", "peak_amplitude_analytical_m",
        ])
        for c in result.forced_cases:
            writer.writerow([
                f"{c.zeta:.6f}", _fmt(c.amplitude_at_wn_numerical, 8), _fmt(c.amplitude_at_wn_analytical, 8),
                _fmt(c.amplification_numerical), _fmt(c.amplification_analytical),
                _fmt(c.peak_omega_analytical, 8), _fmt(c.peak_amplitude_numerical, 8),
                _fmt(c.peak_amplitude_analytical, 8),
            ])
    print(f"  saved {path}")


def print_summary(result: DampingExperimentResult) -> None:
    """Print comparison tables for all three parts."""

    def f(value: float | None, width: int, digits: int) -> str:
        return f"{'-':>{width}}" if value is None else f"{value:>{width}.{digits}f}"

    print("\nPart 1: free-vibration decay (numerical vs. analytical)")
    print(f"  {'zeta':>5} {'max err (m)':>12} {'decay num':>10} {'decay ana':>10} "
          f"{'delta num':>10} {'delta ana':>10} {'settle num':>11} {'settle est':>11}")
    for c in result.free_cases:
        print(f"  {c.zeta:>5.2f} {c.max_error:>12.2e} {f(c.decay_rate_numerical, 10, 4)} "
              f"{f(c.decay_rate_analytical, 10, 4)} {f(c.log_decrement_numerical, 10, 4)} "
              f"{f(c.log_decrement_analytical, 10, 4)} {f(c.settling_time_numerical, 11, 3)} "
              f"{f(c.settling_time_estimate, 11, 3)}")
    print("  (decay rate in 1/s, settling times in s; '-' = not applicable; inf = never settles)")

    s = result.settling
    best = int(np.argmin(s.settling_time_numerical))
    print(f"\nPart 2: fastest {s.band:.0%} settling in the sweep: zeta = {s.zeta[best]:.2f} "
          f"({s.settling_time_numerical[best]:.3f} s)")
    for z in (0.1, 0.3, 1.0, 2.0):
        i = int(np.argmin(np.abs(s.zeta - z)))
        print(f"  zeta = {s.zeta[i]:.2f}: settling time {s.settling_time_numerical[i]:.3f} s")

    print("\nPart 3: forced resonance amplitude vs. damping")
    print(f"  {'zeta':>5} {'X(wn) num':>10} {'X(wn) ana':>10} {'ampl. num':>10} {'ampl. ana':>10} "
          f"{'Xpeak num':>10} {'Xpeak ana':>10}")
    for c in result.forced_cases:
        print(f"  {c.zeta:>5.2f} {c.amplitude_at_wn_numerical:>10.6f} {c.amplitude_at_wn_analytical:>10.6f} "
              f"{c.amplification_numerical:>10.4f} {c.amplification_analytical:>10.4f} "
              f"{f(c.peak_amplitude_numerical, 10, 6)} {f(c.peak_amplitude_analytical, 10, 6)}")
    print("  (amplitudes in m; amplification = X / (F0/k) = 1/(2 zeta) at wn)")


if __name__ == "__main__":
    print("Running damping experiment...")
    experiment = run_damping_experiment()
    print_summary(experiment)