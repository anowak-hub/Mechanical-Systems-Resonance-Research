"""
Experiment: How do mass and stiffness influence a system's natural frequency?
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from models.single_dof import simulate
from parameters import DATA_DIR, DEFAULT_PARAMETERS, SystemParameters

FloatArray = NDArray[np.float64]

N_PERIODS = 20            # periods simulated per run
SAMPLES_PER_PERIOD = 200  # output samples per theoretical period
SWEEP_FACTORS = (0.25, 4.0)  # sweep range as multiples of the baseline value
SWEEP_POINTS = 9             # geometrically spaced, so the baseline value is included


@dataclass(frozen=True, eq=False)
class NaturalFrequencySweep:
    """Results of varying one parameter (mass or stiffness)."""

    name: str                        # "mass" or "stiffness"
    values: FloatArray               # swept parameter values [kg or N/m]
    fixed_value: float               # the parameter held constant [N/m or kg]
    omega_theoretical: FloatArray    # sqrt(k/m) [rad/s]
    omega_numerical: FloatArray      # measured from the simulation [rad/s]
    slope_theoretical: float         # -0.5 (mass) or +0.5 (stiffness)
    slope_numerical: float           # log-log fit of measured omega vs. swept value
    t: list[FloatArray]              # time grid of each run [s]
    x: list[FloatArray]              # displacement of each run [m]

    @property
    def relative_error(self) -> FloatArray:
        return np.abs(self.omega_numerical - self.omega_theoretical) / self.omega_theoretical

    @property
    def max_relative_error(self) -> float:
        return float(np.max(self.relative_error))


@dataclass(frozen=True, eq=False)
class NaturalFrequencyResult:
    mass: NaturalFrequencySweep
    stiffness: NaturalFrequencySweep


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
def measure_oscillation_frequency(t: FloatArray, x: FloatArray) -> float:
    """Angular frequency [rad/s] of an oscillation centered on zero, from upward zero crossings.

    Averaging over many periods (first to last crossing) reduces the effect of
    sampling and interpolation error.
    """
    upward = np.nonzero((x[:-1] < 0.0) & (x[1:] >= 0.0))[0]
    if len(upward) < 2:
        raise ValueError("Need at least two upward zero crossings; simulate for longer.")
    # Linear interpolation of the crossing time between the two bracketing samples
    t_cross = t[upward] - x[upward] * (t[upward + 1] - t[upward]) / (x[upward + 1] - x[upward])
    periods = len(upward) - 1
    return 2.0 * math.pi * periods / float(t_cross[-1] - t_cross[0])


def _free_oscillation(params: SystemParameters) -> tuple[FloatArray, FloatArray]:
    """Simulate undamped free vibration for N_PERIODS and return (t, x)."""
    period = params.natural_period
    result = simulate(
        params, forced=False, t_end=N_PERIODS * period, dt=period / SAMPLES_PER_PERIOD
    )
    return result.t, result.x


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------
def _sweep(name: str, vary: str, values: FloatArray, params: SystemParameters) -> NaturalFrequencySweep:
    """Run free vibration for each value of the varied parameter ('m' or 'k')."""
    omega_theory = np.empty(len(values))
    omega_num = np.empty(len(values))
    times, displacements = [], []

    for i, value in enumerate(values):
        p = replace(params, c=0.0, **{vary: float(value)})  # undamped, one parameter changed
        t, x = _free_oscillation(p)
        omega_theory[i] = p.natural_frequency
        omega_num[i] = measure_oscillation_frequency(t, x)
        times.append(t)
        displacements.append(x)

    slope_numerical = float(np.polyfit(np.log(values), np.log(omega_num), 1)[0])
    return NaturalFrequencySweep(
        name=name,
        values=values,
        fixed_value=params.k if vary == "m" else params.m,
        omega_theoretical=omega_theory,
        omega_numerical=omega_num,
        slope_theoretical=-0.5 if vary == "m" else 0.5,
        slope_numerical=slope_numerical,
        t=times,
        x=displacements,
    )


def sweep_mass(params: SystemParameters = DEFAULT_PARAMETERS) -> NaturalFrequencySweep:
    """Vary the mass with the stiffness held constant."""
    values = params.m * np.geomspace(*SWEEP_FACTORS, SWEEP_POINTS)
    return _sweep("mass", "m", values, params)


def sweep_stiffness(params: SystemParameters = DEFAULT_PARAMETERS) -> NaturalFrequencySweep:
    """Vary the stiffness with the mass held constant."""
    values = params.k * np.geomspace(*SWEEP_FACTORS, SWEEP_POINTS)
    return _sweep("stiffness", "k", values, params)


def run_natural_frequency_experiment(
    params: SystemParameters = DEFAULT_PARAMETERS, save: bool = True
) -> NaturalFrequencyResult:
    """Run both sweeps."""
    result = NaturalFrequencyResult(mass=sweep_mass(params), stiffness=sweep_stiffness(params))
    if save:
        save_results(result)
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_results(result: NaturalFrequencyResult, directory: Path = DATA_DIR) -> None:
    """Write natural_frequency_comparison.csv (both sweeps, one row per run)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "natural_frequency_comparison.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sweep", "mass_kg", "stiffness_N_per_m", "omega_theoretical_rad_s", "omega_numerical_rad_s",
            "f_theoretical_hz", "f_numerical_hz", "relative_error",
        ])
        for sweep in (result.mass, result.stiffness):
            for i, value in enumerate(sweep.values):
                m = value if sweep.name == "mass" else sweep.fixed_value
                k = sweep.fixed_value if sweep.name == "mass" else value
                w_th, w_num = sweep.omega_theoretical[i], sweep.omega_numerical[i]
                writer.writerow([
                    sweep.name, f"{m:.8g}", f"{k:.8g}", f"{w_th:.10e}", f"{w_num:.10e}",
                    f"{w_th / (2 * math.pi):.10e}", f"{w_num / (2 * math.pi):.10e}",
                    f"{sweep.relative_error[i]:.6e}",
                ])
    print(f"  saved {path}")


def print_summary(result: NaturalFrequencyResult) -> None:
    """Print comparison tables for both sweeps."""
    for sweep, label, unit in (
        (result.mass, "Mass (k fixed)", "kg"),
        (result.stiffness, "Stiffness (m fixed)", "N/m"),
    ):
        print(f"\n{label}")
        print(f"  {'value (' + unit + ')':>12} {'theory (rad/s)':>15} {'numerical (rad/s)':>18} {'rel. error':>11}")
        for i, value in enumerate(sweep.values):
            print(f"  {value:>12.4f} {sweep.omega_theoretical[i]:>15.5f} "
                  f"{sweep.omega_numerical[i]:>18.5f} {sweep.relative_error[i]:>11.2e}")
        print(f"  log-log slope: numerical {sweep.slope_numerical:+.5f}, theory {sweep.slope_theoretical:+.1f}")


if __name__ == "__main__":
    print("Running natural-frequency experiment...")
    experiment = run_natural_frequency_experiment()
    print_summary(experiment)