from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from parameters import DAMPING_RATIO_CASES, DEFAULT_PARAMETERS, SystemParameters

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """Output of a numerical simulation."""

    t: FloatArray             # time samples [s]
    x: FloatArray             # displacement [m]
    v: FloatArray             # velocity [m/s]
    params: SystemParameters  # parameters used for this run
    forced: bool              # True if the external force was applied


# ---------------------------------------------------------------------------
# Numerical model
# ---------------------------------------------------------------------------
def equations_of_motion(
    t: float, y: ArrayLike, params: SystemParameters, forced: bool = True
) -> list[float]:
    """Right-hand side of the first-order system y' = f(t, y), with y = [x, v].

    The acceleration comes from Newton's second law:
        m a = F_drive - c v - k x
    where -k x is the spring restoring force and -c v is the viscous damping force.
    """
    x, v = y
    drive = params.F0 * math.cos(params.omega * t) if forced else 0.0
    acceleration = (drive - params.c * v - params.k * x) / params.m
    return [v, acceleration]


def simulate(
    params: SystemParameters = DEFAULT_PARAMETERS,
    *,
    forced: bool = True,
    t_end: float | None = None,
    dt: float | None = None,
) -> SimulationResult:
    """Numerically solve the oscillator from t = 0 to t_end.

    Parameters
    ----------
    params : system, forcing, initial conditions, and solver settings.
    forced : True applies F0 cos(omega t); False simulates free vibration.
    t_end  : end time [s]; defaults to params.t_end.
    dt     : spacing of the returned samples [s]; defaults to params.dt. The solver
             itself takes adaptive internal steps controlled by rtol and atol, and
             the results are then reported on this fixed time grid.
    """
    t_end = params.t_end if t_end is None else t_end
    dt = params.dt if dt is None else dt
    if t_end <= 0 or dt <= 0:
        raise ValueError("t_end and dt must be positive.")

    # linspace keeps the grid exactly aligned with t_end (no floating-point drift)
    n_steps = max(1, int(round(t_end / dt)))
    t_eval = np.linspace(0.0, t_end, n_steps + 1)

    solution = solve_ivp(
        equations_of_motion,
        t_span=(0.0, t_end),
        y0=[params.x0, params.v0],
        args=(params, forced),
        method=params.method,
        t_eval=t_eval,
        rtol=params.rtol,
        atol=params.atol,
    )
    if not solution.success:
        raise RuntimeError(f"ODE solver failed: {solution.message}")

    return SimulationResult(
        t=solution.t, x=solution.y[0], v=solution.y[1], params=params, forced=forced
    )


# ---------------------------------------------------------------------------
# Analytical reference solutions
# ---------------------------------------------------------------------------
def free_vibration_analytical(t: ArrayLike, params: SystemParameters) -> FloatArray:
    """Exact displacement for free vibration with initial x0, v0 (F0 = 0).

    Roots of the characteristic equation are r = wn(-zeta +/- sqrt(zeta^2 - 1)):
        zeta < 1  : underdamped, decaying oscillation at wd = wn sqrt(1 - zeta^2)
        zeta == 1 : critically damped
        zeta > 1  : overdamped, two decaying exponentials
    (Undamped motion, zeta = 0, is the underdamped formula with wd = wn.)
    """
    t = np.asarray(t, dtype=float)
    wn = params.natural_frequency
    zeta = params.damping_ratio
    x0, v0 = params.x0, params.v0
    sigma = zeta * wn  # envelope decay rate for zeta <= 1

    if math.isclose(zeta, 1.0, rel_tol=1e-12):
        return np.exp(-wn * t) * (x0 + (v0 + wn * x0) * t)

    if zeta < 1.0:
        wd = wn * math.sqrt(1.0 - zeta**2)
        return np.exp(-sigma * t) * (
            x0 * np.cos(wd * t) + (v0 + sigma * x0) / wd * np.sin(wd * t)
        )

    # Overdamped: x = c1 exp(r1 t) + c2 exp(r2 t), with r1 the slow root and r2 the fast root.
    # (Mathematically identical to the cosh/sinh form, but cannot overflow at long times.)
    s = wn * math.sqrt(zeta**2 - 1.0)
    r1, r2 = -(sigma - s), -(sigma + s)
    c1 = (v0 - r2 * x0) / (r1 - r2)
    c2 = (r1 * x0 - v0) / (r1 - r2)
    return c1 * np.exp(r1 * t) + c2 * np.exp(r2 * t)


def steady_state_amplitude(
    params: SystemParameters, omega: ArrayLike | None = None
) -> float | FloatArray:
    """Steady-state displacement amplitude
        X(omega) = F0 / sqrt((k - m omega^2)^2 + (c omega)^2)   [m]

    Uses params.omega unless an explicit omega (scalar or array) is given.
    For an undamped system exactly at resonance the amplitude is infinite.
    """
    w = np.asarray(params.omega if omega is None else omega, dtype=float)
    with np.errstate(divide="ignore"):
        amplitude = params.F0 / np.sqrt((params.k - params.m * w**2) ** 2 + (params.c * w) ** 2)
    return float(amplitude) if amplitude.ndim == 0 else amplitude


def steady_state_phase(
    params: SystemParameters, omega: ArrayLike | None = None
) -> float | FloatArray:
    """Phase lag phi of the displacement behind the driving force [rad], 0 <= phi <= pi.

        tan(phi) = c omega / (k - m omega^2)

    phi is near 0 well below wn, exactly pi/2 at wn, and approaches pi well above wn.
    """
    w = np.asarray(params.omega if omega is None else omega, dtype=float)
    phase = np.arctan2(params.c * w, params.k - params.m * w**2)
    return float(phase) if phase.ndim == 0 else phase


def steady_state_response(t: ArrayLike, params: SystemParameters) -> FloatArray:
    """Steady-state displacement X cos(omega t - phi) at the forcing frequency params.omega.

    This is the response left after the transient (free-vibration part) has decayed.
    """
    t = np.asarray(t, dtype=float)
    amplitude = steady_state_amplitude(params)
    phase = steady_state_phase(params)
    return amplitude * np.cos(params.omega * t - phase)


# ---------------------------------------------------------------------------
# Built-in checks: numerical solver vs. analytical solutions
# ---------------------------------------------------------------------------
def _run_checks(tolerance: float = 1e-6) -> bool:
    """Compare the solver with the closed-form solutions. Returns True if all pass."""
    all_passed = True

    print("Check 1: free vibration, numerical vs. analytical (max |error| in meters)")
    print(f"  {'zeta':>6}  {'regime':<18} {'max error':>12}  result")
    for zeta in DAMPING_RATIO_CASES:
        params = DEFAULT_PARAMETERS.with_damping_ratio(zeta)
        result = simulate(params, forced=False)
        error = float(np.max(np.abs(result.x - free_vibration_analytical(result.t, params))))
        passed = error < tolerance
        all_passed &= passed
        print(f"  {zeta:>6.2f}  {params.regime:<18} {error:>12.3e}  {'PASS' if passed else 'FAIL'}")

    print("\nCheck 2: forced vibration at wn, numerical vs. steady state (last 5 s of 30 s)")
    params = DEFAULT_PARAMETERS
    result = simulate(params, forced=True, t_end=30.0)
    tail = result.t >= 25.0  # transient has decayed to ~1e-12 by now (zeta = 0.1)
    error = float(
        np.max(np.abs(result.x[tail] - steady_state_response(result.t[tail], params)))
    )
    numerical_amplitude = float(np.max(np.abs(result.x[tail])))
    passed = error < tolerance
    all_passed &= passed
    print(f"  max error            : {error:.3e} m  {'PASS' if passed else 'FAIL'}")
    print(f"  numerical amplitude  : {numerical_amplitude:.6f} m")
    print(f"  analytical amplitude : {steady_state_amplitude(params):.6f} m")

    print("\nAll checks passed." if all_passed else "\nSome checks FAILED.")
    return all_passed


if __name__ == "__main__":
    _run_checks()