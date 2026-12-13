from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Output locations (created by the experiments when they save results)
# ---------------------------------------------------------------------------
SIMULATION_DIR = Path(__file__).resolve().parent
GRAPHS_DIR = SIMULATION_DIR / "results" / "graphs"
DATA_DIR = SIMULATION_DIR / "results" / "data"


@dataclass(frozen=True)
class SystemParameters:
    """Physical system, forcing, initial conditions, and solver settings.

    The object is frozen (immutable) so an experiment cannot accidentally
    change the shared defaults. To vary a parameter, create a modified copy:

        params.with_damping_ratio(0.3)
        dataclasses.replace(params, m=2.0)
    """

    # --- Physical system ---------------------------------------------------
    m: float = 1.0       # mass [kg]
    k: float = 100.0     # stiffness [N/m]
    c: float = 2.0       # damping coefficient [N*s/m]; 2.0 gives zeta = 0.1 for m = 1, k = 100

    # --- External forcing: F(t) = F0 cos(omega t) ----------------------------
    F0: float = 1.0      # forcing amplitude [N]
    omega: float = 10.0  # forcing frequency [rad/s]; equals the baseline natural frequency

    # --- Initial conditions ------------------------------------------------
    x0: float = 0.1      # initial displacement [m]
    v0: float = 0.0      # initial velocity [m/s]

    # --- Time and solver settings ------------------------------------------
    t_end: float = 10.0  # simulation end time [s]; simulation starts at t = 0
    dt: float = 0.001    # output sampling interval [s] (the solver itself takes adaptive steps)
    rtol: float = 1e-9   # solver relative tolerance
    atol: float = 1e-12  # solver absolute tolerance
    method: str = "DOP853"  # high-order Runge-Kutta, suited to smooth oscillatory problems

    def __post_init__(self) -> None:
        if self.m <= 0:
            raise ValueError("Mass m must be positive.")
        if self.k <= 0:
            raise ValueError("Stiffness k must be positive.")
        if self.c < 0:
            raise ValueError("Damping coefficient c cannot be negative.")
        if self.F0 < 0:
            raise ValueError("Forcing amplitude F0 cannot be negative.")
        if self.omega < 0:
            raise ValueError("Forcing frequency omega cannot be negative.")
        if self.t_end <= 0 or self.dt <= 0:
            raise ValueError("t_end and dt must be positive.")

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------
    @property
    def natural_frequency(self) -> float:
        """Undamped natural angular frequency  wn = sqrt(k/m)  [rad/s]."""
        return math.sqrt(self.k / self.m)

    @property
    def natural_frequency_hz(self) -> float:
        """Natural frequency in hertz  fn = wn / (2 pi)."""
        return self.natural_frequency / (2.0 * math.pi)

    @property
    def natural_period(self) -> float:
        """Undamped period  T = 2 pi / wn  [s]."""
        return 2.0 * math.pi / self.natural_frequency

    @property
    def critical_damping(self) -> float:
        """Critical damping coefficient  cc = 2 sqrt(m k)  [N*s/m]."""
        return 2.0 * math.sqrt(self.m * self.k)

    @property
    def damping_ratio(self) -> float:
        """Damping ratio  zeta = c / cc  (dimensionless)."""
        return self.c / self.critical_damping

    @property
    def damped_frequency(self) -> Optional[float]:
        """Damped natural frequency  wd = wn sqrt(1 - zeta^2)  [rad/s].

        Defined only for underdamped motion (zeta < 1); returns None otherwise.
        """
        zeta = self.damping_ratio
        if zeta >= 1.0:
            return None
        return self.natural_frequency * math.sqrt(1.0 - zeta**2)

    @property
    def resonant_frequency(self) -> Optional[float]:
        """Frequency of maximum steady-state displacement  wr = wn sqrt(1 - 2 zeta^2).

        The amplitude only has a peak for zeta < 1/sqrt(2); otherwise returns None
        (the amplitude then decreases steadily from omega = 0).
        Note that wr < wd < wn for lightly damped systems.
        """
        zeta = self.damping_ratio
        if zeta >= 1.0 / math.sqrt(2.0):
            return None
        return self.natural_frequency * math.sqrt(1.0 - 2.0 * zeta**2)

    @property
    def static_deflection(self) -> float:
        """Displacement under a constant force F0:  F0 / k  [m]."""
        return self.F0 / self.k

    @property
    def regime(self) -> str:
        """Damping regime: undamped, underdamped, critically damped, or overdamped."""
        zeta = self.damping_ratio
        if zeta == 0.0:
            return "undamped"
        if math.isclose(zeta, 1.0, rel_tol=1e-12):
            return "critically damped"
        return "underdamped" if zeta < 1.0 else "overdamped"

    @property
    def decay_rate(self) -> float:
        """Rate at which the free-vibration transient decays  [1/s].

        This is the magnitude of the real part of the slowest root:
            zeta < 1  : zeta * wn
            zeta == 1 : wn
            zeta > 1  : wn * (zeta - sqrt(zeta^2 - 1))
        """
        zeta = self.damping_ratio
        wn = self.natural_frequency
        if zeta < 1.0:
            return zeta * wn
        if math.isclose(zeta, 1.0, rel_tol=1e-12):
            return wn
        return wn * (zeta - math.sqrt(zeta**2 - 1.0))

    def transient_decay_time(self, fraction: float = 0.01) -> float:
        """Time for the transient envelope to fall to `fraction` of its initial size [s].

        Use this to decide how long to simulate before measuring a steady-state
        amplitude. For the baseline system (zeta = 0.1) and fraction = 0.01 this is
        about 4.6 s. Returns infinity for an undamped system.
        """
        if not 0.0 < fraction < 1.0:
            raise ValueError("fraction must be between 0 and 1.")
        rate = self.decay_rate
        return math.inf if rate == 0.0 else math.log(1.0 / fraction) / rate

    # ------------------------------------------------------------------
    # Convenience constructors for experiments
    # ------------------------------------------------------------------
    def with_damping_ratio(self, zeta: float) -> "SystemParameters":
        """Copy with c chosen to give the requested damping ratio (m and k unchanged)."""
        if zeta < 0:
            raise ValueError("Damping ratio cannot be negative.")
        return replace(self, c=zeta * self.critical_damping)

    def with_forcing_frequency(self, omega: float) -> "SystemParameters":
        """Copy with a different forcing frequency [rad/s]."""
        return replace(self, omega=omega)


# ---------------------------------------------------------------------------
# Shared defaults and experiment cases
# ---------------------------------------------------------------------------
DEFAULT_PARAMETERS = SystemParameters()

# Damping ratios for free-vibration comparisons (see Mass_Spring_Damper.nb, Damping_Analysis.nb)
DAMPING_RATIO_CASES = (0.0, 0.1, 0.3, 1.0, 2.0)

# Damping ratios for frequency-response curves (see Resonance_Analysis.nb).
# zeta = 0 is excluded because the steady-state amplitude is infinite at wn.
RESONANCE_DAMPING_RATIOS = (0.1, 0.3, 0.5, 1.0 / math.sqrt(2.0), 1.0)


def _print_summary() -> None:
    """Print baseline derived values for comparison with the Mathematica notebooks."""
    p = DEFAULT_PARAMETERS

    def fmt(value: Optional[float]) -> str:
        return "-" if value is None else f"{value:.4f}"

    print("Baseline system")
    print(f"  m = {p.m} kg, k = {p.k} N/m, c = {p.c} N*s/m, F0 = {p.F0} N")
    print(f"  natural frequency wn : {fmt(p.natural_frequency)} rad/s ({fmt(p.natural_frequency_hz)} Hz)")
    print(f"  natural period T     : {fmt(p.natural_period)} s")
    print(f"  critical damping cc  : {fmt(p.critical_damping)} N*s/m")
    print(f"  damping ratio zeta   : {fmt(p.damping_ratio)} ({p.regime})")
    print(f"  damped frequency wd  : {fmt(p.damped_frequency)} rad/s")
    print(f"  resonant frequency wr: {fmt(p.resonant_frequency)} rad/s")
    print(f"  static deflection    : {fmt(p.static_deflection)} m")
    print(f"  time to 1% transient : {fmt(p.transient_decay_time(0.01))} s")

    print("\nDamping cases")
    print(f"  {'zeta':>6} {'c (N*s/m)':>10} {'wd (rad/s)':>11}  regime")
    for zeta in DAMPING_RATIO_CASES:
        q = p.with_damping_ratio(zeta)
        print(f"  {zeta:>6.2f} {q.c:>10.2f} {fmt(q.damped_frequency):>11}  {q.regime}")


if __name__ == "__main__":
    _print_summary()