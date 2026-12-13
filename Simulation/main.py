"""
Serves as the entry point for this project
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import matplotlib.pyplot as plt

from experiments import damping, natural_frequency, resonance
from models.single_dof import simulate
from parameters import DATA_DIR, DEFAULT_PARAMETERS, GRAPHS_DIR, SystemParameters
from visualization import displacement, frequency_response, natural_frequency_plots


# ---------------------------------------------------------------------------
# Experiment runners: run -> print summary -> plot
# ---------------------------------------------------------------------------
def run_resonance(params: SystemParameters) -> None:
    print("Sweeping the forcing frequency for several damping ratios (about a minute)...")
    curves = resonance.run_resonance_experiment(params)
    resonance.print_summary(curves)
    frequency_response.plot_frequency_response(curves)


def run_damping(params: SystemParameters) -> None:
    print("Running the damping experiment...")
    result = damping.run_damping_experiment(params)
    damping.print_summary(result)
    displacement.plot_free_vibration_comparison(result.free_cases)
    displacement.plot_damping_summary(result.settling, result.forced_cases)

    # One forced run from rest at the baseline forcing frequency, for the transient/steady-state figure
    rest = replace(params, x0=0.0, v0=0.0)
    displacement.plot_transient_and_steady_state(simulate(rest, forced=True, t_end=10.0))


def run_natural_frequency(params: SystemParameters) -> None:
    print("Varying mass and stiffness...")
    result = natural_frequency.run_natural_frequency_experiment(params)
    natural_frequency.print_summary(result)
    natural_frequency_plots.plot_natural_frequency_experiment(result)


EXPERIMENTS = {
    "resonance": ("Amplitude and phase vs. forcing frequency", run_resonance),
    "damping": ("Free-vibration decay, settling time, and resonance amplitude vs. damping", run_damping),
    "natural_frequency": ("Natural frequency vs. mass and stiffness", run_natural_frequency),
}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _choose_interactively() -> str:
    """Prompt for an experiment from a numbered menu."""
    names = [*EXPERIMENTS, "all"]
    print("Select an experiment:")
    for number, name in enumerate(names, start=1):
        description = "Run every experiment" if name == "all" else EXPERIMENTS[name][0]
        print(f"  {number}. {name:<18} {description}")
    while True:
        choice = input("Enter a number (or q to quit): ").strip().lower()
        if choice in {"q", "quit"}:
            raise SystemExit(0)
        if choice.isdigit() and 1 <= int(choice) <= len(names):
            return names[int(choice) - 1]
        print("Invalid choice, try again.")


def _print_header(params: SystemParameters) -> None:
    print("Baseline system")
    print(f"  m = {params.m:g} kg, k = {params.k:g} N/m, c = {params.c:g} N*s/m, F0 = {params.F0:g} N")
    print(f"  wn = {params.natural_frequency:.4f} rad/s, zeta = {params.damping_ratio:.4f} ({params.regime})\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resonance and structural vibrations project.")
    parser.add_argument(
        "experiment", nargs="?", choices=[*EXPERIMENTS, "all"],
        help="experiment to run (omit for an interactive menu)",
    )
    parser.add_argument("--show", action="store_true", help="open the figures in windows after running")
    args = parser.parse_args()

    choice = args.experiment or _choose_interactively()
    params = DEFAULT_PARAMETERS
    _print_header(params)

    names = list(EXPERIMENTS) if choice == "all" else [choice]
    for name in names:
        print(f"=== {name} ===")
        EXPERIMENTS[name][1](params)
        print()

    print(f"Data saved in   {DATA_DIR}")
    print(f"Figures saved in {GRAPHS_DIR}")
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()