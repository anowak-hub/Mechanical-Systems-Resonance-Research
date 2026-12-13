"""
Animations of the mass-spring-damper system
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from models.single_dof import SimulationResult, simulate
from parameters import DEFAULT_PARAMETERS, GRAPHS_DIR, SystemParameters

# Schematic geometry (arbitrary drawing units)
WALL_WIDTH = 0.1
SPRING_REST_LENGTH = 1.0         # wall to the mass's left face at equilibrium
MASS_WIDTH = 0.3
MASS_HEIGHT = 0.3
MAX_DRAWN_DISPLACEMENT = 0.4     # the largest displacement in the animation is drawn this long
SPRING_Y = 0.07                  # height of the spring axis on the mass face
DASHPOT_Y = -0.08                # height of the dashpot axis
ROD_LENGTH = 0.55                # piston rod length (piston position = mass face - ROD_LENGTH)
CYLINDER_LENGTH = 0.95

# Keeps animation objects alive (matplotlib stops animating them if they are garbage collected)
_KEEP_ALIVE: list[FuncAnimation] = []


@dataclass
class _Panel:
    """Matplotlib artists that change from frame to frame for one system."""

    result: SimulationResult
    mass: Rectangle
    spring: Line2D
    rod: Line2D | None
    piston: Line2D | None
    trace: Line2D
    dot: Line2D
    readout: Text


def _spring_points(x_start: float, x_end: float, y: float, n_coils: int = 10, amplitude: float = 0.04):
    """Zig-zag spring from x_start to x_end with straight leads at both ends."""
    lead = min(0.1, 0.15 * (x_end - x_start))
    zig_x = np.linspace(x_start + lead, x_end - lead, 2 * n_coils + 1)
    zig_y = np.zeros(2 * n_coils + 1)
    zig_y[1:-1:2] = amplitude
    zig_y[2:-1:2] = -amplitude
    xs = np.concatenate(([x_start], zig_x, [x_end]))
    ys = np.concatenate(([0.0], zig_y, [0.0])) + y
    return xs, ys


def _build_panel(ax_scene, ax_trace, result: SimulationResult, label: str,
                 x_max: float, first_column: bool) -> _Panel:
    """Draw the static parts of one panel and create the artists that will be animated."""
    t_end = result.t[-1]
    equilibrium_x = SPRING_REST_LENGTH + MASS_WIDTH / 2.0

    # --- Schematic ---
    ax_scene.set_xlim(-0.2, SPRING_REST_LENGTH + MAX_DRAWN_DISPLACEMENT * 1.05 + MASS_WIDTH + 0.05)
    ax_scene.set_ylim(-0.45, 0.5)
    ax_scene.set_aspect("equal")
    ax_scene.axis("off")
    ax_scene.set_title(label, fontsize=11)
    ax_scene.add_patch(Rectangle((-WALL_WIDTH, -0.4), WALL_WIDTH, 0.8,
                                 facecolor="lightgray", edgecolor="black", hatch="///"))
    ax_scene.plot([equilibrium_x, equilibrium_x], [-0.35, 0.38], ls="--", color="gray", lw=1)
    ax_scene.text(equilibrium_x, 0.4, "equilibrium", ha="center", va="bottom", fontsize=8, color="gray")

    mass = Rectangle((SPRING_REST_LENGTH, -MASS_HEIGHT / 2), MASS_WIDTH, MASS_HEIGHT,
                     facecolor="tab:blue", edgecolor="black", lw=1.5, zorder=3)
    ax_scene.add_patch(mass)
    (spring,) = ax_scene.plot([], [], color="black", lw=1.5)

    rod = piston = None
    if result.params.c > 0.0:  # draw the dashpot only if there is damping
        ax_scene.add_patch(Rectangle((0.0, DASHPOT_Y - 0.06), CYLINDER_LENGTH, 0.12,
                                     fill=False, edgecolor="black", lw=1.5))
        (rod,) = ax_scene.plot([], [], color="black", lw=1.5)
        (piston,) = ax_scene.plot([], [], color="black", lw=3)

    readout = ax_scene.text(0.5, 0.02, "", transform=ax_scene.transAxes, ha="center",
                            va="bottom", fontsize=10, family="monospace")

    # --- Displacement trace ---
    ax_trace.set_xlim(0.0, t_end)
    ax_trace.set_ylim(-1.15 * x_max, 1.15 * x_max)
    ax_trace.axhline(0.0, color="black", lw=0.8)
    ax_trace.grid(True, alpha=0.3)
    ax_trace.set_xlabel("Time $t$ (s)")
    if first_column:
        ax_trace.set_ylabel("Displacement $x$ (m)")
    else:
        ax_trace.tick_params(labelleft=False)
    (trace,) = ax_trace.plot([], [], color="tab:blue", lw=1.8)
    (dot,) = ax_trace.plot([], [], "o", color="tab:red", ms=7)

    return _Panel(result, mass, spring, rod, piston, trace, dot, readout)


def animate_oscillators(
    results: list[SimulationResult],
    labels: list[str],
    *,
    title: str = "",
    fps: int = 20,
    speed: float = 1.0,
    save_path: Path | None = None,
    dpi: int = 72,
) -> FuncAnimation:
    """Animate one or more simulations side by side.

    Parameters
    ----------
    results   : simulations to animate; all must share the same time grid.
    labels    : a title for each panel.
    fps       : frames per second of the animation.
    speed     : simulated seconds per real second (1.0 = real time, 0.5 = half speed).
    save_path : if given, write the animation as a GIF to this path.
    """
    if not results or len(results) != len(labels):
        raise ValueError("Provide one label per result.")
    t = results[0].t
    for r in results[1:]:
        if len(r.t) != len(t) or not np.allclose(r.t, t):
            raise ValueError("All results must share the same time grid.")

    x_max = max(float(np.max(np.abs(r.x))) for r in results)
    disp_scale = MAX_DRAWN_DISPLACEMENT / x_max   # drawing units per meter

    n = len(results)
    fig, axes = plt.subplots(
        2, n, figsize=(5.2 * n, 6.4), squeeze=False, gridspec_kw={"height_ratios": [1, 1.4]}
    )
    panels = [
        _build_panel(axes[0][j], axes[1][j], results[j], labels[j], x_max, first_column=(j == 0))
        for j in range(n)
    ]
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    # Pick the simulation sample shown in each frame
    frame_times = np.arange(0.0, t[-1] + 1e-9, speed / fps)
    indices = np.clip(np.searchsorted(t, frame_times), 0, len(t) - 1)

    def update(frame: int):
        i = int(indices[frame])
        for panel in panels:
            x = panel.result.x[i]
            face = SPRING_REST_LENGTH + disp_scale * x   # left face of the mass
            panel.mass.set_x(face)
            panel.spring.set_data(*_spring_points(0.0, face, SPRING_Y))
            if panel.rod is not None:
                panel.rod.set_data([face, face - ROD_LENGTH], [DASHPOT_Y, DASHPOT_Y])
                panel.piston.set_data([face - ROD_LENGTH] * 2, [DASHPOT_Y - 0.05, DASHPOT_Y + 0.05])
            panel.trace.set_data(panel.result.t[: i + 1], panel.result.x[: i + 1])
            panel.dot.set_data([panel.result.t[i]], [x])
            panel.readout.set_text(f"t = {panel.result.t[i]:4.2f} s   x = {1000 * x:+6.1f} mm")
        return []

    animation = FuncAnimation(fig, update, frames=len(indices), interval=1000 / fps,
                              blit=False, repeat=True)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  rendering {save_path.name} ({len(indices)} frames)...", flush=True)
        animation.save(save_path, writer=PillowWriter(fps=fps), dpi=dpi)
        print(f"  saved {save_path}")
    return animation


# ---------------------------------------------------------------------------
# Demo scenarios
# ---------------------------------------------------------------------------
def resonance_demo(params: SystemParameters, t_end: float = 8.0):
    """Same force at 0.5, 1.0 and 1.5 times the natural frequency, starting from rest."""
    rest = replace(params, x0=0.0, v0=0.0)
    wn = params.natural_frequency
    results, labels = [], []
    for ratio, name in ((0.5, "Below resonance"), (1.0, "At resonance"), (1.5, "Above resonance")):
        p = rest.with_forcing_frequency(ratio * wn)
        results.append(simulate(p, forced=True, t_end=t_end, dt=0.005))
        labels.append(name + "\n" + rf"$\omega$ = {ratio:g} $\omega_n$ ({p.omega:.0f} rad/s)")
    title = (rf"Same force, three driving frequencies (from rest): $F_0$ = {params.F0:g} N, "
             rf"$\zeta$ = {params.damping_ratio:.3g}")
    return results, labels, title


def free_vibration_demo(params: SystemParameters, t_end: float = 6.0):
    """Same initial displacement released with no damping, light damping and critical damping."""
    results, labels = [], []
    for zeta, name in ((0.0, "No damping"), (0.1, "Light damping"), (1.0, "Critical damping")):
        p = params.with_damping_ratio(zeta)
        results.append(simulate(p, forced=False, t_end=t_end, dt=0.005))
        labels.append(name + "\n" + rf"$\zeta$ = {zeta:g}")
    title = f"Released from rest at x = {1000 * params.x0:g} mm: effect of damping"
    return results, labels, title


def make_demo_animations(
    params: SystemParameters = DEFAULT_PARAMETERS, *, save: bool = True
) -> list[FuncAnimation]:
    """Render both demo animations (saved as GIFs in results/graphs/ if save is True)."""
    animations = []
    for demo, filename in (
        (resonance_demo, "animation_resonance.gif"),
        (free_vibration_demo, "animation_free_vibration.gif"),
    ):
        results, labels, title = demo(params)
        animations.append(animate_oscillators(
            results, labels, title=title, save_path=GRAPHS_DIR / filename if save else None
        ))
    _KEEP_ALIVE.extend(animations)
    return animations


if __name__ == "__main__":
    make_demo_animations()
    plt.show()