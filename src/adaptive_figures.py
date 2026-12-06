"""Draw the adaptive model panels of Figure 2 and Figure C.1 from recomputed run 1 core labels."""
from pathlib import Path
import argparse

from . import adaptive

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.path import Path as PlotPath
from matplotlib.patches import Patch, PathPatch, Rectangle
import numpy as np


CORE = "#0072B2"
SECOND_CORE = "#795489"
TEAL = "#007E69"
BACKGROUND = "#A45619"
INK = "#27333D"
GRID = "#DCE3E9"

DENSITY_TIMES = (CORE, TEAL)
POPULATIONS = (INK, TEAL)


ORIGIN_COLORS = {1: CORE, 2: SECOND_CORE}
EXPECTED_FLOW_COUNTS = {
    1: [
        [(25, 0), (0, 25)],
        [(12, 8), (12, 15), (1, 2)],
        [(7, 15), (18, 8), (0, 2)],
        [(15, 10), (10, 15)],
        [(7, 11), (18, 14)],
    ],
    2: [
        [(30, 0), (0, 16), (3, 1)],
        [(12, 8), (20, 8), (1, 1)],
        [(10, 8), (23, 9)],
        [(16, 11), (17, 6)],
        [(15, 9), (18, 8)],
    ],
}
EXPECTED_FOCAL_COUNTS = {
    1: ([12, 13], [1, 12, 12]),
    2: ([13, 20], [1, 12, 20]),
}
RIBBON_CODES = (
    PlotPath.MOVETO, PlotPath.CURVE4, PlotPath.CURVE4, PlotPath.CURVE4,
    PlotPath.LINETO, PlotPath.CURVE4, PlotPath.CURVE4, PlotPath.CURVE4,
    PlotPath.CLOSEPOLY,
)


def circular_mean(phases):
    return np.angle(np.exp(1j * phases).mean())


def draw_pulses(ax, data, indices, pulse_times, labels):
    time, r2 = data["times"], data["r2"]
    view = (time >= 1000) & (time <= pulse_times[-1] + 100)
    for pop, (color, linestyle) in enumerate(zip(POPULATIONS, ("-", "--"))):
        ax.plot(time[view], r2[view, pop], lw=1.3, color=color, ls=linestyle,
                label=f"{labels['population']} {pop + 1}")
    maxima = r2[indices].mean(axis=1)
    for time_peak, height in zip(pulse_times, maxima):
        ax.axvline(time_peak, color=GRID, lw=.8, zorder=0)
        ax.scatter(time_peak, height, s=16, c=INK, zorder=3)
    ax.set(xlabel=labels["model_time"], ylabel=r"$R_2^{(p)}$", ylim=(0, 1.15),
           yticks=(0, .5, 1), xticks=pulse_times, xlim=(1000, pulse_times[-1] + 100))
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.18), frameon=False,
              ncols=2, fontsize=8, columnspacing=.8, borderaxespad=0, handlelength=1.8)
    ax.set_title(labels["title_a"], loc="left", fontweight="bold")


def draw_density(ax, phases, reference, pulse_times, focal, labels):
    """Show the two original KDEs and the reference-defined focal phases."""
    kappa = 18
    angles = np.linspace(-np.pi, np.pi, 721)
    density = np.exp(kappa * np.cos(angles[None, :, None] - phases[:2, None, :]))
    density = density.mean(axis=-1) / (2 * np.pi * np.i0(kappa))
    for curve, t, color, style in zip(
        density, pulse_times[:2], DENSITY_TIMES, ("-", "--")
    ):
        ax.plot(angles, curve, color=color, linestyle=style, lw=1.55, label=f"$t={t:g}$")

    ax.axhline(0, color=GRID, lw=.9, zorder=0)
    for level, t, phase, group in zip((-.105, -.250), pulse_times[:2], phases[:2], reference[:2]):
        ax.axhline(level, color=GRID, lw=.8, zorder=0)
        ax.text(-np.pi + .04, level, f"$t={t:g}$", color=INK, fontsize=8,
                va="center")
        for key in np.unique(group[focal]):
            members = focal & (group == key)
            values = np.sort(phase[members])
            jitter = np.tile([0, -.013, .013], (len(values) + 2) // 3)[:len(values)]
            ax.scatter(values, level + jitter, s=12, c=CORE, linewidths=0, zorder=3)
            ax.text(circular_mean(values), level + .025, str(len(values)), color=CORE,
                    fontsize=8.5, fontweight="bold", ha="center", va="bottom")

    ax.scatter([], [], s=16, c=CORE, linewidths=0, label=labels["focal_reference"])
    ax.set(xlim=(-np.pi, np.pi), ylim=(-.290, .64), ylabel=labels["density"],
           yticks=(0, .25, .5), xticks=np.linspace(-np.pi, np.pi, 5),
           xticklabels=(r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"),
           xlabel=labels["phase"])
    ax.set_title(labels["title_b"], loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, borderaxespad=.3, ncols=3, fontsize=8,
              handlelength=2.1, columnspacing=1.5)


def draw_flow(ax, assignments, phases, pulse_times, population_slice, origins, labels):
    """Follow the population IDs, colored by first-pulse reference group."""
    population = assignments[:, population_slice]
    initial = population[0]
    origin_counts = np.bincount(origins)[1:]
    first_groups = [
        int(np.unique(initial[(origins == origin) & (initial > 0)]).item())
        for origin in ORIGIN_COLORS
    ]
    assert len(set(first_groups)) == 2
    if np.any(initial == 0):
        first_groups.append(0)

    group_orders = [first_groups]
    for frame, full_frame, phase in zip(population[1:], assignments[1:], phases[1:]):
        present = np.unique(frame[frame > 0])
        order = sorted(present, key=lambda group: circular_mean(phase[full_frame == group]))
        if np.any(frame == 0):
            order.append(0)
        group_orders.append(order)

    node_counts = []
    starts = []
    for frame, groups in zip(population, group_orders):
        counts = {
            group: tuple(int(np.count_nonzero((frame == group) & (origins == origin)))
                         for origin in ORIGIN_COLORS)
            for group in groups
        }
        assert np.array_equal(np.asarray(list(counts.values())).sum(axis=0), origin_counts)
        node_counts.append(counts)
        positions = {}
        top = 0
        for group, members in counts.items():
            for origin, count in zip(ORIGIN_COLORS, members):
                positions[group, origin] = top
                top += count
            top += 3.10
        starts.append(positions)

    node_width = .205
    for q, (left_groups, right_groups) in enumerate(zip(group_orders[:-1], group_orders[1:])):
        left, right = starts[q].copy(), starts[q + 1].copy()
        x0, x1 = q + node_width, q + 1
        n_flow = {origin: 0 for origin in ORIGIN_COLORS}
        for source in left_groups:
            for destination in right_groups:
                shared = (population[q] == source) & (population[q + 1] == destination)
                for origin, color in ORIGIN_COLORS.items():
                    count = int(np.count_nonzero(shared & (origins == origin)))
                    if count == 0:
                        continue
                    y0, y1 = left[source, origin], right[destination, origin]
                    left[source, origin] += count
                    right[destination, origin] += count
                    n_flow[origin] += count
                    vertices = [
                        (x0, y0), (x0 + .32, y0), (x1 - .32, y1), (x1, y1),
                        (x1, y1 + count), (x1 - .32, y1 + count),
                        (x0 + .32, y0 + count), (x0, y0 + count), (x0, y0),
                    ]
                    ax.add_patch(PathPatch(PlotPath(vertices, RIBBON_CODES),
                                           facecolor=color, edgecolor="white",
                                           linewidth=.37, alpha=.43))
        assert list(n_flow.values()) == origin_counts.tolist()
        for end, pulse in ((left, q), (right, q + 1)):
            for group, members in node_counts[pulse].items():
                for origin, count in zip(ORIGIN_COLORS, members):
                    assert end[group, origin] == starts[pulse][group, origin] + count

    for q, counts in enumerate(node_counts):
        for group, members in counts.items():
            for (origin, color), count in zip(ORIGIN_COLORS.items(), members):
                if count == 0:
                    continue
                top = starts[q][group, origin]
                ax.add_patch(Rectangle((q, top), node_width, count, facecolor=color,
                                       edgecolor="white", linewidth=.55, zorder=3))
                if group:
                    letter = "A" if origin == 1 else "B"
                    ax.text(q + node_width / 2, top + count / 2, f"{letter} {count}",
                            ha="center", va="center", fontsize=8.5,
                            fontweight="bold", color="white", zorder=4)
            # One outline encloses every initial-group block in this current core.
            top = starts[q][group, 1]
            size = sum(members)
            ax.add_patch(Rectangle(
                (q, top), node_width, size, fill=False,
                edgecolor=INK if group else BACKGROUND,
                linewidth=1.0 if group else .8, zorder=3.8,
            ))
            if group == 0:
                tag = HPacker(children=[
                    TextArea("BG  ", textprops={"color": BACKGROUND, "size": 7.5, "weight": "bold"}),
                    TextArea(f"A {members[0]}", textprops={
                        "color": ORIGIN_COLORS[1], "size": 7.5, "weight": "bold"
                    }),
                    TextArea(" + ", textprops={"color": INK, "size": 7.5}),
                    TextArea(f"B {members[1]}", textprops={
                        "color": ORIGIN_COLORS[2], "size": 7.5, "weight": "bold"
                    }),
                ], align="center", pad=0, sep=0)
                ax.add_artist(AnnotationBbox(
                    tag, (q + node_width / 2, top + size + .75),
                    frameon=False, box_alignment=(.5, 1), pad=0,
                ))

    ax.set(xlim=(-.12, len(assignments) - .68), ylim=(62.8, -1),
           yticks=[], xticks=np.arange(len(assignments)) + node_width / 2,
           xticklabels=[f"{t:g}" for t in pulse_times], xlabel=labels["pulse_time"])
    ax.spines["left"].set_visible(False)
    ax.set_title(labels["title_c"], loc="left", fontweight="bold")
    ax.legend(handles=[
        Patch(facecolor=color, label=labels[key])
        for color, key in zip(ORIGIN_COLORS.values(), ("origin_a", "origin_b"))
    ], ncols=2, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.11),
        borderaxespad=0, fontsize=7.7, handlelength=.85, columnspacing=.8)

    return [list(counts.values()) for counts in node_counts]


LABELS = {
    "population": "Population", "model_time": "Model time",
    "pulse_time": "Selected pulse time", "phase": "Phase angle (rad)",
    "title_a": "(a) Recurring synchrony pulses",
    "title_b": "(b) Phase densities and the same {count} IDs",
    "title_c": "(c) KDE assignments of 50 IDs in population {population}",
    "density": "Phase density", "focal_reference": "Group A (reference counts)",
    "origin_a": "First-pulse group A", "origin_b": "First-pulse group B",
}


def population_one_style():
    return {
        'font.family': 'DejaVu Sans',
        'font.size': 9, 'axes.titlesize': 10.2, 'axes.labelsize': 9,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#87949F', 'axes.linewidth': .7,
        'text.color': INK, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'pdf.fonttype': 42, 'axes.unicode_minus': False,
    }



def render_population(population, data, destination):
    labels = LABELS.copy()
    cells = slice(50 * (population - 1), 50 * population)
    assignments = data["peak_labels"]
    reference = data["reference_labels"]
    phases = data["phases"]
    pulse_times = data["pulse_times"]
    indices = np.searchsorted(data["times"], pulse_times)
    np.testing.assert_array_equal(data["times"][indices], pulse_times)
    initial = reference[0, cells]
    origins = np.where(initial == initial[0], 1, 2)
    focal = np.zeros(phases.shape[1], dtype=bool)
    focal[cells] = origins == 1

    expected_ref, expected_kde = EXPECTED_FOCAL_COUNTS[population]
    assert sorted(np.unique(reference[1, focal], return_counts=True)[1]) == expected_ref
    assert sorted(np.unique(assignments[1, focal], return_counts=True)[1]) == expected_kde
    if population == 1:
        labels["title_b"] = "(a) Similar densities, redistributed members"
        labels["title_c"] = "(b) The same oscillator IDs across pulses"
        style = population_one_style()
    else:
        labels["title_b"] = labels["title_b"].format(count=int(focal.sum()))
        labels["title_c"] = labels["title_c"].format(population=population)
        style = {
            "font.family": "DejaVu Sans",
            "font.size": 8.5, "axes.titlesize": 10.2, "axes.spines.top": False,
            "axes.spines.right": False, "pdf.fonttype": 42, "axes.unicode_minus": False,
            "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
            "xtick.color": INK, "ytick.color": INK,
        }

    with plt.rc_context(style):
        if population == 1:
            fig = plt.figure(figsize=(7.1, 4.9))
            grid = fig.add_gridspec(2, 1, height_ratios=(1.10, 1.35), left=.09,
                                    right=.98, top=.91, bottom=.10, hspace=.62)
        else:
            fig = plt.figure(figsize=(7.25, 6.30), layout="constrained")
            grid = fig.add_gridspec(3, 1, height_ratios=(.94, 1.43, 1.67), hspace=.09)
            draw_pulses(fig.add_subplot(grid[0]), data, indices, pulse_times, labels)
        draw_density(fig.add_subplot(grid[-2]), phases, reference, pulse_times, focal, labels)
        counts = draw_flow(fig.add_subplot(grid[-1]), assignments, phases, pulse_times,
                           cells, origins, labels)
        assert counts == EXPECTED_FLOW_COUNTS[population]
        path = destination / ("figure2.pdf" if population == 1 else "figureC1.pdf")
        fig.savefig(path, facecolor="white", metadata={"CreationDate": None})
        plt.close(fig)


def render_all(output):
    """Read the selected peaks from src.adaptive.run and reconstruct the plotted panels."""
    output = Path(output)
    destination = output / "figures"
    destination.mkdir(exist_ok=True, parents=True)
    with np.load(output / "adaptive" / "run1_cores.npz") as peaks:
        data = {
            "phases": np.angle(np.exp(1j * peaks["phase"][:5])),
            "pulse_times": peaks["times"][:5],
            "peak_labels": peaks["labels"][:5],
            "reference_labels": peaks["reference_labels"][:5],
        }
    trajectory = adaptive.DATA / "adaptive_b0.41_0.41_seed1103_T20000_h0.20.npz"
    with np.load(trajectory) as raw:
        times = raw["times"]
        selected, r2 = adaptive.selected_peaks(times, raw["theta"])
        np.testing.assert_array_equal(times[selected[:5]], data["pulse_times"])
        shown = (times >= 1000) & (times <= data["pulse_times"][-1] + 100)
        data.update(times=times[shown], r2=r2[shown])
    with plt.rc_context(plt.rcParamsDefault):
        for population in (1, 2):
            render_population(population, data, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=adaptive.ROOT / "results",
                        help="Output directory from a previous src.adaptive or reproduce.py run")
    render_all(parser.parse_args().output)
