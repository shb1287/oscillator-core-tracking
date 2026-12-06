"""Render main-text Figures 1, 3 and 4 from recomputed phase assignments."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as RibbonPath
from matplotlib.patches import Patch, PathPatch, Rectangle
import numpy as np

from . import core

PACKAGE = Path(__file__).resolve().parents[1]
CORE, SECOND_CORE, TEAL = "#0072B2", "#795489", "#007E69"
BACKGROUND, UNAVAILABLE, INK, GRID = "#A45619", "#6B7785", "#27333D", "#DCE3E9"
CORE_COLORS = {1: CORE, 2: "#AD3B4F", 3: SECOND_CORE, 4: TEAL}
CAP_OPACITY = .24
TICKS = np.arange(24, 121, 24)
STATES = (-1, 0, 1)
STATE_COLORS = {-1: UNAVAILABLE, 0: BACKGROUND, 1: CORE}
RIBBON_CODES = (
    RibbonPath.MOVETO, RibbonPath.CURVE4, RibbonPath.CURVE4, RibbonPath.CURVE4,
    RibbonPath.LINETO, RibbonPath.CURVE4, RibbonPath.CURVE4, RibbonPath.CURVE4,
    RibbonPath.CLOSEPOLY,
)


def method_inputs(results):
    with np.load(results / "adaptive/run1_cores.npz") as pulse:
        if pulse["times"][0] != 1056:
            raise ValueError("Unexpected first pulse for adaptive run 1")
        phases = np.angle(np.exp(1j * pulse["phase"][0]))
        reference_labels = pulse["labels"][0]
    labels, details = core.extract(phases, return_details=True)
    cores = []
    # Snapshot-local core IDs are arbitrary. Figure 1 numbers the two positive-
    # phase peaks first. Relabel only after matching the actual member IDs.
    display_ids = {1: 3, 2: 4, 3: 1, 4: 2}
    for region in details["cores"]:
        members = np.flatnonzero(labels == region["label"])
        matching = [g for g in np.unique(reference_labels[members])
                    if g > 0 and np.array_equal(np.flatnonzero(reference_labels == g), members)]
        if len(matching) != 1:
            raise ValueError("Core memberships disagree after phase wrapping")
        cores.append((display_ids[int(matching[0])], region, members))
    if [len(members) for _, _, members in cores] != [25, 30, 25, 16]:
        raise ValueError("Unexpected core sizes at t=1056")
    return phases, core.GRID_X, details["density"], cores


def method_figure(dest, phases, grid, density, cores):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })
    fig, ax = plt.subplots(figsize=(7.4, 3.55))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.967, bottom=0.245)
    ax.axhline(0, color=GRID, linewidth=0.8, zorder=0)
    grid_step = 2 * np.pi / len(grid)

    for core_id, core, members in cores:
        color = CORE_COLORS[core_id]
        left = grid[0] + core["left_grid"] * grid_step
        right = grid[0] + core["right_grid"] * grid_step
        level = core["core_level"]
        interior = (grid > left) & (grid < right)
        cap_x = np.concatenate(([left], grid[interior], [right]))
        cap_y = np.concatenate(([level], density[interior], [level]))
        ax.fill_between(cap_x, level, cap_y, color=color, alpha=CAP_OPACITY, linewidth=0)
        ax.vlines([left, right], 0, level, colors=color, linestyles=":", linewidth=0.65, alpha=0.62)
        ax.hlines(level, left, right, colors=color, linewidth=1.8, zorder=4)
        ax.vlines(phases[members], -0.04, -0.014, colors=color, linewidth=0.8)
        ax.text(
            core["peak_phase"], core["peak_height"] + 0.027,
            rf"$C_{{{core_id}}}$ ({len(members)})",
            ha="center", va="bottom", color=color,
        )

    ax.plot(np.append(grid, np.pi), np.append(density, density[0]), color=INK, linewidth=1.65)
    ax.set(
        xlim=(-np.pi, np.pi), ylim=(-0.05, 0.56),
        xlabel="Phase (rad)", ylabel="Circular density",
        xticks=np.linspace(-np.pi, np.pi, 5),
        xticklabels=(r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"),
        yticks=np.arange(0, 0.6, 0.1),
    )

    legend_handles = [
        Line2D([0], [0], color=INK, linewidth=1.65, label="Circular KDE"),
        Patch(facecolor=CORE, alpha=CAP_OPACITY, label="Core phase range"),
        Line2D([0], [0], color=CORE, linewidth=1.8, label="Core density level"),
        Line2D([0], [0], color=CORE, linestyle="none", marker="|",
               markersize=9, markeredgewidth=1.2, label="Member phase"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.54, 0.036),
               ncols=4, frameon=False, fontsize=9, columnspacing=1.45, handlelength=1.8)
    fig.savefig(dest / "figure1.pdf")
    plt.close(fig)

def path_style():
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

def path_figure(results, dest):
    with (results / "adaptive/summary.json").open(encoding="utf-8") as stream:
        path = json.load(stream)["longest_initial_path"]
    curve = path["trajectory"]
    x = np.array([row["elapsed"] for row in curve])
    current = np.array([row["current_fraction"] for row in curve])
    persistent = np.array([row["persistent_fraction"] for row in curve])
    with plt.rc_context(path_style()):
        fig, ax = plt.subplots(figsize=(5.35,1.75))
        fig.subplots_adjust(left=.13, right=.98, top=.78, bottom=.30)
        ax.plot(x, current, color=CORE, lw=1.5, marker="o", markersize=4,
                label="Currently in the path")
        ax.plot(x, persistent, color=SECOND_CORE, lw=1.5, ls="--", marker="s", markersize=3.6,
                label=r"Persistent $P_\pi(t)$")
        for field, y, color in [("initial_current", current[-1], CORE), ("persistent", persistent[-1], SECOND_CORE)]:
            ax.annotate(f"{curve[-1][field]}/{path['initial_size']}", (x[-1], y),
                        xytext=(8, 0 if y else 6), textcoords="offset points", ha="left",
                        va="center" if y else "bottom", fontsize=8, color=color)
        ax.set(xlim=(-160, 6000), ylim=(-.065, 1.1), xticks=(0, 2000, 4000, 6000), yticks=(0, .5, 1),
               xlabel="Model time since the initial peak", ylabel="Fraction of\ninitial members")
        ax.set_title(f"Longest initial path: run {path['run']} / C{path['initial_core']}",
                     loc="left", fontweight="bold", fontsize=9.3, pad=13)
        ax.legend(loc="upper right", fontsize=7.7, frameon=False, borderpad=.1, handlelength=1.8)
        ax.grid(color=GRID, lw=.65)
        ax.set_axisbelow(True)
        fig.savefig(dest / "figure3.pdf", facecolor="white", bbox_inches="tight", pad_inches=.025)
        plt.close(fig)

def draw_alluvial(ax, labels):
    font_scale = 1.12
    # Every band follows cells with the same complete sequence of displayed states.
    paths, counts = np.unique(labels.T, axis=0, return_counts=True)
    n_columns = paths.shape[1]
    starts = np.empty((n_columns, len(paths)))
    nodes = []
    gap, half_width = 13, .085
    for q in range(n_columns):
        y = 0
        for state in STATES:
            selected = np.flatnonzero(paths[:, q] == state)
            size = counts[selected].sum()
            if size:
                nodes.append((q, state, y, size))
            for band in selected:
                starts[q, band] = y
                y += counts[band]
            y += gap
        assert y - len(STATES) * gap == labels.shape[1] == counts.sum()

    for q in range(n_columns - 1):
        x0, x1 = q + half_width, q + 1 - half_width
        for band in np.argsort(-counts):
            lo0, lo1 = starts[q:q+2, band]
            hi0, hi1 = lo0 + counts[band], lo1 + counts[band]
            turn = .37
            vertices = [
                (x0, lo0), (x0 + turn, lo0), (x1 - turn, lo1), (x1, lo1),
                (x1, hi1), (x1 - turn, hi1), (x0 + turn, hi0), (x0, hi0), (x0, lo0),
            ]
            ax.add_patch(PathPatch(RibbonPath(vertices, RIBBON_CODES), edgecolor="none",
                                   facecolor=STATE_COLORS[paths[band, 0]], alpha=.43))

    for q in range(n_columns):
        for band, size in enumerate(counts):
            ax.add_patch(Rectangle((q-half_width, starts[q, band]), 2*half_width, size,
                                   facecolor=STATE_COLORS[paths[band, 0]], linewidth=0, zorder=3))
    for q, state, y, size in nodes:
        ax.add_patch(Rectangle((q-half_width, y), 2*half_width, size,
                               fill=False, edgecolor="white", linewidth=.45, zorder=4))
        name = {-1: "U", 0: "BG", 1: "Core"}[state]
        ax.text(q + half_width + .04, y + size/2, f"{name} {size}", va="center",
                fontsize=7.5 * font_scale, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": .92})

    ax.set(xlim=(-.13, 4.66), ylim=(-15, 477), yticks=[], xticks=np.arange(n_columns),
           xticklabels=[f"+{t}" for t in TICKS], xlabel="Time after TTX washout (h)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=2.5)
    ax.set_title("(b) The same cells can change assignments", loc="left", fontweight="bold", pad=7)
    tick_labels = ax.get_xticklabels()
    for label, color in ((tick_labels[0], CORE), (tick_labels[-1], TEAL)):
        label.set_color(color)
        label.set_fontweight("bold")
    ax.legend(
        handles=[Patch(facecolor=STATE_COLORS[state], label=("Initial U", "Initial BG", "Initial core")[i])
                 for i, state in reversed(list(enumerate(STATES)))],
        ncols=3, loc="upper right", bbox_to_anchor=(1, 1.165), frameon=False,
        fontsize=8 * font_scale, handlelength=1.05, columnspacing=.85, borderaxespad=0,
    )

def scn_style():
    return {
      'font.family':'DejaVu Sans', 'font.size':10,
      'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
      'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#7C8994',
      'axes.linewidth':.65,'text.color':INK,'axes.labelcolor':INK,
      'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'ps.fonttype':42,
      'axes.unicode_minus':False,
    }

def scn_figure(results, dest):
    with np.load(PACKAGE / "data/scn/SCN1.npz") as archive:
        phases, valid, times = archive["theta"], archive["valid"], archive["after_wash"]
    with np.load(results / "scn/SCN1_baseline_labels.npz") as extracted:
        labels = extracted["labels"]
    selected = np.searchsorted(times, TICKS)
    np.testing.assert_array_equal(times[selected], TICKS)
    displayed = labels[selected]
    counts = np.stack([(displayed == state).sum(axis=1) for state in STATES], axis=1)
    np.testing.assert_array_equal(counts, [[5,78,300], [8,91,284], [6,90,287], [0,106,277], [0,92,291]])
    with plt.rc_context(scn_style()):
        fig = plt.figure(figsize=(7.9, 5.65))
        gs = fig.add_gridspec(2, 1, left=.12, right=.96, top=.93, bottom=.10,
                              height_ratios=(.95,1.20), hspace=.50)
        ax = fig.add_subplot(gs[0])
        grid = core.GRID_X
        for q, color, ls, level in [(0, CORE, "-", -.10), (-1, TEAL, "--", -.22)]:
            rebuilt, details = core.extract(phases[q], valid[q], return_details=True)
            np.testing.assert_array_equal(rebuilt, labels[q])
            region, = details["cores"]
            mean = np.angle(np.exp(1j*phases[q,valid[q]]).sum())
            aligned = np.interp(np.angle(np.exp(1j*(grid + mean))), grid, details["density"], period=2*np.pi)
            boundaries = np.array([region["left_grid"], region["right_grid"]])
            ends = np.angle(np.exp(1j*(-np.pi + 2*np.pi*boundaries/len(grid) - mean)))
            ax.plot(np.r_[grid,np.pi], np.r_[aligned,aligned[0]], color=color, lw=1.7, ls=ls,
                    label=f"+{times[q]:.0f} h")
            ax.hlines(level, *ends, color=color, lw=2, ls=ls)
            ax.vlines(ends, level-.025, level+.025, color=color, lw=1)
        ax.set(xlim=(-np.pi,np.pi), ylim=(-.29,.98), xticks=(-np.pi,0,np.pi),
               xticklabels=(r"$-\pi$", "0", r"$\pi$"), yticks=(0,.4,.8),
               xlabel="Phase relative to the mean (rad)", ylabel=r"Density (rad$^{-1}$)")
        ax.axhline(0, color=GRID, lw=.65)
        ax.set_title("(a) Similar endpoint phase-density profiles", loc="left", fontweight="bold", pad=10)
        ax.legend(loc="upper right", frameon=False, ncols=2)
        draw_alluvial(fig.add_subplot(gs[1]), displayed)
        fig.savefig(dest / "figure4.pdf", facecolor="white")
        plt.close(fig)


def render(output):
    """Render Figures 1, 3 and 4 after running adaptive and SCN analyses."""
    results = Path(output)
    dest = results / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(plt.rcParamsDefault):
        with plt.rc_context({"pdf.fonttype": 42}):
            method_figure(dest, *method_inputs(results))
        path_figure(results, dest)
        scn_figure(results, dest)
