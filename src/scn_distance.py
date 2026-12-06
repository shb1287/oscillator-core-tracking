"""Recreate the five SCN distance profiles in Figure 6.

Use the packaged numerical table for the figure alone. To recompute the table,
supply the upstream data repository as a ZIP using --coordinates. The five
full_time_trajectories/scn*_full_locs.csv files preserve the same cell order
as the phase inputs. Coordinate sources, pinned at the commit used here:
https://github.com/johnabel/scn-resynchronization-data-2016/tree/c835ba14ceabfea6407433b51b16b4613e3778c8
"""
import argparse
import csv
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .scn import DATA, ROOT
from . import core

REFERENCE = ROOT / "expected" / "phase_similarity_by_distance.csv"
COORDINATE_HASHES = (
    "93e7a9dcc30a053110711d7e1a90bba4125deaae6613e59d50020f5624efa475",
    "8d58e8d1838676edaa3b95ef639c2facfe177e51f629536efdabebbed3381fed",
    "24c7241cf991a7bd7b7df9f67a08711ef1b0301290f17ab1f90abfa8cb45300a",
    "5422f567dd009017e424bee167c2174b8528e81be3a71fd94e57dc81142ed580",
    "8560df9e486138f8f8ddea15c395fcd9c462b9fcebde1cdb7c74047c473b5613",
)
groups = ("exit", "entry", "continuous")
styles = {
    "exit": dict(color="#BA4826", marker="o"),
    "entry": dict(color="#248062", marker="^"),
    "continuous": dict(color="#156B96", marker="s", markerfacecolor="white"),
}


def derive_rows(coordinates, labels_dir=None):
    rows = []
    for scn in range(1, 6):
        filename = f"full_time_trajectories/scn{scn}_full_locs.csv"
        members = [n for n in coordinates.namelist() if n == filename or n.endswith("/" + filename)]
        if len(members) != 1:
            raise ValueError(f"Expected one {filename} in the Abel et al. archive, found {len(members)}")
        raw = coordinates.read(members[0])
        if hashlib.sha256(raw).hexdigest() != COORDINATE_HASHES[scn - 1]:
            raise ValueError(f"Coordinate file differs from the study input: {filename}")
        xy = np.loadtxt(BytesIO(raw), delimiter=",")
        with np.load(DATA / f"SCN{scn}.npz") as data:
            theta, available, hours = data["theta"], data["valid"], data["after_wash"]
            np.testing.assert_array_equal(hours, np.arange(24, 121))
            if labels_dir is None:
                labels = np.array([core.extract(th, mask) for th, mask in zip(theta, available)])
            else:
                with np.load(Path(labels_dir) / f"SCN{scn}_baseline_labels.npz") as reconstructed:
                    np.testing.assert_array_equal(reconstructed["after_wash"], hours)
                    labels = reconstructed["labels"]
            np.testing.assert_array_equal(labels, data["expected_labels"])
            if xy.shape != (theta.shape[1], 2):
                raise ValueError(f"Coordinate and phase cell counts differ in SCN{scn}")
            valid = available[[0, -1]].all(axis=0)
            phase = theta[[0, -1]][:, valid]
            history = labels[:, valid]
        xy = xy[valid]
        memberships = {
            "exit": (history[0] == 1) & (history[-1] == 0),
            "entry": (history[0] == 0) & (history[-1] == 1),
            "continuous": (history == 1).all(axis=0),
        }
        dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
        upper = np.triu_indices(len(xy), k=1)
        cuts = np.quantile(dist[upper], np.arange(1, 10) / 10)
        bins = np.searchsorted(cuts, dist, side="right")
        np.fill_diagonal(bins, -1)
        cos = np.cos(phase[:, :, None] - phase[:, None, :])
        change = cos[1] - cos[0]
        for band in range(10):
            pairs = bins == band
            median_dist = np.median(dist[pairs])
            count = pairs.sum(axis=1)
            focal_mean = np.divide((change * pairs).sum(axis=1), count,
                                   where=count > 0, out=np.full(len(xy), np.nan))
            for name, ids in memberships.items():
                contributing = ids & (count > 0)
                rows.append(dict(scn=scn, distance_bin=band+1, median_distance=median_dist,
                                 group=name, group_n=int(ids.sum()), contributing_n=int(contributing.sum()),
                                 mean_change=focal_mean[contributing].mean()))
    return rows


def draw(rows, path):
    xlabel = "Cell separation (recorded coordinate units)"
    ylabel = "Change in phase similarity"
    labels = ("Exit", "Entry", "Continuous")
    zero_label = "No change"
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        family = "Arial"
    except ValueError:
        family = "DejaVu Sans"
    ink, line, grid = "#202B34", "#84919B", "#DEE3E7"
    rc = {"font.family": family, "font.size": 8, "axes.linewidth": .65,
          "axes.unicode_minus": False, "pdf.fonttype": 42, "text.color": ink,
          "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink}
    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, 3, figsize=(6.65, 3.52), sharex=True, sharey=True)
        fig.subplots_adjust(left=.107, right=.99, bottom=.135, top=.917, wspace=.19, hspace=.57)
        for i, ax in enumerate(axs.flat[:5], start=1):
            record = [row for row in rows if int(row["scn"]) == i]
            ns = []
            ax.set_xlim(0, 510)
            ax.set_ylim(-.535, .263)
            ax.set_xticks([0, 100, 200, 300, 400, 500])
            ax.set_yticks([-.4, -.2, 0, .2])
            ax.tick_params(labelsize=7.1, length=2.2, width=.65, pad=2,
                           labelbottom=True, labelleft=(i in (1, 4)))
            ax.grid(axis="y", color=grid, linewidth=.55, zorder=0)
            ax.axhline(0, color=line, linewidth=.85, linestyle=(0, (3, 2)), zorder=2)
            ax.spines[["top", "right"]].set_visible(False)
            for location in ("left", "bottom"):
                ax.spines[location].set_color(line)
            for name in groups:
                rr = sorted((r for r in record if r["group"] == name), key=lambda r: int(r["distance_bin"]))
                ns.append(str(rr[0]["group_n"]))
                ax.plot([float(r["median_distance"]) for r in rr], [float(r["mean_change"]) for r in rr],
                        linewidth=1.45, markersize=3.7, markeredgewidth=.95, zorder=3, **styles[name])
            ax.set_title(f"SCN{i}", fontsize=9.5, weight="bold", loc="left", pad=3)
            ax.set_title(" / ".join(ns), fontsize=7.1, loc="right", color="#424E59", pad=3)
        legend = axs.flat[5]
        legend.axis("off")
        handles = [Line2D([], [], linewidth=1.5, markersize=4.5, **styles[g]) for g in groups]
        handles.append(Line2D([], [], color=line, linewidth=.9, linestyle=(0, (3, 2))))
        legend.legend(handles, [*labels, zero_label], fontsize=8.5, frameon=False, loc="center left",
                      handlelength=1.9, labelspacing=.65, borderaxespad=.3)
        fig.text(.545, .006, xlabel, ha="center", va="bottom", fontsize=9)
        fig.text(.012, .52, ylabel, ha="left", va="center", rotation=90, fontsize=9)
        fig.savefig(path, metadata={"Title": f"Figure 6 — {ylabel}"})
        plt.close(fig)


def run(output, coordinates=None, labels_dir=None):
    """Write figure6.pdf; a coordinate archive also rebuilds and checks its source table."""
    output = Path(output)
    if labels_dir is not None and coordinates is None:
        raise ValueError("Supply --coordinates when providing reconstructed labels")
    with REFERENCE.open(newline="", encoding="utf-8") as stream:
        reference = list(csv.DictReader(stream))
    if coordinates is None:
        rows = reference
    else:
        with ZipFile(coordinates) as raw:
            rows = derive_rows(raw, labels_dir)
        if len(rows) != len(reference) or len(rows) != 150:
            raise ValueError("Expected 150 rows (five explants, ten bins, three groups)")
        for row, expected in zip(rows, reference):
            for field in ("scn", "distance_bin", "group", "group_n", "contributing_n"):
                if str(row[field]) != expected[field]:
                    raise ValueError(f"Unexpected {field} in row {row}")
            for field in ("median_distance", "mean_change"):
                np.testing.assert_allclose(row[field], float(expected[field]), atol=1e-12, rtol=0)
    output.mkdir(parents=True, exist_ok=True)
    if coordinates is not None:
        with (output / REFERENCE.name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(reference[0]))
            writer.writeheader()
            writer.writerows(rows)
    draw(rows, output / "figure6.pdf")
    return {"rows": len(rows), "coordinates_recomputed": coordinates is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/figure6"))
    parser.add_argument("--coordinates", type=Path, help="ZIP of the pinned SCN data repository")
    parser.add_argument("--labels-dir", type=Path, help="SCN baseline labels written by src.scn")
    args = parser.parse_args()
    print(run(args.output, args.coordinates, args.labels_dir))
