"""Render the revision's figures from the deposited result files.

Three figures survive the revision. Each shows a relationship that a table of
the same numbers does not convey; the figures that replotted table rows in the
first submission are gone, which is what reviewer 1 point 6 and reviewer 3
minor point 2 ask for.

  Figure 1  observed enrichment against the ceiling the base rate imposes,
            for three public tables at four cut depths
  Figure 2  calibration under the component-disjoint protocol
  Figure 3  balanced accuracy and MCC against the decision threshold

Usage:
    python3 make_revision_figures.py --results ../results/revision \
        --outdir ../results/revision/figures
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Print-safe: distinguishable in colour, in greyscale and to a colour-blind
# reader, because each series also carries its own marker and line style.
SERIES = [
    ("#1f6fb4", "o", "-"),
    ("#117a65", "s", "--"),
    ("#8c5a0e", "^", ":"),
]
CUTS = ["1pct", "5pct", "10pct", "50pct"]
CUT_LABEL = ["Top 1%", "Top 5%", "Top 10%", "Top 50%"]
DATASET_LABEL = {
    "energetic_cocrystals": "Energetic\nco-crystals",
    "energetic_cocrystals_fully_unseen_subset": "Energetic,\nnovel pairs only",
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6,
        "grid.linewidth": 0.4, "grid.alpha": 0.35, "lines.linewidth": 1.2,
        "savefig.bbox": "tight", "savefig.dpi": 600,
    })


def save(fig, outdir: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    plt.close(fig)
    print(f"[figure] {name}")


def figure_enrichment(res: str, outdir: str) -> None:
    """Observed enrichment inside the headroom its base rate allows.

    Each light bar runs from 1 (no enrichment) to the ceiling the base rate
    imposes at that cut; the marker is what was observed. The point a table of
    the same numbers does not make at a glance is that the bars differ in
    length by more than an order of magnitude, so an observed value cannot be
    read without the bar it sits in.
    """
    ext = pd.read_csv(f"{res}/external_datasets.csv").set_index("dataset")
    main = pd.read_csv(f"{res}/protocol_comparison.csv")
    main = main[(main["protocol"] == "both_unseen")
                & (main["feature_set"] == "physics+structural")].iloc[0]

    # The distributed held-out test set, evaluated under the partition its own
    # authors published rather than against a model trained on a table that
    # contains it. The resubstitution row is deliberately not plotted.
    with open(f"{res}/published_split_report.json") as fh:
        published = json.load(fh)["trained_on_published_cv_only"]

    rows = [("Main table,\ncomponent-disjoint", main),
            ("Distributed\ntest set", published)]
    rows += [(DATASET_LABEL[k], ext.loc[k]) for k in DATASET_LABEL]

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    width = 0.19
    for j, c in enumerate(CUTS):
        offset = (j - 1.5) * width
        shade = str(0.86 - 0.14 * j)
        for i, (_, row) in enumerate(rows):
            ceiling = float(row[f"enrichment_ceiling_top{c}"])
            observed = float(row[f"enrichment_top{c}"])
            ax.bar(i + offset, ceiling - 1.0, bottom=1.0, width=width * 0.86,
                   color=shade, edgecolor="#4d4d4d", linewidth=0.4,
                   label=CUT_LABEL[j] if i == 0 else None, zorder=2)
            if observed >= 1.0:
                ax.plot([i + offset], [observed], marker="o", markersize=4.0,
                        color="#b3261e", zorder=4)
            else:
                # At or below the no-enrichment line, so there is no position
                # for a filled marker inside the bar. An open marker sits on
                # the line with the value beside it, because omitting it would
                # read as a missing measurement rather than a value of zero.
                ax.plot([i + offset], [1.0], marker="o", markersize=4.0,
                        markerfacecolor="white", markeredgecolor="#b3261e",
                        markeredgewidth=0.9, zorder=4)
                ax.annotate(f"{observed:.2f}", xy=(i + offset, 1.0),
                            xytext=(0, 7), textcoords="offset points",
                            fontsize=6.5, color="#b3261e", ha="center",
                            zorder=5,
                            bbox=dict(boxstyle="square,pad=0.12", fc="white",
                                      ec="none"))
    ax.axhline(1.0, color="#777777", linewidth=0.6)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{name}\np = {float(row['base_rate']):.3f}"
                        for name, row in rows], fontsize=7.5)
    ax.set_ylabel("Enrichment factor")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.grid(axis="y")
    ax.set_ylim(0.9, 26)
    handles, labels = ax.get_legend_handles_labels()
    marker = plt.Line2D([], [], color="#b3261e", marker="o", linestyle="none",
                        markersize=4.0)
    ax.legend(handles + [marker], labels + ["observed"], frameon=False,
              ncol=5, fontsize=7.5, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), columnspacing=1.1,
              handletextpad=0.5)
    ax.annotate("bars: attainable range, 1 to the ceiling set by the base rate",
                xy=(0.5, -0.30), xycoords="axes fraction", fontsize=7,
                color="#555555", ha="center")
    save(fig, outdir, "figure1_enrichment_against_ceiling")


def figure_calibration(res: str, outdir: str) -> None:
    """Predicted against observed, component-disjoint protocol.

    What the table of the same ten rows does not show: where the mass of
    predictions sits. The model is calibrated where almost all its predictions
    are, and wrong in the middle of the range, which is the whole explanation
    of high top-decile precision at modest balanced accuracy.
    """
    d = pd.read_csv(f"{res}/calibration.csv")
    d = d[d["protocol"] == "both_unseen"]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=0.7, linestyle="--",
            label="perfect calibration")
    sizes = 5 + 95 * (d["n"] / d["n"].max())
    ax.plot(d["mean_predicted"], d["observed_positive_rate"],
            color=SERIES[0][0], linewidth=1.0, zorder=2)
    ax.scatter(d["mean_predicted"], d["observed_positive_rate"], s=sizes,
               color=SERIES[0][0], zorder=3, label="held-out predictions")
    top = d.iloc[-1]
    ax.annotate(f"{int(top['n'])} pairs", xy=(top["mean_predicted"],
                top["observed_positive_rate"]), xytext=(-8, -24),
                textcoords="offset points", fontsize=7, ha="right")
    worst = d.loc[(d["mean_predicted"] - d["observed_positive_rate"]).idxmax()]
    ax.annotate(f"{int(worst['n'])} pairs", xy=(worst["mean_predicted"],
                worst["observed_positive_rate"]), xytext=(6, -2),
                textcoords="offset points", fontsize=7)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid()
    ax.legend(frameon=False, loc="upper left")
    ax.annotate("marker area: pairs in the bin", xy=(0.03, 0.72),
                xycoords="axes fraction", fontsize=7, color="#555555")
    save(fig, outdir, "figure2_calibration")


def figure_threshold(res: str, outdir: str) -> None:
    """Two metrics against the decision threshold, component-disjoint protocol.

    The crossing is the content: balanced accuracy keeps rising where the
    Matthews coefficient has already turned over, so a threshold chosen on one
    of them is the wrong threshold for the other. Neither peaks at 0.5.
    """
    d = pd.read_csv(f"{res}/threshold_sweep.csv")
    d = d[d["protocol"] == "both_unseen"].sort_values("threshold")
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for i, (col, label) in enumerate([("balanced_acc", "Balanced accuracy"),
                                      ("mcc", "Matthews coefficient")]):
        colour, marker, dash = SERIES[i]
        ax.plot(d["threshold"], d[col], color=colour, linestyle=dash,
                marker=marker, markersize=3.4, label=label)
        best = d.loc[d[col].idxmax()]
        ax.scatter([best["threshold"]], [best[col]], s=46, facecolors="none",
                   edgecolors=colour, linewidths=1.0, zorder=4)
        ax.annotate(f"{best[col]:.3f} at {best['threshold']:.2f}",
                    xy=(best["threshold"], best[col]),
                    xytext=(0, 10 if i == 0 else -21),
                    textcoords="offset points", fontsize=7, ha="center",
                    color=colour)
    ax.axvline(0.5, color="#999999", linewidth=0.7, linestyle=":")
    ax.annotate("default", xy=(0.5, 0.02), xytext=(3, 0),
                textcoords="offset points", fontsize=7, color="#555555")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0, 1)
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower left")
    save(fig, outdir, "figure3_threshold_sensitivity")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    style()
    figure_enrichment(args.results, args.outdir)
    figure_calibration(args.results, args.outdir)
    figure_threshold(args.results, args.outdir)
    print(f"[done] figures in {args.outdir}")


if __name__ == "__main__":
    main()
