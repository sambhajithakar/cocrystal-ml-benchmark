"""Generate the ACS Table of Contents graphic for the resubmission.

ACS requirement: a single image, maximum 3.25 in wide by 1.75 in tall, at least
300 dpi, minimum 8 pt type, legible at printed size. Not a collage.

The graphic carries this version's claim: tightening the evaluation protocol to a
component-disjoint split costs performance, and how much it costs depends on the
representation. Every value is read from the measured result tables, never typed
in, so the graphic cannot drift from the manuscript. No part of it is generated
imagery.

Palette and hatching are the pair already validated for this paper
(colourblind-safe: protan dE 21.5, tritan 28.4, normal 28.2), so the two
protocols read the same way in every figure and survive greyscale.

Usage:
    python3 make_toc_graphic_revision.py --results ../results/revision \
        --outdir ../../../benchmark-paper/revision-1/figures
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

C_RANDOM = "#1F6FB2"
C_STRICT = "#C2571A"
H_STRICT = "///"
INK = "#1a1a1a"

ENSEMBLE = "grad_boost"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "text.color": INK,
    "figure.dpi": 300, "savefig.dpi": 300,
})


def read_values(results_dir: str) -> dict:
    nested = pd.read_csv(f"{results_dir}/tuned_model_families_nested.csv")
    desc = nested[nested.model == ENSEMBLE].set_index("protocol")["balanced_acc"]
    import json
    with open(f"{results_dir}/gnn_seed_summary.json") as fh:
        seeds = json.load(fh)
    ext = pd.read_csv(f"{results_dir}/external_datasets.csv").set_index("dataset")
    main = "main_table_resubstitution_do_not_interpret"
    return {
        "desc_random": float(desc["random"]),
        "desc_strict": float(desc["both_unseen"]),
        "gnn_random": float(seeds["gnn_balanced_acc_random_mean"]),
        "gnn_strict": float(seeds["gnn_balanced_acc_both_unseen_mean"]),
        "fp_random": float(seeds["fp_mlp_balanced_acc_random_mean"]),
        "fp_strict": float(seeds["fp_mlp_balanced_acc_both_unseen_mean"]),
        "base_rate": float(ext.loc[main, "base_rate"]),
        "ceiling": float(ext.loc[main, "enrichment_ceiling_top10pct"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    v = read_values(args.results)

    fig = plt.figure(figsize=(3.25, 1.75))
    fig.patch.set_facecolor("white")

    fig.text(0.035, 0.975,
             "Co-crystal formability ML:\nthe protocol decides the ranking",
             fontsize=8.5, fontweight="bold", va="top", ha="left",
             linespacing=1.15)

    ax = fig.add_axes([0.255, 0.205, 0.500, 0.540])

    rows = [("Fingerprints", v["fp_random"], v["fp_strict"]),
            ("Descriptors", v["desc_random"], v["desc_strict"]),
            ("Graph net", v["gnn_random"], v["gnn_strict"])]
    h = 0.42
    for i, (label, rnd, strict) in enumerate(rows):
        ax.barh(i - h / 2 - 0.03, rnd, h, color=C_RANDOM, edgecolor="white",
                linewidth=0.8, zorder=3,
                label="Random split" if i == 0 else None)
        ax.barh(i + h / 2 + 0.03, strict, h, color=C_STRICT, hatch=H_STRICT,
                edgecolor="white", linewidth=0.8, zorder=3,
                label="Component-disjoint" if i == 0 else None)
        ax.text(rnd + 0.02, i - h / 2 - 0.03, f"{rnd:.2f}", va="center",
                ha="left", fontsize=8, color=INK, zorder=4)
        ax.text(strict + 0.02, i + h / 2 + 0.03, f"{strict:.2f}", va="center",
                ha="left", fontsize=8, color=INK, fontweight="bold", zorder=4)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylim(2.60, -0.60)
    ax.set_xlim(0, 1.14)
    ax.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=1)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left",
              bbox_to_anchor=(-0.06, 1.0), handlelength=1.0,
              handleheight=0.9, handletextpad=0.4, columnspacing=0.8,
              borderaxespad=0.0)

    fig.text(0.035, 0.175,
             f"Balanced accuracy, 7,757 curated pairs. Hiding\n"
             f"the test molecules costs "
             f"{v['fp_random'] - v['fp_strict']:.2f}, "
             f"{v['desc_random'] - v['desc_strict']:.2f} and "
             f"{v['gnn_random'] - v['gnn_strict']:.2f}.",
             fontsize=8, color=INK, va="top", ha="left", linespacing=1.3)

    for ext in ("png", "pdf", "tif"):
        fig.savefig(f"{args.outdir}/toc_graphic.{ext}", dpi=300,
                    facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[done] TOC graphic (3.25 x 1.75 in, 300 dpi) in {args.outdir}")
    for k in ("fp_random", "fp_strict", "desc_random", "desc_strict",
              "gnn_random", "gnn_strict", "base_rate", "ceiling"):
        print(f"       {k:12s} {v[k]:.3f}")


if __name__ == "__main__":
    main()
