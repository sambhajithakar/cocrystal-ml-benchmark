#!/usr/bin/env python3
"""Aggregate the graph network's protocol penalty over repeated training runs.

Section 3.11 reported the penalty from a single training run. One run cannot
separate the effect of the representation from the variance of stochastic
optimisation, so the network is retrained with several weight initialisations
and mini-batch orders. The folds are NOT redrawn: every run uses the same
partitions as the descriptor models, so the penalties stay paired.

Reads the seed-0 run from <results>/gnn_protocol_comparison.csv and each repeat
from <results>/gnn_seeds/seed_*/gnn_protocol_comparison.csv. Writes
<results>/gnn_seed_summary.json. Also summarises the fingerprint-only network
when its result file is present.

Nothing here is typed by hand; every value is read from a result file.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def read_run(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path).set_index("protocol")
    if "random" not in frame.index or "both_unseen" not in frame.index:
        return None
    out = {}
    for metric in ("balanced_acc", "mcc", "roc_auc"):
        if metric not in frame.columns:
            continue
        out[f"{metric}_random"] = float(frame.loc["random", metric])
        out[f"{metric}_both_unseen"] = float(frame.loc["both_unseen", metric])
        out[f"penalty_{metric}"] = out[f"{metric}_random"] - out[f"{metric}_both_unseen"]
    return out


def across(runs: list[dict], key: str) -> dict:
    vals = np.array([r[key] for r in runs if key in r], dtype=float)
    return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()), "max": float(vals.max()), "n_runs": int(len(vals))}


def collect(results: str, base_name: str, seed_glob: str) -> dict | None:
    runs, seeds = [], []
    first = read_run(f"{results}/{base_name}")
    if first is not None:
        runs.append(first)
        seeds.append(0)
    for path in sorted(glob.glob(seed_glob)):
        run = read_run(path)
        if run is None:
            continue
        runs.append(run)
        seeds.append(int(os.path.basename(os.path.dirname(path)).split("_")[-1]))
    if not runs:
        return None
    out = {"n_runs": len(runs), "init_seeds": seeds,
           "per_run": {str(s): r for s, r in zip(seeds, runs)}}
    for key in ("penalty_balanced_acc", "penalty_mcc",
                "balanced_acc_random", "balanced_acc_both_unseen",
                "mcc_random", "mcc_both_unseen"):
        if any(key in r for r in runs):
            out[key] = across(runs, key)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    res = args.results

    out: dict = {}
    gnn = collect(res, "gnn_protocol_comparison.csv",
                  f"{res}/gnn_seeds/seed_*/gnn_protocol_comparison.csv")
    if gnn:
        out["pair_gnn"] = gnn
        p = gnn["penalty_balanced_acc"]
        out["gnn_penalty_balanced_acc_mean"] = p["mean"]
        out["gnn_penalty_balanced_acc_sd"] = p["sd"]
        out["gnn_penalty_balanced_acc_min"] = p["min"]
        out["gnn_penalty_balanced_acc_max"] = p["max"]
        out["gnn_runs"] = gnn["n_runs"]
        b = gnn["balanced_acc_both_unseen"]
        out["gnn_balanced_acc_both_unseen_mean"] = b["mean"]
        out["gnn_balanced_acc_both_unseen_sd"] = b["sd"]
        r = gnn["balanced_acc_random"]
        out["gnn_balanced_acc_random_mean"] = r["mean"]
        out["gnn_balanced_acc_random_sd"] = r["sd"]

    fp = collect(res, "fp_mlp_protocol_comparison.csv",
                 f"{res}/fp_mlp_seeds/seed_*/fp_mlp_protocol_comparison.csv")
    if fp:
        out["fp_mlp"] = fp
        out["fp_mlp_runs"] = fp["n_runs"]
        out["fp_mlp_penalty_balanced_acc_mean"] = fp["penalty_balanced_acc"]["mean"]
        out["fp_mlp_penalty_balanced_acc_sd"] = fp["penalty_balanced_acc"]["sd"]
        out["fp_mlp_balanced_acc_random_mean"] = fp["balanced_acc_random"]["mean"]
        out["fp_mlp_balanced_acc_random_sd"] = fp["balanced_acc_random"]["sd"]
        out["fp_mlp_balanced_acc_both_unseen_mean"] = fp["balanced_acc_both_unseen"]["mean"]
        out["fp_mlp_balanced_acc_both_unseen_sd"] = fp["balanced_acc_both_unseen"]["sd"]
        out["fp_mlp_penalty_balanced_acc_min"] = fp["penalty_balanced_acc"]["min"]
        out["fp_mlp_penalty_balanced_acc_max"] = fp["penalty_balanced_acc"]["max"]

    # The ranking inversion, checked run by run rather than on the means: does
    # the fingerprint network beat the graph network under a random split in
    # every run, and lose to it under the component-disjoint protocol in every
    # run? If both hold, a comparison made under a random split picks the other
    # representation than the strict protocol does, whichever runs are paired.
    if fp and gnn:
        out["fp_beats_gnn_under_random_in_every_run"] = bool(
            fp["balanced_acc_random"]["min"] > gnn["balanced_acc_random"]["max"])
        out["gnn_beats_fp_under_component_disjoint_in_every_run"] = bool(
            gnn["balanced_acc_both_unseen"]["min"] > fp["balanced_acc_both_unseen"]["max"])
        out["ranking_inverts_between_protocols_in_every_run"] = bool(
            out["fp_beats_gnn_under_random_in_every_run"]
            and out["gnn_beats_fp_under_component_disjoint_in_every_run"])

    # Does the graph network's penalty stay below every tree ensemble's in
    # every run? Read the ensemble penalties from the existing summary.
    pen = f"{res}/gnn_penalty_summary.json"
    if os.path.exists(pen) and gnn:
        with open(pen) as fh:
            prev = json.load(fh)
        worst = max(v["penalty_balanced_acc"] for k, v in prev["descriptor_families"].items()
                    if k in ("random_forest", "extra_trees", "grad_boost"))
        best_ens = min(v["penalty_balanced_acc"] for k, v in prev["descriptor_families"].items()
                       if k in ("random_forest", "extra_trees", "grad_boost"))
        out["ensemble_penalty_balanced_acc_min"] = best_ens
        out["ensemble_penalty_balanced_acc_max"] = worst
        out["gnn_penalty_below_every_ensemble_in_every_run"] = bool(
            gnn["penalty_balanced_acc"]["max"] < best_ens)
        out["gnn_beats_every_ensemble_under_component_disjoint_in_every_run"] = bool(
            gnn["balanced_acc_both_unseen"]["min"]
            > prev["best_descriptor_balanced_acc_both_unseen"])

    path = f"{res}/gnn_seed_summary.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, indent=2))
    print(f"[done] {path}")


if __name__ == "__main__":
    main()
