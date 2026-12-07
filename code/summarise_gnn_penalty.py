"""Derive the protocol penalty of the pair graph neural network and of the
descriptor families from the already written result tables, so that no
comparison between them has to be typed by hand into the manuscript.

Input : results/revision/gnn_protocol_comparison.csv
        results/revision/tuned_model_families_nested.csv
Output: results/revision/gnn_penalty_summary.json
"""
import argparse
import json

import pandas as pd


def penalty(frame: pd.DataFrame, metric: str) -> float:
    row = frame.set_index("protocol")[metric]
    return float(row["random"] - row["both_unseen"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()

    gnn = pd.read_csv(f"{args.results}/gnn_protocol_comparison.csv")
    nested = pd.read_csv(f"{args.results}/tuned_model_families_nested.csv")

    out = {
        "gnn_balanced_acc_random": float(
            gnn.set_index("protocol")["balanced_acc"]["random"]),
        "gnn_balanced_acc_both_unseen": float(
            gnn.set_index("protocol")["balanced_acc"]["both_unseen"]),
        "gnn_penalty_balanced_acc": penalty(gnn, "balanced_acc"),
        "gnn_penalty_mcc": penalty(gnn, "mcc"),
    }

    per_family = {}
    for name, block in nested.groupby("model"):
        per_family[name] = {
            "penalty_balanced_acc": penalty(block, "balanced_acc"),
            "penalty_mcc": penalty(block, "mcc"),
            "balanced_acc_both_unseen": float(
                block.set_index("protocol")["balanced_acc"]["both_unseen"]),
        }
    out["descriptor_families"] = per_family

    ensembles = ["random_forest", "extra_trees", "grad_boost"]
    out["ensemble_penalty_balanced_acc_min"] = min(
        per_family[k]["penalty_balanced_acc"] for k in ensembles)
    out["ensemble_penalty_balanced_acc_max"] = max(
        per_family[k]["penalty_balanced_acc"] for k in ensembles)
    out["best_descriptor_balanced_acc_both_unseen"] = max(
        per_family[k]["balanced_acc_both_unseen"] for k in ensembles)
    out["gnn_penalty_is_smaller_than_every_ensemble"] = bool(
        all(out["gnn_penalty_balanced_acc"]
            < per_family[k]["penalty_balanced_acc"] for k in ensembles))
    out["gnn_beats_every_ensemble_under_component_disjoint"] = bool(
        all(out["gnn_balanced_acc_both_unseen"]
            > per_family[k]["balanced_acc_both_unseen"] for k in ensembles))

    with open(f"{args.results}/gnn_penalty_summary.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
