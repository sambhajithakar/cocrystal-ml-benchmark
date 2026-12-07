"""Explicit verification of the guarantees each evaluation protocol claims.

Every claim the manuscript makes about what a protocol guarantees is checked
here against the splits the pipeline actually produces, and the result is
written as a report with one boolean per claim. Nothing is asserted that is not
computed.

Usage:
    python3 verify_protocol_integrity.py --table ../results/ccgnet_pairs_smiles.tab \
        --outdir ../results/revision
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import revision_analysis as ra


def prepare(table: str):
    """Rebuild the frame, features and groups exactly as revision_analysis does."""
    import full_analysis as base
    import descriptors as desc
    frame = ra.add_anchor_order_invariant(base.load_pairs(table))
    X = desc.featurise(frame, include_fingerprints=True)
    frame = frame.loc[X.index].reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = frame["label"].to_numpy()
    groups = frame["anchor_smiles"].to_numpy()
    frame["total_heavy_atoms"] = (X["d_heavy_atoms"] + X["c_heavy_atoms"]).to_numpy()
    return frame, X, y, groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    frame, X, y, groups = prepare(args.table)

    report: dict = {"n_pairs": int(len(frame)), "n_folds": args.folds}

    # ---- claim 1: order invariance of the representation -----------------
    swapped = frame[["smiles_a", "smiles_b", "label"]].rename(
        columns={"smiles_a": "smiles_b", "smiles_b": "smiles_a"})
    swapped = ra.add_anchor_order_invariant(swapped)
    report["order_invariance"] = {
        "anchor_identical_after_column_swap":
            bool((frame["anchor_smiles"].to_numpy()
                  == swapped["anchor_smiles"].to_numpy()).all()),
        "n_pairs_checked": int(len(frame)),
        "note": ("The anchor is defined by occurrence count over the whole "
                 "table and not by column position, so swapping the two "
                 "component columns leaves it unchanged."),
    }

    # ---- claim 2: per-protocol molecule and pair separation --------------
    a = frame["smiles_a"].to_numpy()
    b = frame["smiles_b"].to_numpy()
    pair_key = [frozenset((x, z)) for x, z in zip(a, b)]

    per_protocol = {}
    for protocol in ("random", "anchor_held_out", "one_unseen", "both_unseen"):
        rows = []
        for k, (tr, te) in enumerate(
                ra.iter_splits(frame, y, groups, protocol, args.folds, ra.SEED), 1):
            train_mols = set(a[tr]) | set(b[tr])
            test_mols = set(a[te]) | set(b[te])
            train_pairs = {pair_key[i] for i in tr}
            test_pairs = {pair_key[i] for i in te}
            both = sum(1 for i in te if a[i] in train_mols and b[i] in train_mols)
            one = sum(1 for i in te
                      if (a[i] in train_mols) ^ (b[i] in train_mols))
            neither = sum(1 for i in te
                          if a[i] not in train_mols and b[i] not in train_mols)
            rows.append({
                "fold": k,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "shared_molecules": int(len(train_mols & test_mols)),
                "shared_unordered_pairs": int(len(train_pairs & test_pairs)),
                "test_pairs_both_components_seen": int(both),
                "test_pairs_one_component_seen": int(one),
                "test_pairs_neither_component_seen": int(neither),
            })
        df = pd.DataFrame(rows)
        per_protocol[protocol] = {
            "folds": rows,
            "max_shared_molecules_over_folds": int(df["shared_molecules"].max()),
            "max_shared_unordered_pairs_over_folds":
                int(df["shared_unordered_pairs"].max()),
            "every_fold_has_zero_shared_pairs":
                bool((df["shared_unordered_pairs"] == 0).all()),
            "every_fold_has_zero_shared_molecules":
                bool((df["shared_molecules"] == 0).all()),
            "every_test_pair_has_neither_component_seen":
                bool((df["test_pairs_both_components_seen"] == 0).all()
                     and (df["test_pairs_one_component_seen"] == 0).all()),
        }
    report["per_protocol"] = per_protocol

    report["summary"] = {
        "component_disjoint_zero_molecular_overlap":
            per_protocol["both_unseen"]["every_fold_has_zero_shared_molecules"],
        "component_disjoint_every_test_pair_fully_unseen":
            per_protocol["both_unseen"][
                "every_test_pair_has_neither_component_seen"],
        "no_protocol_shares_an_unordered_pair_between_train_and_test":
            all(v["every_fold_has_zero_shared_pairs"]
                for v in per_protocol.values()),
        "one_unseen_shares_molecules_by_construction":
            not per_protocol["one_unseen"]["every_fold_has_zero_shared_molecules"],
    }

    out = f"{args.outdir}/protocol_integrity_report.json"
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report["summary"], indent=2))
    print(f"[written] {out}")


if __name__ == "__main__":
    main()
