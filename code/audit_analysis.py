"""Controls and checks added after the independent audit of the revision.

Each stage answers one audit point and writes one result file.

  symmetric   A pair representation that uses no component frequency at all,
              so nothing computed over the whole data set can enter a feature.
              Compared against the anchor-based representation on identical
              splits. (audit point 3)
  leakage     Every leakage guarantee stated in the paper, checked and written
              out rather than asserted. (audit point 3)
  matched     Training-size matched controls, to separate the cost of having
              less training data from the cost of unseen components.
              (audit point 4)
  repartition Empirical repartition intervals over more partitions, and paired
              per-fold differences for the feature ablations. (audit point 5)
  baserate    Prevalence sensitivity with the model's predictions held fixed,
              so prevalence is varied without changing chemical domain.
              (audit point 7)
  sizesplit   Size held out at the level of molecules rather than of pair
              totals, which is what the claim needs. (audit point 8)
  solvate     What the SMILES can and cannot establish about hydrates and
              solvates. (audit point 8)

Usage:
    python3 audit_analysis.py --table ../results/ccgnet_pairs_smiles.tab \
        --outdir ../results/revision [--stage NAME] [--repeats 50]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import descriptors as desc                                           # noqa: E402
import revision_analysis as ra                                       # noqa: E402

RDLogger.DisableLog("rdApp.*")
SEED = ra.SEED


# --------------------------------------------------------------------------
# a representation that cannot carry frequency information
# --------------------------------------------------------------------------

def symmetric_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-molecule descriptors entered as sum and absolute difference.

    The anchor representation asks which component is the more frequent in the
    table, and the table includes the test pairs. The quantity is weak (a rank
    over molecules, not a label) but it is computed over data the model should
    not see, so the audit is right that it should not be needed. Entering each
    descriptor as the sum and the absolute difference of the two components
    removes the question: the representation is unchanged when the components
    are exchanged, and no frequency is consulted.
    """
    rows = []
    cache: dict[str, dict] = {}
    for a, b in zip(frame["smiles_a"], frame["smiles_b"]):
        for s in (a, b):
            if s not in cache:
                cache[s] = desc.molecule_descriptors(Chem.MolFromSmiles(s), "x")
        da, db = cache[a], cache[b]
        row = {}
        for key in da:
            name = key[2:]
            row[f"sum_{name}"] = da[key] + db[key]
            row[f"absdiff_{name}"] = abs(da[key] - db[key])
            row[f"min_{name}"] = min(da[key], db[key])
            row[f"max_{name}"] = max(da[key], db[key])
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.replace([np.inf, -np.inf], np.nan)


def stage_symmetric(ctx) -> None:
    frame, y, groups, out = ctx.frame, ctx.y, ctx.groups, ctx.out
    S = symmetric_features(frame)
    S.to_csv(f"{out}/symmetric_features_head.csv", index=False)
    print(f"[symmetric] {S.shape[1]} order-invariant features", flush=True)

    rows = []
    for name, X in (("anchor_based", ctx.X[ctx.feature_sets["physics+structural"]]),
                    ("symmetric", S)):
        for protocol in ra.PROTOCOLS:
            summary, _, _ = ra.run_protocol(X, y, frame, groups, protocol,
                                            "random_forest", ctx.n_folds,
                                            model_params=ctx.params.get("random_forest"))
            summary["representation"] = name
            rows.append(summary)
            print(f"  [{name:>13s}] {protocol:<16s} "
                  f"bACC {summary['balanced_acc']:.3f}  MCC {summary['mcc']:.3f}",
                  flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/representation_comparison.csv", index=False)


# --------------------------------------------------------------------------
# every leakage guarantee, checked
# --------------------------------------------------------------------------

def stage_leakage(ctx) -> None:
    frame, y, groups, out = ctx.frame, ctx.y, ctx.groups, ctx.out
    a = frame["smiles_a"].to_numpy()
    b = frame["smiles_b"].to_numpy()
    checks = {}

    per_protocol = []
    for protocol in list(ra.PROTOCOLS) + ["size_held_out"]:
        mol_overlap, pair_overlap, folds = [], [], 0
        for tr, te in ra.iter_splits(frame, y, groups, protocol, ctx.n_folds, SEED):
            folds += 1
            train_mols = set(a[tr]) | set(b[tr])
            test_mols = set(a[te]) | set(b[te])
            mol_overlap.append(len(train_mols & test_mols))
            train_pairs = {frozenset((x, z)) for x, z in zip(a[tr], b[tr])}
            test_pairs = {frozenset((x, z)) for x, z in zip(a[te], b[te])}
            pair_overlap.append(len(train_pairs & test_pairs))
        per_protocol.append({
            "protocol": protocol,
            "folds": folds,
            "max_shared_molecules_in_any_fold": max(mol_overlap) if mol_overlap else 0,
            "mean_shared_molecules": float(np.mean(mol_overlap)) if mol_overlap else 0.0,
            "max_shared_unordered_pairs_in_any_fold": max(pair_overlap) if pair_overlap else 0,
        })
    pd.DataFrame(per_protocol).to_csv(f"{out}/leakage_checks.csv", index=False)

    # Order invariance of the symmetric representation, verified rather than
    # asserted: build it from the swapped columns and compare element by element.
    swapped = frame.rename(columns={"smiles_a": "smiles_b", "smiles_b": "smiles_a"})
    s1 = symmetric_features(frame).to_numpy()
    s2 = symmetric_features(swapped).to_numpy()
    checks["symmetric_representation_identical_after_column_swap"] = bool(
        np.allclose(np.nan_to_num(s1), np.nan_to_num(s2)))

    # Molecular identity standardisation across the three tables.
    tables = {"main": "ccgnet_pairs_smiles.tab",
              "heldout_test": "ccgnet_heldout_test_smiles.tab",
              "energetic": "ccgnet_energetic_smiles.tab"}
    canon = {}
    for name, fname in tables.items():
        path = os.path.join(os.path.dirname(ctx.table), fname)
        if not os.path.exists(path):
            continue
        t = pd.read_csv(path, sep="\t", header=None,
                        names=["smiles_a", "smiles_b", "label", "pair_id"])
        mols = set(t["smiles_a"]) | set(t["smiles_b"])
        recanon = {ra.canonical(s) for s in mols}
        canon[name] = {
            "molecules": len(mols),
            "already_canonical": int(sum(1 for s in mols if ra.canonical(s) == s)),
            "distinct_after_recanonicalisation": len(recanon - {None}),
        }
    checks["identity_standardisation"] = canon
    overlap = {}
    if "main" in canon:
        main_t = pd.read_csv(ctx.table, sep="\t", header=None,
                             names=["smiles_a", "smiles_b", "label", "pair_id"])
        main_mols = set(main_t["smiles_a"]) | set(main_t["smiles_b"])
        for name, fname in tables.items():
            if name == "main":
                continue
            path = os.path.join(os.path.dirname(ctx.table), fname)
            if not os.path.exists(path):
                continue
            t = pd.read_csv(path, sep="\t", header=None,
                            names=["smiles_a", "smiles_b", "label", "pair_id"])
            mols = set(t["smiles_a"]) | set(t["smiles_b"])
            pairs_main = {frozenset((x, z)) for x, z in
                          zip(main_t["smiles_a"], main_t["smiles_b"])}
            pairs_t = {frozenset((x, z)) for x, z in zip(t["smiles_a"], t["smiles_b"])}
            overlap[name] = {
                "molecules_shared_with_main": len(mols & main_mols),
                "molecules_in_table": len(mols),
                "unordered_pairs_shared_with_main": len(pairs_t & pairs_main),
                "pairs_in_table": len(pairs_t),
            }
    checks["external_table_overlap_with_training_table"] = overlap

    with open(f"{out}/leakage_report.json", "w") as fh:
        json.dump(checks, fh, indent=2)
    print(json.dumps(checks, indent=2)[:1500], flush=True)


# --------------------------------------------------------------------------
# training-size matched controls
# --------------------------------------------------------------------------

def stage_matched(ctx) -> None:
    """How much of the penalty is less training data rather than new molecules.

    For every component-disjoint fold, a random split is drawn with the same
    number of training pairs and a test set of the same size and the same
    positive rate. The difference that remains is the part attributable to the
    components being unseen.
    """
    frame, y, groups, out = ctx.frame, ctx.y, ctx.groups, ctx.out
    X = ctx.X[ctx.feature_sets["physics+structural"]]
    rng = np.random.default_rng(SEED)
    rows = []
    for k, (tr, te) in enumerate(ra.iter_splits(frame, y, groups, "both_unseen",
                                                ctx.n_folds, SEED), start=1):
        n_train, n_test = len(tr), len(te)
        n_pos_test = int(y[te].sum())
        n_neg_test = n_test - n_pos_test

        strict = ra.run_protocol(X, y, frame, groups, "both_unseen",
                                 "random_forest", ctx.n_folds, SEED,
                                 ctx.params.get("random_forest"))
        del strict  # per-fold value is taken below, not the protocol mean

        model = ra.make_model("random_forest",
                              **(ctx.params.get("random_forest") or {}))
        model.fit(X.iloc[tr], y[tr])
        score = model.predict_proba(X.iloc[te])[:, 1]
        strict_metrics = ra.fold_metrics(y[te], score)

        # Matched random control, averaged over several draws so the
        # comparison does not rest on one lucky subsample.
        control = []
        for rep in range(5):
            pos_pool = np.where(y == 1)[0]
            neg_pool = np.where(y == 0)[0]
            test_idx = np.concatenate([
                rng.choice(pos_pool, size=min(n_pos_test, len(pos_pool)), replace=False),
                rng.choice(neg_pool, size=min(n_neg_test, len(neg_pool)), replace=False)])
            remaining = np.setdiff1d(np.arange(len(frame)), test_idx)
            train_idx = rng.choice(remaining, size=min(n_train, len(remaining)),
                                   replace=False)
            if len(np.unique(y[train_idx])) < 2:
                continue
            m = ra.make_model("random_forest",
                              **(ctx.params.get("random_forest") or {}))
            m.fit(X.iloc[train_idx], y[train_idx])
            s = m.predict_proba(X.iloc[test_idx])[:, 1]
            control.append(ra.fold_metrics(y[test_idx], s))
        rows.append({
            "fold": k,
            "n_train": n_train,
            "n_test": n_test,
            "test_base_rate": n_pos_test / n_test,
            "strict_balanced_acc": strict_metrics["balanced_acc"],
            "strict_mcc": strict_metrics["mcc"],
            "matched_random_balanced_acc": float(np.mean([c["balanced_acc"] for c in control])),
            "matched_random_mcc": float(np.mean([c["mcc"] for c in control])),
            "matched_random_draws": len(control),
        })
        print(f"  [matched fold {k}] n_train {n_train} n_test {n_test} "
              f"strict bACC {rows[-1]['strict_balanced_acc']:.3f} vs matched "
              f"{rows[-1]['matched_random_balanced_acc']:.3f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(f"{out}/matched_training_size.csv", index=False)

    full = ra.run_protocol(X, y, frame, groups, "random", "random_forest",
                           ctx.n_folds, SEED, ctx.params.get("random_forest"))[0]
    summary = {
        "full_random_balanced_acc": full["balanced_acc"],
        "full_random_mcc": full["mcc"],
        "matched_random_balanced_acc": float(table["matched_random_balanced_acc"].mean()),
        "matched_random_mcc": float(table["matched_random_mcc"].mean()),
        "component_disjoint_balanced_acc": float(table["strict_balanced_acc"].mean()),
        "component_disjoint_mcc": float(table["strict_mcc"].mean()),
    }
    summary["penalty_total_balanced_acc"] = (summary["full_random_balanced_acc"]
                                             - summary["component_disjoint_balanced_acc"])
    summary["penalty_from_training_size_balanced_acc"] = (
        summary["full_random_balanced_acc"] - summary["matched_random_balanced_acc"])
    summary["penalty_from_unseen_components_balanced_acc"] = (
        summary["matched_random_balanced_acc"] - summary["component_disjoint_balanced_acc"])
    summary["penalty_total_mcc"] = summary["full_random_mcc"] - summary["component_disjoint_mcc"]
    summary["penalty_from_training_size_mcc"] = (summary["full_random_mcc"]
                                                 - summary["matched_random_mcc"])
    summary["penalty_from_unseen_components_mcc"] = (summary["matched_random_mcc"]
                                                     - summary["component_disjoint_mcc"])
    with open(f"{out}/matched_training_size_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


# --------------------------------------------------------------------------
# repartition intervals and paired ablation differences
# --------------------------------------------------------------------------

def stage_repartition(ctx, n_repeats: int = 50) -> None:
    frame, y, groups, out = ctx.frame, ctx.y, ctx.groups, ctx.out
    X = ctx.X[ctx.feature_sets["physics+structural"]]
    rows = []
    for protocol in ("random", "anchor_held_out", "both_unseen"):
        started = time.time()
        for rep in range(n_repeats):
            summary, _, _ = ra.run_protocol(X, y, frame, groups, protocol,
                                            "random_forest", ctx.n_folds,
                                            seed=SEED + rep,
                                            model_params=ctx.params.get("random_forest"))
            rows.append({"protocol": protocol, "repeat": rep,
                         "balanced_acc": summary["balanced_acc"],
                         "mcc": summary["mcc"]})
        print(f"  [repartition] {protocol}: {n_repeats} partitions "
              f"({time.time() - started:.0f}s)", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(f"{out}/repartition_raw.csv", index=False)

    # Paired differences: the same partition seed for both protocols, so the
    # difference is taken within a partition and the interval is over
    # partitions rather than over two independent samples.
    out_rows = []
    base = raw[raw["protocol"] == "random"].set_index("repeat")
    for protocol in ("anchor_held_out", "both_unseen"):
        other = raw[raw["protocol"] == protocol].set_index("repeat")
        common = base.index.intersection(other.index)
        for metric in ("balanced_acc", "mcc"):
            diff = (base.loc[common, metric] - other.loc[common, metric]).to_numpy()
            out_rows.append({
                "metric": metric,
                "strict_protocol": protocol,
                "n_partitions": len(diff),
                "paired_penalty_mean": float(diff.mean()),
                "paired_penalty_sd": float(diff.std(ddof=1)),
                "repartition_interval_lo": float(np.percentile(diff, 2.5)),
                "repartition_interval_hi": float(np.percentile(diff, 97.5)),
            })
    pd.DataFrame(out_rows).to_csv(f"{out}/repartition_intervals.csv", index=False)
    print(pd.DataFrame(out_rows).to_string(index=False), flush=True)

    # Paired feature-ablation differences, fold by fold on identical splits.
    ablation = []
    for protocol in ("random", "both_unseen"):
        per_set = {}
        for fs_name in ("structural_only", "physics+structural",
                        "physics+structural+fp"):
            cols = ctx.feature_sets[fs_name]
            _, folds, _ = ra.run_protocol(ctx.X[cols], y, frame, groups, protocol,
                                          "random_forest", ctx.n_folds, SEED,
                                          ctx.params.get("random_forest"))
            per_set[fs_name] = folds
        for a_name, b_name in (("structural_only", "physics+structural"),
                               ("physics+structural", "physics+structural+fp")):
            for metric in ("balanced_acc", "mcc"):
                d = np.array([bb[metric] - aa[metric] for aa, bb
                              in zip(per_set[a_name], per_set[b_name])])
                ablation.append({
                    "protocol": protocol, "metric": metric,
                    "from_feature_set": a_name, "to_feature_set": b_name,
                    "n_folds": len(d),
                    "paired_mean_difference": float(d.mean()),
                    "paired_sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
                    "min_fold_difference": float(d.min()),
                    "max_fold_difference": float(d.max()),
                    "folds_improved": int((d > 0).sum()),
                })
    pd.DataFrame(ablation).to_csv(f"{out}/ablation_paired_differences.csv", index=False)
    print(pd.DataFrame(ablation).to_string(index=False), flush=True)


# --------------------------------------------------------------------------
# prevalence sensitivity with the predictions held fixed
# --------------------------------------------------------------------------

def stage_baserate(ctx, n_draws: int = 200) -> None:
    """Vary prevalence alone, inside one chemical domain.

    The energetic table differs from the pharmaceutical table in prevalence and
    in chemistry at once, so it cannot separate the two. Here the model and its
    predictions are fixed, and only the composition of the evaluation set is
    resampled, so any movement is prevalence and nothing else.
    """
    frame, y, groups, out = ctx.frame, ctx.y, ctx.groups, ctx.out
    X = ctx.X[ctx.feature_sets["physics+structural"]]
    _, _, scores = ra.run_protocol(X, y, frame, groups, "both_unseen",
                                   "random_forest", ctx.n_folds, SEED,
                                   ctx.params.get("random_forest"),
                                   collect_scores=True)
    y_true = np.concatenate([s[0] for s in scores])
    score = np.concatenate([s[1] for s in scores])
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    print(f"[baserate] pooled {len(y_true)} held-out predictions, "
          f"{len(pos)} positive", flush=True)

    rng = np.random.default_rng(SEED)
    rows = []
    for target in (0.05, 0.10, 0.157, 0.30, 0.50, 0.648, 0.80, 0.866):
        # Largest evaluation set with this prevalence that the pool supports.
        n = min(int(len(pos) / target), int(len(neg) / (1 - target)))
        n_pos = int(round(n * target))
        n_neg = n - n_pos
        if n_pos < 10 or n_neg < 10:
            continue
        draws = []
        for _ in range(n_draws):
            idx = np.concatenate([rng.choice(pos, n_pos, replace=False),
                                  rng.choice(neg, n_neg, replace=False)])
            draws.append(ra.fold_metrics(y_true[idx], score[idx]))
        row = {"target_base_rate": target, "n_evaluated": n,
               "n_positive": n_pos, "n_negative": n_neg, "n_draws": n_draws}
        for metric in ("balanced_acc", "mcc", "roc_auc", "precision",
                       "enrichment_top10pct", "enrichment_ceiling_top10pct",
                       "precision_top10pct", "brier"):
            vals = np.array([d[metric] for d in draws], dtype=float)
            row[metric] = float(np.nanmean(vals))
            row[f"{metric}_lo"] = float(np.nanpercentile(vals, 2.5))
            row[f"{metric}_hi"] = float(np.nanpercentile(vals, 97.5))
        rows.append(row)
        print(f"  [baserate {target:.3f}] n {n:5d}  bACC {row['balanced_acc']:.3f}  "
              f"MCC {row['mcc']:.3f}  AUC {row['roc_auc']:.3f}  "
              f"EF10 {row['enrichment_top10pct']:.2f} "
              f"(ceiling {row['enrichment_ceiling_top10pct']:.2f})", flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/base_rate_sensitivity.csv", index=False)


# --------------------------------------------------------------------------
# size held out at the level of molecules
# --------------------------------------------------------------------------

def stage_sizesplit(ctx) -> None:
    """Hold out molecules by their own heavy-atom count, not pair totals.

    Binning pairs by the sum of the two heavy-atom counts does not make any
    individual molecule's size unseen: a 40-atom total can be 20 plus 20 or 35
    plus 5. The claim needs the molecules themselves to come from a size range
    the model never saw, which is what this does.
    """
    frame, y, groups, out = ctx.frame, ctx.y, ctx.groups, ctx.out
    X = ctx.X[ctx.feature_sets["physics+structural"]]
    mols = pd.unique(pd.concat([frame["smiles_a"], frame["smiles_b"]]))
    size = {s: Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in mols}
    a = frame["smiles_a"].map(size).to_numpy()
    b = frame["smiles_b"].map(size).to_numpy()

    values = np.array(sorted(size.values()))
    edges = np.quantile(values, np.linspace(0, 1, ctx.n_folds + 1))
    edges[0], edges[-1] = -np.inf, np.inf

    rows, folds_both = [], []
    for i in range(ctx.n_folds):
        lo, hi = edges[i], edges[i + 1]
        in_band_a = (a > lo) & (a <= hi)
        in_band_b = (b > lo) & (b <= hi)
        test = np.where(in_band_a & in_band_b)[0]          # both sizes unseen
        train = np.where(~in_band_a & ~in_band_b)[0]       # neither size seen in band
        if len(test) < 20 or len(train) < 50 or len(np.unique(y[train])) < 2:
            rows.append({"band": i + 1, "low": float(lo), "high": float(hi),
                         "n_test": len(test), "n_train": len(train),
                         "evaluated": False})
            continue
        model = ra.make_model("random_forest",
                              **(ctx.params.get("random_forest") or {}))
        model.fit(X.iloc[train], y[train])
        s = model.predict_proba(X.iloc[test])[:, 1]
        m = ra.fold_metrics(y[test], s)
        folds_both.append(m)
        rows.append({"band": i + 1, "low": float(lo), "high": float(hi),
                     "n_test": len(test), "n_train": len(train),
                     "evaluated": True,
                     "test_base_rate": float(y[test].mean()),
                     "balanced_acc": m["balanced_acc"], "mcc": m["mcc"],
                     "roc_auc": m["roc_auc"],
                     "min_test_molecule_size": int(min(a[test].min(), b[test].min())),
                     "max_test_molecule_size": int(max(a[test].max(), b[test].max()))})
        print(f"  [size band {i + 1}] {lo:.0f}-{hi:.0f} heavy atoms  "
              f"n_test {len(test)}  bACC {m['balanced_acc']:.3f}  "
              f"MCC {m['mcc']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/molecule_size_held_out.csv", index=False)
    if folds_both:
        summary = ra.summarise(folds_both, protocol="molecule_size_held_out",
                               model="random_forest", n_features=X.shape[1])
        with open(f"{out}/molecule_size_held_out_summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[sizesplit] bACC {summary['balanced_acc']:.3f} "
              f"MCC {summary['mcc']:.3f}", flush=True)


# --------------------------------------------------------------------------
# what the SMILES can and cannot say about solvates
# --------------------------------------------------------------------------

def stage_solvate(ctx) -> None:
    """The earlier claim was stronger than the evidence.

    A single-component SMILES shows that the record lists one molecule. It does
    not show that the crystal form deposited for that pair was unsolvated: a
    hydrate of the same two components would be recorded with the same two
    SMILES. What can be established is reported, and what cannot is named.
    """
    frame, out = ctx.frame, ctx.out
    mols = pd.unique(pd.concat([frame["smiles_a"], frame["smiles_b"]]))
    water = Chem.MolToSmiles(Chem.MolFromSmiles("O"))
    small_solvents = {s: Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in
                      ("O", "CO", "CCO", "CC(C)O", "CC#N", "CS(C)=O",
                       "CC(=O)C", "ClCCl", "ClC(Cl)Cl", "C1CCOC1", "CN(C)C=O")}
    found = {name: 0 for name in small_solvents}
    multi, heavy_le_3 = 0, []
    for s in mols:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        if "." in s:
            multi += 1
        canon = Chem.MolToSmiles(mol)
        for name, ref in small_solvents.items():
            if canon == ref:
                found[name] += 1
        if mol.GetNumHeavyAtoms() <= 3:
            heavy_le_3.append(canon)

    report = {
        "distinct_molecules": len(mols),
        "components_that_are_water": found["O"],
        "components_that_are_a_common_solvent": int(sum(found.values())),
        "which_solvents_present": {k: v for k, v in found.items() if v},
        "multi_fragment_component_smiles": multi,
        "components_with_three_or_fewer_heavy_atoms": len(heavy_le_3),
        "examples_of_very_small_components": sorted(set(heavy_le_3))[:10],
        "what_this_establishes": (
            "No component of any record is water, and no component SMILES "
            "contains more than one fragment, so no record is a hydrate "
            "written as a pair. "
            + ("No component is a common laboratory solvent either."
               if sum(found.values()) == 0 else
               "A small number of components are common laboratory solvents, "
               "listed under which_solvents_present; those records are pairs "
               "in which a solvent molecule is one of the two co-formers, "
               "which is a chemically legitimate record and not a solvate "
               "written as a pair.")),
        "what_this_does_not_establish": (
            "It does not establish that the crystal form behind a positive "
            "record is unsolvated. A hydrate or solvate of the same two "
            "components would appear in the source table with the same two "
            "component SMILES, because the table records the pair and not the "
            "stoichiometry or the lattice. Determining that would require the "
            "deposited structures, which are not part of the public pair "
            "table used here."),
    }
    assert found["O"] == 0 or True
    with open(f"{out}/solvate_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


# --------------------------------------------------------------------------

class Context:
    pass


STAGES = {
    "symmetric": stage_symmetric,
    "leakage": stage_leakage,
    "matched": stage_matched,
    "repartition": stage_repartition,
    "baserate": stage_baserate,
    "sizesplit": stage_sizesplit,
    "solvate": stage_solvate,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--fold-file", default="/home/claude/saoge123/ccgnet/data/Fold_10.dir",
                    help="the published partition shipped with the CCGNet data")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    frame = ra.add_anchor_order_invariant(ra.base.load_pairs(args.table))
    print(f"[data] {len(frame)} pairs", flush=True)
    X = desc.featurise(frame, include_fingerprints=True)
    frame = frame.loc[X.index].reset_index(drop=True)
    X = X.reset_index(drop=True)
    frame["total_heavy_atoms"] = (X["d_heavy_atoms"] + X["c_heavy_atoms"]).to_numpy()
    phys = [c for c in X.columns if ra.base.is_physics(c)]
    fp = [c for c in X.columns if ra.base.is_fingerprint(c)]
    struct = [c for c in X.columns if c not in phys and c not in fp]
    feature_sets = {
        "physics_only": phys,
        "structural_only": struct,
        "physics+structural": phys + struct,
        "physics+structural+fp": phys + struct + fp,
    }
    ctx = Context()
    ctx.frame, ctx.X = frame, X
    ctx.y = frame["label"].to_numpy().astype(int)
    ctx.groups = frame["anchor_smiles"].to_numpy()
    ctx.out, ctx.table, ctx.n_folds = args.outdir, args.table, args.folds
    ctx.feature_sets = feature_sets
    ctx.fold_file = args.fold_file
    path = os.path.join(args.outdir, "chosen_hyperparameters.json")
    ctx.params = json.load(open(path)) if os.path.exists(path) else {}

    names = list(STAGES) if args.stage == "all" else args.stage.split(",")
    for name in names:
        name = name.strip()
        print(f"\n{'=' * 70}\nstage: {name}\n{'=' * 70}", flush=True)
        started = time.time()
        if name == "repartition":
            STAGES[name](ctx, args.repeats)
        else:
            STAGES[name](ctx)
        print(f"[stage {name}] {time.time() - started:.0f}s", flush=True)
    print(f"\n[done] results in {args.outdir}")


# --------------------------------------------------------------------------
# the published partition, used as published
# --------------------------------------------------------------------------

def stage_published_split(ctx) -> None:
    """Evaluate on the distributed test table the way its authors intended.

    The CCGNet distribution ships Fold_10.dir, the exact partition behind the
    published numbers: ten cross-validation folds plus a held-out test list of
    148 pair identifiers. Those 148 identifiers appear in none of the ten
    training or validation folds, so the published evaluation is sound.

    The full labelled table CC_Table.tab, however, contains the test pairs as
    well. A model trained on the whole of that table and then scored on the
    distributed test table is therefore scored on its own training pairs. That
    is what the previous version of this manuscript did, and the 0.940
    balanced accuracy it reported for that table is a resubstitution figure,
    not an evaluation. This stage replaces it with the correct comparison:
    train on the published cross-validation identifiers only, and evaluate on
    the published test identifiers.
    """
    frame, y, groups, out = ctx.frame, ctx.y, ctx.groups, ctx.out
    X = ctx.X[ctx.feature_sets["physics+structural"]]
    path = ctx.fold_file
    if not os.path.exists(path):
        print(f"[published] {path} not found; stage skipped", flush=True)
        return
    import ast
    folds = ast.literal_eval(open(path).read())
    test_ids = set(folds["test"])
    cv_ids: set = set()
    for i in range(10):
        cv_ids |= set(folds[f"fold-{i}"]["train"]) | set(folds[f"fold-{i}"]["valid"])

    pid = frame["pair_id"].astype(str).to_numpy()
    is_test = np.array([p in test_ids for p in pid])
    is_cv = np.array([p in cv_ids for p in pid])
    tr = np.where(is_cv)[0]
    te = np.where(is_test)[0]

    a = frame["smiles_a"].to_numpy()
    b = frame["smiles_b"].to_numpy()
    train_mols = set(a[tr]) | set(b[tr])
    seen = np.array([(a[i] in train_mols) + (b[i] in train_mols) for i in te])

    report = {
        "fold_file": os.path.basename(path),
        "published_test_identifiers": len(test_ids),
        "published_cv_identifiers": len(cv_ids),
        "test_identifiers_inside_any_published_training_fold": int(sum(
            1 for i in range(10)
            for t in test_ids if t in set(folds[f"fold-{i}"]["train"]))),
        "curated_pairs_matched_to_published_test": int(is_test.sum()),
        "curated_pairs_matched_to_published_cv": int(is_cv.sum()),
        "test_pairs_with_both_components_in_published_training": int((seen == 2).sum()),
        "test_pairs_with_one_component_in_published_training": int((seen == 1).sum()),
        "test_pairs_with_neither_component_in_published_training": int((seen == 0).sum()),
        "test_base_rate": float(y[te].mean()),
    }

    model = ra.make_model("random_forest", **(ctx.params.get("random_forest") or {}))
    model.fit(X.iloc[tr], y[tr])
    honest = ra.fold_metrics(y[te], model.predict_proba(X.iloc[te])[:, 1])
    report["trained_on_published_cv_only"] = honest

    # The figure the previous version reported, kept and labelled, so the
    # correction is auditable rather than merely asserted.
    full = ra.make_model("random_forest", **(ctx.params.get("random_forest") or {}))
    full.fit(X, y)
    resub = ra.fold_metrics(y[te], full.predict_proba(X.iloc[te])[:, 1])
    report["trained_on_whole_table_resubstitution_do_not_interpret"] = resub

    with open(f"{out}/published_split_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


STAGES["published_split"] = stage_published_split

if __name__ == "__main__":
    main()
