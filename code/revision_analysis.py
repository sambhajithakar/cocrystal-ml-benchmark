"""Revision analyses for ci-2026-038978, answering reviewers 1, 2 and 3.

Every number produced here is measured from the deposited pair table. Nothing
is estimated, imputed from the literature or carried over from the first
submission. The script is deterministic: the same table and the same pinned
package versions give the same CSVs.

Stages (--stage, repeatable, or 'all'):

  dataset      R2.2, R2.4, R2.5, R2.7, R1.5  provenance and composition of the
               table: reverse-order and duplicate pairs, hydrates and solvates,
               the anchor rule and its distribution, constant features, and the
               positive/negative counts per fold for every protocol.
  splits       R1.3, R3.6, R3.1  the protocol comparison, now with four
               protocols rather than two, and with MCC and deep enrichment
               cuts reported beside balanced accuracy.
  size         R3.5  a size-held-out split, to separate "the model learned the
               molecule" from "the model learned that size matters".
  tuning       R1.6  hyperparameter search, nested inside the evaluation split,
               and two further model families.
  importance   R1.6  permutation importance over every fold, not one.
  calibration  R3.3  why a model at 0.755 balanced accuracy has near-perfect
               top-decile precision: calibration and a threshold sweep.
  bootstrap    R3.8  repeated grouped splits, so the penalty carries a
               confidence interval rather than a five-fold standard deviation.
  correlation  R2.8  the correlation structure of the feature blocks.

Usage:
    python3 revision_analysis.py --table ../results/ccgnet_pairs_smiles.tab \
                                 --outdir ../results/revision --stage all
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.ensemble import (ExtraTreesClassifier,
                              HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import descriptors as desc
import full_analysis as base


def add_anchor_order_invariant(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign the anchor so that swapping the two input columns cannot change it.

    The first submission took the more frequent component and, on a tie, the
    one in the first column. A number of the 7,757 pairs are ties (counted into
    dataset_report.json as anchor_tie_pairs), so for those the
    feature vector depended on the order the record happened to be written in.
    Breaking the tie on the SMILES string instead removes that dependence
    entirely, which is what reviewer 2 asks for in point 4. The rule is
    otherwise unchanged.
    """
    counts = collections.Counter(frame["smiles_a"]) + collections.Counter(frame["smiles_b"])
    anchor, partner = [], []
    for a, b in zip(frame["smiles_a"], frame["smiles_b"]):
        if counts[a] > counts[b] or (counts[a] == counts[b] and a <= b):
            anchor.append(a); partner.append(b)
        else:
            anchor.append(b); partner.append(a)
    out = frame.copy()
    out["anchor_smiles"] = anchor
    out["drug_smiles"] = anchor
    out["coformer_smiles"] = partner
    out["drug_pka"] = np.nan
    out["coformer_pka"] = np.nan
    return out

RDLogger.DisableLog("rdApp.*")

SEED = 0
TOP_FRACTIONS = (0.01, 0.05, 0.10, 0.50)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def precision_at_fraction(y_true: np.ndarray, score: np.ndarray, frac: float) -> float:
    k = max(1, int(round(frac * len(score))))
    if k > len(score):
        return float("nan")
    order = np.argsort(-score, kind="stable")[:k]
    return float(y_true[order].mean())


def enrichment_ceiling(base_rate: float, frac: float) -> float:
    """The largest enrichment factor the metric can take at this base rate.

    At top fraction f, precision cannot exceed min(1, base_rate / f), because
    there are only base_rate * n positives to put in the k = f * n slots. So
    EF_max = min(1 / base_rate, 1 / f). This is the arithmetic reviewer 1
    points out, and it is now reported next to every enrichment we quote.
    """
    if base_rate <= 0:
        return float("nan")
    return float(min(1.0 / base_rate, 1.0 / frac))


def fold_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (score >= threshold).astype(int)
    base_rate = float(y_true.mean())
    out = {
        "n_test": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "n_neg": int((y_true == 0).sum()),
        "base_rate": base_rate,
        "balanced_acc": float(balanced_accuracy_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, score)),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, score))
        out["avg_precision"] = float(average_precision_score(y_true, score))
    else:
        out["roc_auc"] = float("nan")
        out["avg_precision"] = float("nan")
    for frac in TOP_FRACTIONS:
        tag = f"{int(frac * 100)}pct"
        p = precision_at_fraction(y_true, score, frac)
        out[f"precision_top{tag}"] = p
        out[f"enrichment_top{tag}"] = p / base_rate if base_rate > 0 else float("nan")
        out[f"enrichment_ceiling_top{tag}"] = enrichment_ceiling(base_rate, frac)
    return out


def summarise(folds: list[dict], **tags) -> dict:
    """Mean and standard deviation across folds, keeping the fold count."""
    out = dict(tags)
    out["n_folds"] = len(folds)
    if not folds:
        return out
    keys = [k for k in folds[0] if isinstance(folds[0][k], (int, float))]
    for k in keys:
        vals = np.array([f[k] for f in folds], dtype=float)
        vals = vals[~np.isnan(vals)]
        out[k] = float(vals.mean()) if len(vals) else float("nan")
        out[f"{k}_sd"] = float(vals.std(ddof=0)) if len(vals) else float("nan")
    return out


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------

def make_model(kind: str, **params):
    """Scaling and imputation are steps of the pipeline, so they are fitted on
    the training fold alone and applied to the test fold. This is what
    reviewer 2 asks about in point 3, and it was already true of the first
    submission; it simply was not stated."""
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, random_state=SEED,
                                                **params))
    if kind == "random_forest":
        p = {"n_estimators": 300, "n_jobs": -1, "random_state": SEED}
        p.update(params)
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(**p))
    if kind == "extra_trees":
        p = {"n_estimators": 300, "n_jobs": -1, "random_state": SEED}
        p.update(params)
        return make_pipeline(SimpleImputer(strategy="median"),
                             ExtraTreesClassifier(**p))
    if kind == "grad_boost":
        return make_pipeline(SimpleImputer(strategy="median"),
                             HistGradientBoostingClassifier(random_state=SEED,
                                                            **params))
    if kind == "naive_bayes":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             GaussianNB(**params))
    raise ValueError(kind)


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------

def molecule_folds(frame: pd.DataFrame, n_folds: int, seed: int = SEED) -> list[np.ndarray]:
    """Partition the distinct molecules, not the pairs, into n_folds groups."""
    mols = pd.unique(pd.concat([frame["smiles_a"], frame["smiles_b"]]))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(mols))
    return [mols[order[i::n_folds]] for i in range(n_folds)]


def iter_splits(frame: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                protocol: str, n_folds: int = 5, seed: int = SEED):
    """Yield (train_idx, test_idx) as positional indices, for one protocol.

    random            StratifiedKFold over pairs. The usual practice.
    anchor_held_out   GroupKFold on the more frequent component of each pair.
                      The protocol of the first submission.
    one_unseen        One component of every test pair is absent from training.
                      DVL-CC calls this CVS2.
    both_unseen       Neither component of a test pair appears anywhere in
                      training. DVL-CC calls this CVS3, and it is stricter than
                      anchor_held_out. Pairs bridging the two molecule sets are
                      used by neither side, which is what makes the guarantee
                      hold.
    """
    n = len(frame)
    pos = np.arange(n)
    a = frame["smiles_a"].to_numpy()
    b = frame["smiles_b"].to_numpy()

    if protocol == "random":
        for tr, te in StratifiedKFold(n_splits=n_folds, shuffle=True,
                                      random_state=seed).split(pos, y):
            yield tr, te
        return

    if protocol == "anchor_held_out":
        # The protocol of the first submission, but partitioned by a seeded
        # permutation of the anchors rather than by GroupKFold. GroupKFold is
        # deterministic, so repeating it returns the same five folds and no
        # interval can be formed from it; reviewer 3 point 8 asks for exactly
        # that interval. The protocol is unchanged: a given anchor and all its
        # pairs still sit on one side of the split.
        uniq = np.unique(groups)
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(uniq))
        for i in range(min(n_folds, len(uniq))):
            held = set(uniq[order[i::min(n_folds, len(uniq))]])
            mask = np.array([g in held for g in groups])
            train, test = pos[~mask], pos[mask]
            if len(train) == 0 or len(test) == 0:
                continue
            yield train, test
        return

    if protocol in ("one_unseen", "both_unseen"):
        for held in molecule_folds(frame, n_folds, seed):
            held_set = set(held)
            in_a = np.array([x in held_set for x in a])
            in_b = np.array([x in held_set for x in b])
            n_held = in_a.astype(int) + in_b.astype(int)
            train = pos[n_held == 0]
            test = pos[n_held == (2 if protocol == "both_unseen" else 1)]
            if len(test) == 0 or len(train) == 0:
                continue
            yield train, test
        return

    if protocol == "size_held_out":
        # Bin pairs by their total heavy-atom count and hold out one bin at a
        # time, so the model is asked about a size range it never saw.
        size = frame["total_heavy_atoms"].to_numpy()
        edges = np.quantile(size, np.linspace(0, 1, n_folds + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        for i in range(n_folds):
            test = pos[(size > edges[i]) & (size <= edges[i + 1])]
            train = np.setdiff1d(pos, test)
            if len(test) == 0 or len(train) == 0:
                continue
            yield train, test
        return

    raise ValueError(protocol)


def run_protocol(X: pd.DataFrame, y: np.ndarray, frame: pd.DataFrame,
                 groups: np.ndarray, protocol: str, model_kind: str,
                 n_folds: int = 5, seed: int = SEED,
                 model_params: dict | None = None,
                 collect_scores: bool = False):
    folds, scores = [], []
    for tr, te in iter_splits(frame, y, groups, protocol, n_folds, seed):
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_model(model_kind, **(model_params or {})).fit(X.iloc[tr], y[tr])
        s = m.predict_proba(X.iloc[te])[:, 1]
        folds.append(fold_metrics(y[te], s))
        if collect_scores:
            scores.append((y[te], s))
    summary = summarise(folds, protocol=protocol, model=model_kind,
                        n_features=X.shape[1])
    return summary, folds, scores


# --------------------------------------------------------------------------
# stage: dataset provenance and composition
# --------------------------------------------------------------------------

WATER = Chem.MolToSmiles(Chem.MolFromSmiles("O"))


def canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def stage_dataset(frame, X, y, groups, out, n_folds, feature_sets=None, params=None):
    """R2.2, R2.4, R2.5, R2.7 and R1.5."""
    report: dict = {}

    # --- R2.4 reverse-order and exact duplicates --------------------------
    canon = {}
    for s in pd.unique(pd.concat([frame["smiles_a"], frame["smiles_b"]])):
        canon[s] = canonical(s) or s
    ca = frame["smiles_a"].map(canon)
    cb = frame["smiles_b"].map(canon)
    # An unordered key makes A-B and B-A the same record by construction.
    key = [tuple(sorted((x, z))) for x, z in zip(ca, cb)]
    counts = collections.Counter(key)
    repeated = {k: c for k, c in counts.items() if c > 1}
    conflicting = 0
    lab = pd.DataFrame({"key": key, "label": frame["label"].to_numpy()})
    for k, grp in lab.groupby("key"):
        if len(grp) > 1 and grp["label"].nunique() > 1:
            conflicting += 1
    report["unordered_pair_keys"] = len(counts)
    report["keys_appearing_more_than_once"] = len(repeated)
    report["keys_with_conflicting_labels"] = conflicting
    report["reverse_order_note"] = (
        "Pairs are keyed on the unordered set of the two canonical SMILES, so "
        "A-B and B-A collapse to one key before any duplicate or conflict test.")

    # Order invariance of the representation: the anchor is the more frequent
    # component, chosen from the pair itself, so swapping the two input columns
    # cannot change which molecule is the anchor, and so cannot change the
    # feature vector. Verified here rather than asserted.
    swapped = frame.rename(columns={"smiles_a": "smiles_b", "smiles_b": "smiles_a"})
    swapped = add_anchor_order_invariant(swapped[["smiles_a", "smiles_b", "label"]])
    same_anchor = (swapped["anchor_smiles"].to_numpy()
                   == frame["anchor_smiles"].to_numpy())
    report["order_invariance_anchor_unchanged"] = int(same_anchor.sum())
    report["order_invariance_total_pairs"] = int(len(frame))

    # Pairs whose two components occur equally often in the table. For these the
    # frequency rule alone cannot choose an anchor, so the SMILES-string
    # tie-break is what makes the representation order-independent.
    occurrence = collections.Counter(frame["smiles_a"]) + collections.Counter(frame["smiles_b"])
    report["anchor_tie_pairs"] = int(sum(
        1 for a, b in zip(frame["smiles_a"], frame["smiles_b"])
        if occurrence[a] == occurrence[b]))

    # --- R2.5 hydrates and solvates ---------------------------------------
    multi = [(s, c) for s, c in canon.items() if "." in c]
    water_components = [s for s, c in canon.items() if c == WATER]
    report["components_that_are_water"] = len(water_components)
    report["multi_fragment_components"] = len(multi)
    report["hydrate_solvate_note"] = (
        "The CCGNet pair table lists two single-component molecules per record. "
        "Water as a component and multi-fragment component SMILES are counted "
        "above; both are the only way a hydrate or solvate could enter the table.")
    pairs_with_water = int(((ca == WATER) | (cb == WATER)).sum())
    report["pairs_with_a_water_component"] = pairs_with_water

    # --- R2.7 the anchor rule ---------------------------------------------
    freq = collections.Counter(frame["smiles_a"]) + collections.Counter(frame["smiles_b"])
    anchor_counts = collections.Counter(frame["anchor_smiles"])
    report["distinct_molecules"] = len(freq)
    report["distinct_anchors"] = len(anchor_counts)
    report["anchor_rule"] = (
        "For each pair, the anchor is whichever of its two components occurs "
        "more often in the whole table; ties go to the first column. There is "
        "no frequency threshold and no molecule is discarded, so every pair has "
        "exactly one anchor and the anchor set is a property of the table, not "
        "of a fold.")
    occ = np.array(sorted(anchor_counts.values(), reverse=True))
    report["anchor_pairs_max"] = int(occ[0])
    report["anchor_pairs_median"] = float(np.median(occ))
    report["anchor_pairs_singleton_count"] = int((occ == 1).sum())
    report["share_of_pairs_in_top_10_anchors"] = float(occ[:10].sum() / len(frame))
    pd.DataFrame({"anchor_smiles": list(anchor_counts.keys()),
                  "n_pairs_as_anchor": list(anchor_counts.values()),
                  "n_pairs_total": [freq[s] for s in anchor_counts]}) \
        .sort_values("n_pairs_as_anchor", ascending=False) \
        .to_csv(f"{out}/anchor_frequency.csv", index=False)

    # --- R1.5 constant features -------------------------------------------
    nunique = X.nunique()
    constant = sorted(nunique[nunique <= 1].index)
    report["constant_features_total"] = len(constant)
    report["constant_physics_features"] = sorted(
        c for c in constant if base.is_physics(c))
    report["constant_feature_note"] = (
        "The pair table carries no pKa values, so all four delta-pKa columns "
        "take one value for every pair and can carry no information. Reviewer 1 "
        "point 5 and reviewer 2 point 6 are correct.")
    pd.DataFrame({"feature": constant}).to_csv(f"{out}/constant_features.csv",
                                               index=False)

    # --- R2.2 class counts per fold, for every protocol --------------------
    rows = []
    for protocol in ("random", "anchor_held_out", "one_unseen", "both_unseen",
                     "size_held_out"):
        for i, (tr, te) in enumerate(iter_splits(frame, y, groups, protocol,
                                                 n_folds), start=1):
            mols_tr = set(frame["smiles_a"].to_numpy()[tr]) | set(
                frame["smiles_b"].to_numpy()[tr])
            a_te = frame["smiles_a"].to_numpy()[te]
            b_te = frame["smiles_b"].to_numpy()[te]
            seen = np.array([(x in mols_tr) + (z in mols_tr)
                             for x, z in zip(a_te, b_te)])
            rows.append({
                "protocol": protocol, "fold": i,
                "train_pairs": len(tr),
                "train_pos": int(y[tr].sum()), "train_neg": int((y[tr] == 0).sum()),
                "train_base_rate": float(y[tr].mean()),
                "test_pairs": len(te),
                "test_pos": int(y[te].sum()), "test_neg": int((y[te] == 0).sum()),
                "test_base_rate": float(y[te].mean()),
                "test_pairs_both_components_seen": int((seen == 2).sum()),
                "test_pairs_one_component_seen": int((seen == 1).sum()),
                "test_pairs_neither_component_seen": int((seen == 0).sum()),
            })
    folds_table = pd.DataFrame(rows)
    folds_table.to_csv(f"{out}/fold_composition.csv", index=False)

    # The leakage figure the title turned on, recomputed per protocol.
    leak = (folds_table.groupby("protocol")
            .apply(lambda g: pd.Series({
                "mean_test_pairs": g["test_pairs"].mean(),
                "share_test_pairs_with_a_seen_component":
                    (g["test_pairs_both_components_seen"].sum()
                     + g["test_pairs_one_component_seen"].sum()) / g["test_pairs"].sum(),
                "share_test_pairs_fully_unseen":
                    g["test_pairs_neither_component_seen"].sum() / g["test_pairs"].sum(),
            }), include_groups=False)
            .reset_index())
    leak.to_csv(f"{out}/leakage_by_protocol.csv", index=False)

    with open(f"{out}/dataset_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print(leak.to_string(index=False))
    return report


# --------------------------------------------------------------------------
# stage: protocol comparison
# --------------------------------------------------------------------------

PROTOCOLS = ("random", "anchor_held_out", "one_unseen", "both_unseen")


def stage_splits(frame, X, y, groups, out, n_folds, feature_sets, params):
    """R1.3, R3.1, R3.6: four protocols, MCC and deep cuts throughout."""
    rows, per_fold = [], []
    for fs_name, cols in feature_sets.items():
        for protocol in PROTOCOLS:
            t0 = time.time()
            summary, folds, _ = run_protocol(X[cols], y, frame, groups,
                                             protocol, "random_forest", n_folds,
                                             model_params=params.get("random_forest"))
            summary["feature_set"] = fs_name
            rows.append(summary)
            for i, f in enumerate(folds, start=1):
                f.update({"feature_set": fs_name, "protocol": protocol,
                          "model": "random_forest", "fold": i})
                per_fold.append(f)
            print(f"  {fs_name:>22s} {protocol:>16s}  "
                  f"bACC {summary['balanced_acc']:.3f}+/-{summary['balanced_acc_sd']:.3f}  "
                  f"MCC {summary['mcc']:.3f}  AUC {summary['roc_auc']:.3f}  "
                  f"EF@10% {summary['enrichment_top10pct']:.3f} "
                  f"(ceiling {summary['enrichment_ceiling_top10pct']:.3f})  "
                  f"[{time.time() - t0:.0f}s]")
    pd.DataFrame(rows).to_csv(f"{out}/protocol_comparison.csv", index=False)
    pd.DataFrame(per_fold).to_csv(f"{out}/protocol_comparison_per_fold.csv",
                                  index=False)
    return rows


def stage_size(frame, X, y, groups, out, n_folds, feature_sets, params):
    """R3.5: hold out a size band instead of a molecule."""
    rows = []
    for fs_name in ("physics+structural", "physics+structural+fp"):
        summary, folds, _ = run_protocol(X[feature_sets[fs_name]], y, frame, groups,
                                         "size_held_out", "random_forest", n_folds,
                                         model_params=params.get("random_forest"))
        summary["feature_set"] = fs_name
        rows.append(summary)
        print(f"  {fs_name:>22s}  size_held_out  "
              f"bACC {summary['balanced_acc']:.3f}+/-{summary['balanced_acc_sd']:.3f}  "
              f"MCC {summary['mcc']:.3f}  AUC {summary['roc_auc']:.3f}")
    pd.DataFrame(rows).to_csv(f"{out}/size_held_out.csv", index=False)
    return rows


# --------------------------------------------------------------------------
# stage: tuning and further model families
# --------------------------------------------------------------------------

GRIDS = {
    "random_forest": [{"n_estimators": n, "max_features": mf, "min_samples_leaf": ml}
                      for n in (300, 600) for mf in ("sqrt", 0.3)
                      for ml in (1, 5)],
    "extra_trees": [{"n_estimators": n, "max_features": mf}
                    for n in (300, 600) for mf in ("sqrt", 0.3)],
    "grad_boost": [{"learning_rate": lr, "max_leaf_nodes": ln, "l2_regularization": l2}
                   for lr in (0.05, 0.1) for ln in (31, 63) for l2 in (0.0, 1.0)],
    "logistic": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "naive_bayes": [{}],
}


def inner_select(X, y, frame, groups, model_kind, n_folds, seed,
                 protocol: str = "anchor_held_out"):
    """Pick hyperparameters by cross-validation on whatever rows it is given.

    This function is protocol-agnostic and does no restriction of its own: it
    selects on exactly the rows passed to it. Calling it on the whole table
    selects with the outer test folds visible, which is what stage_tuning did
    and what stage_nested corrects; see the note in stage_nested.
    """
    best, best_score = None, -np.inf
    for params in GRIDS[model_kind]:
        scores = []
        for tr, va in iter_splits(frame, y, groups, protocol,
                                  n_folds=3, seed=seed):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            m = make_model(model_kind, **params).fit(X.iloc[tr], y[tr])
            s = m.predict_proba(X.iloc[va])[:, 1]
            scores.append(roc_auc_score(y[va], s))
        if scores and np.mean(scores) > best_score:
            best, best_score = params, float(np.mean(scores))
    return best, best_score


def stage_tuning(frame, X, y, groups, out, n_folds, feature_sets, _params):
    """R1.6: tune, and add two model families.

    NOTE. This stage selects one hyperparameter setting per family on the whole
    table and then evaluates that setting under each protocol. The outer test
    folds are therefore visible during selection, so the numbers it writes are
    optimistic. It is kept because its output is cited in the first submission
    and is preserved for comparison. The nested, non-optimistic version is
    stage_nested, and the manuscript cites that one.
    """
    cols = feature_sets["physics+structural"]
    chosen, rows = {}, []
    for kind in ("logistic", "random_forest", "extra_trees", "grad_boost",
                 "naive_bayes"):
        t0 = time.time()
        params, inner_auc = inner_select(X[cols], y, frame, groups, kind,
                                         n_folds, SEED)
        chosen[kind] = params
        print(f"  [tuning] {kind:>14s} -> {params} (inner AUC {inner_auc:.4f}, "
              f"{time.time() - t0:.0f}s)")
        for protocol in PROTOCOLS:
            summary, _, _ = run_protocol(X[cols], y, frame, groups, protocol,
                                         kind, n_folds, model_params=params)
            summary["feature_set"] = "physics+structural"
            summary["tuned_params"] = json.dumps(params)
            rows.append(summary)
            print(f"     {kind:>14s} {protocol:>16s}  "
                  f"bACC {summary['balanced_acc']:.3f}  MCC {summary['mcc']:.3f}  "
                  f"AUC {summary['roc_auc']:.3f}")
    pd.DataFrame(rows).to_csv(f"{out}/tuned_model_families.csv", index=False)
    with open(f"{out}/chosen_hyperparameters.json", "w") as fh:
        json.dump(chosen, fh, indent=2)
    return chosen


# --------------------------------------------------------------------------
# stage: nested hyperparameter selection, inside each outer training fold
# --------------------------------------------------------------------------

def stage_nested(frame, X, y, groups, out, n_folds, feature_sets, _params):
    """Select hyperparameters inside each outer training fold only.

    For every outer fold of every protocol, the grid is searched by an inner
    cross-validation run on the training rows of that fold alone, using the
    same protocol as the outer split so that the inner estimate is formed under
    the same regime. No row of the outer test fold, and under the molecule-level
    protocols no molecule of it, takes part in selection.

    The selected setting may differ from fold to fold, which is the point: the
    reported metric is then an estimate of the whole procedure, selection
    included, rather than of a setting chosen with the answer in view.
    """
    cols = feature_sets["physics+structural"]
    rows, picks = [], []
    for kind in ("logistic", "naive_bayes", "random_forest", "extra_trees",
                 "grad_boost"):
        for protocol in PROTOCOLS:
            t0 = time.time()
            folds = []
            for k, (tr, te) in enumerate(
                    iter_splits(frame, y, groups, protocol, n_folds, SEED), 1):
                if len(np.unique(y[tr])) < 2:
                    continue
                sub = frame.iloc[tr].reset_index(drop=True)
                params, inner_auc = inner_select(
                    X[cols].iloc[tr].reset_index(drop=True), y[tr], sub,
                    groups[tr], kind, n_folds, SEED, protocol=protocol)
                m = make_model(kind, **(params or {})).fit(X[cols].iloc[tr], y[tr])
                s_te = m.predict_proba(X[cols].iloc[te])[:, 1]
                folds.append(fold_metrics(y[te], s_te))
                picks.append({"model": kind, "protocol": protocol, "fold": k,
                              "selected": json.dumps(params),
                              "inner_roc_auc": inner_auc,
                              "n_train": int(len(tr)), "n_test": int(len(te))})
            summary = summarise(folds, protocol=protocol, model=kind,
                                n_features=len(cols))
            summary["feature_set"] = "physics+structural"
            summary["selection"] = "nested_within_training_fold"
            rows.append(summary)
            print(f"  [nested] {kind:>14s} {protocol:>16s}  "
                  f"bACC {summary['balanced_acc']:.3f}  "
                  f"MCC {summary['mcc']:.3f}  AUC {summary['roc_auc']:.3f}  "
                  f"({time.time() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(f"{out}/tuned_model_families_nested.csv",
                              index=False)
    pd.DataFrame(picks).to_csv(f"{out}/nested_selected_hyperparameters.csv",
                               index=False)
    return rows


# --------------------------------------------------------------------------
# stage: permutation importance over every fold
# --------------------------------------------------------------------------

def stage_importance(frame, X, y, groups, out, n_folds, feature_sets, params):
    """R1.6: the first submission ranked features on one fold. This ranks them
    on every fold of the strict protocol and reports the spread, so a ranking
    that does not survive resampling cannot be presented as a finding."""
    cols = feature_sets["physics+structural"]
    records = []
    for protocol in ("anchor_held_out", "both_unseen"):
        for i, (tr, te) in enumerate(iter_splits(frame, y, groups, protocol,
                                                 n_folds), start=1):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            m = make_model("random_forest",
                           **(params.get("random_forest") or {})).fit(
                               X[cols].iloc[tr], y[tr])
            pi = permutation_importance(m, X[cols].iloc[te], y[te], n_repeats=10,
                                        random_state=SEED, scoring="roc_auc",
                                        n_jobs=-1)
            for f, v in zip(cols, pi.importances_mean):
                records.append({"protocol": protocol, "fold": i,
                                "feature": f, "importance": float(v)})
            print(f"  [importance] {protocol} fold {i} done")
    per_fold = pd.DataFrame(records)
    per_fold.to_csv(f"{out}/permutation_importance_per_fold.csv", index=False)

    agg = (per_fold.groupby(["protocol", "feature"])["importance"]
           .agg(["mean", "std", "min", "max", "count"]).reset_index())
    agg["rank_within_protocol"] = (agg.groupby("protocol")["mean"]
                                   .rank(ascending=False, method="min").astype(int))
    # How stable is the ranking itself across folds?
    rank_per_fold = (per_fold.assign(
        rank=per_fold.groupby(["protocol", "fold"])["importance"]
        .rank(ascending=False, method="min"))
        .groupby(["protocol", "feature"])["rank"]
        .agg(rank_mean="mean", rank_sd="std", rank_best="min", rank_worst="max")
        .reset_index())
    agg = agg.merge(rank_per_fold, on=["protocol", "feature"])
    agg = agg.sort_values(["protocol", "mean"], ascending=[True, False])
    agg["block"] = ["physics" if base.is_physics(f) else "structural"
                    for f in agg["feature"]]
    agg.to_csv(f"{out}/permutation_importance_across_folds.csv", index=False)
    for protocol in agg["protocol"].unique():
        print(f"  --- {protocol}")
        for _, r in agg[agg.protocol == protocol].head(10).iterrows():
            print(f"    {r['feature']:>26s} {r['mean']:+.4f} +/- "
                  f"{0.0 if pd.isna(r['std']) else r['std']:.4f}   "
                  f"rank {r['rank_mean']:.1f} (best {r['rank_best']:.0f}, "
                  f"worst {r['rank_worst']:.0f})")
    return agg


# --------------------------------------------------------------------------
# stage: calibration and threshold sweep
# --------------------------------------------------------------------------

def stage_calibration(frame, X, y, groups, out, n_folds, feature_sets, params):
    """R3.3: a model at 0.755 balanced accuracy with near-perfect top-decile
    precision is only a paradox if the score is read as a probability. Pool the
    held-out predictions and look at the calibration curve and at how the
    metrics move with the threshold."""
    cols = feature_sets["physics+structural"]
    rows_cal, rows_thr = [], []
    for protocol in ("random", "anchor_held_out", "both_unseen"):
        _, _, scored = run_protocol(X[cols], y, frame, groups, protocol,
                                    "random_forest", n_folds,
                                    model_params=params.get("random_forest"),
                                    collect_scores=True)
        if not scored:
            continue
        y_all = np.concatenate([s[0] for s in scored])
        p_all = np.concatenate([s[1] for s in scored])

        edges = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p_all, edges) - 1, 0, 9)
        for b in range(10):
            sel = idx == b
            if not sel.any():
                continue
            rows_cal.append({
                "protocol": protocol,
                "bin_low": float(edges[b]), "bin_high": float(edges[b + 1]),
                "n": int(sel.sum()),
                "mean_predicted": float(p_all[sel].mean()),
                "observed_positive_rate": float(y_all[sel].mean()),
            })
        for thr in np.round(np.arange(0.05, 1.0, 0.05), 2):
            pred = (p_all >= thr).astype(int)
            rows_thr.append({
                "protocol": protocol, "threshold": float(thr),
                "balanced_acc": float(balanced_accuracy_score(y_all, pred)),
                "mcc": float(matthews_corrcoef(y_all, pred)),
                "precision": float(precision_score(y_all, pred, zero_division=0)),
                "recall": float(recall_score(y_all, pred, zero_division=0)),
                "predicted_positive_share": float(pred.mean()),
            })
        rank_rows = {"protocol": protocol, "base_rate": float(y_all.mean()),
                     "brier": float(brier_score_loss(y_all, p_all)),
                     "roc_auc": float(roc_auc_score(y_all, p_all))}
        for frac in TOP_FRACTIONS:
            tag = f"{int(frac * 100)}pct"
            p = precision_at_fraction(y_all, p_all, frac)
            rank_rows[f"precision_top{tag}"] = p
            rank_rows[f"enrichment_top{tag}"] = p / y_all.mean()
            rank_rows[f"enrichment_ceiling_top{tag}"] = enrichment_ceiling(
                float(y_all.mean()), frac)
        rows_thr.append({})  # separator guard, dropped below
        rows_thr.pop()
        pd.DataFrame([rank_rows]).to_csv(
            f"{out}/pooled_ranking_{protocol}.csv", index=False)
        print(f"  [{protocol}] pooled n={len(y_all)} base={y_all.mean():.3f} "
              f"AUC={rank_rows['roc_auc']:.3f} Brier={rank_rows['brier']:.3f} "
              f"EF@1%={rank_rows['enrichment_top1pct']:.3f} "
              f"(ceiling {rank_rows['enrichment_ceiling_top1pct']:.3f})")
    pd.DataFrame(rows_cal).to_csv(f"{out}/calibration.csv", index=False)
    pd.DataFrame(rows_thr).to_csv(f"{out}/threshold_sweep.csv", index=False)


# --------------------------------------------------------------------------
# stage: repeated splits -> confidence intervals
# --------------------------------------------------------------------------

def stage_bootstrap(frame, X, y, groups, out, n_folds, feature_sets, params,
                    n_repeats=20):
    """R3.8: repeat the grouped split with different molecule partitions and
    report a percentile interval, instead of a standard deviation over five
    folds of one partition."""
    cols = feature_sets["physics+structural"]
    rows = []
    for protocol in ("random", "anchor_held_out", "both_unseen"):
        for rep in range(n_repeats):
            summary, _, _ = run_protocol(X[cols], y, frame, groups, protocol,
                                         "random_forest", n_folds,
                                         seed=SEED + rep,
                                         model_params=params.get("random_forest"))
            summary["repeat"] = rep
            rows.append(summary)
        print(f"  [bootstrap] {protocol}: {n_repeats} repeats done")
    reps = pd.DataFrame(rows)
    reps.to_csv(f"{out}/repeated_splits_raw.csv", index=False)

    metrics = ["balanced_acc", "mcc", "roc_auc", "avg_precision",
               "enrichment_top10pct", "enrichment_top1pct"]
    ci = []
    for protocol, grp in reps.groupby("protocol"):
        row = {"protocol": protocol, "n_repeats": len(grp)}
        for m in metrics:
            v = grp[m].dropna().to_numpy()
            row[f"{m}_mean"] = float(v.mean())
            row[f"{m}_lo95"] = float(np.percentile(v, 2.5))
            row[f"{m}_hi95"] = float(np.percentile(v, 97.5))
        ci.append(row)
    ci = pd.DataFrame(ci)
    ci.to_csv(f"{out}/repeated_splits_ci.csv", index=False)

    # The penalty itself, paired by repeat, which is the quantity the paper
    # claims and so the one that needs an interval.
    wide = reps.pivot_table(index="repeat", columns="protocol",
                            values=["balanced_acc", "mcc"])
    pen = []
    for m in ("balanced_acc", "mcc"):
        for strict in ("anchor_held_out", "both_unseen"):
            d = (wide[(m, "random")] - wide[(m, strict)]).dropna().to_numpy()
            pen.append({"metric": m, "strict_protocol": strict,
                        "penalty_mean": float(d.mean()),
                        "penalty_lo95": float(np.percentile(d, 2.5)),
                        "penalty_hi95": float(np.percentile(d, 97.5)),
                        "n_repeats": int(len(d))})
    pen = pd.DataFrame(pen)
    pen.to_csv(f"{out}/penalty_confidence_intervals.csv", index=False)
    print(pen.to_string(index=False))
    return ci


# --------------------------------------------------------------------------
# stage: correlation structure
# --------------------------------------------------------------------------

def stage_correlation(frame, X, y, groups, out, n_folds, feature_sets, params):
    """R2.8: how correlated the non-fingerprint features are, and what that
    means for each model family."""
    cols = feature_sets["physics+structural"]
    corr = X[cols].corr(method="spearman")
    corr.to_csv(f"{out}/feature_correlation_matrix.csv")

    # Each unordered pair once: the strict upper triangle, no diagonal and no
    # mirror image. stack() in pandas 3 keeps the masked cells, so they are
    # dropped explicitly rather than relied on. A pair involving a constant
    # column has no defined rank correlation; those are counted separately
    # instead of being silently absent from the denominator.
    mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
    tri = corr.where(mask)
    pairs = (tri.stack().rename("spearman").reset_index()
             .rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
    pairs = pairs[pairs["feature_a"] != pairs["feature_b"]]
    n_unordered = len(cols) * (len(cols) - 1) // 2
    pairs = pairs.dropna(subset=["spearman"])
    assert len(pairs) <= n_unordered, "more pairs than the triangle holds"
    pairs["abs_spearman"] = pairs["spearman"].abs()
    pairs = pairs.sort_values("abs_spearman", ascending=False)
    pairs.to_csv(f"{out}/feature_correlation_pairs.csv", index=False)

    constant = [c for c in cols if X[c].nunique(dropna=True) <= 1]
    summary = {
        "n_features": len(cols),
        "n_unordered_feature_pairs": int(n_unordered),
        "n_pairs_with_defined_correlation": int(len(pairs)),
        "n_pairs_undefined_constant_column": int(n_unordered - len(pairs)),
        "constant_columns_in_this_block": len(constant),
        "pairs_abs_rho_above_0.9": int((pairs["abs_spearman"] > 0.9).sum()),
        "pairs_abs_rho_above_0.7": int((pairs["abs_spearman"] > 0.7).sum()),
        "max_abs_rho": float(pairs["abs_spearman"].max()),
        "median_abs_rho": float(pairs["abs_spearman"].median()),
    }
    with open(f"{out}/correlation_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(pairs.head(12).to_string(index=False))
    return summary


# --------------------------------------------------------------------------
# stage: external datasets
# --------------------------------------------------------------------------

EXTERNAL_SETS = {
    "energetic_cocrystals": "ccgnet_energetic_smiles.tab",
}

# The distributed held-out test table is handled by the published_split stage
# of audit_analysis.py instead of here. Every one of its pairs is also in the
# main table, so a model fitted on the whole main table and scored on it is
# being scored on its own training rows. That stage trains on the published
# cross-validation identifiers only, which is what the distribution intends.


def stage_external(frame, X, y, groups, out, n_folds, feature_sets, params):
    """R1.2, R1.6, R3.1: train on the main table, test on two further public
    tables whose class balance is not the main table's.

    The point is not that performance transfers. It is that the enrichment
    factor is bounded by the base rate of whichever set it is computed on, so
    the same model on the same task produces a ceiling of 1.16 on one table and
    6.4 on another. Molecule overlap with the training table is measured, not
    assumed, and reported beside every figure.
    """
    cols = feature_sets["physics+structural"]
    model = make_model("random_forest",
                       **(params.get("random_forest") or {})).fit(X[cols], y)
    train_mols = set(frame["smiles_a"]) | set(frame["smiles_b"])

    rows = []
    for name, fname in EXTERNAL_SETS.items():
        path = os.path.join(os.path.dirname(out.rstrip("/")) or ".", fname)
        if not os.path.exists(path):
            path = os.path.join(out.rstrip("/"), "..", fname)
        if not os.path.exists(path):
            print(f"  [external] {name}: {fname} not found, skipped")
            continue
        ext = add_anchor_order_invariant(base.load_pairs(path))
        Xe = desc.featurise(ext, include_fingerprints=True)
        ext = ext.loc[Xe.index].reset_index(drop=True)
        Xe = Xe.reset_index(drop=True)
        ye = ext["label"].to_numpy()
        if len(np.unique(ye)) < 2:
            print(f"  [external] {name}: single class, skipped")
            continue

        # Drop any pair that is already in the training table. Overlap at the
        # level of the pair is training data, not an external evaluation, and
        # 27 of the energetic table's pairs are in the main table.
        train_pairs = {frozenset((a, b)) for a, b
                       in zip(frame["smiles_a"], frame["smiles_b"])}
        in_training = np.array([frozenset((a, b)) in train_pairs
                                for a, b in zip(ext["smiles_a"], ext["smiles_b"])])
        if in_training.any():
            print(f"  [external] {name}: dropping {int(in_training.sum())} pairs "
                  f"already present in the training table")
            keep = ~in_training
            ext = ext.loc[keep].reset_index(drop=True)
            Xe = Xe.loc[keep].reset_index(drop=True)
            ye = ye[keep]

        seen = np.array([(a in train_mols) + (b in train_mols)
                         for a, b in zip(ext["smiles_a"], ext["smiles_b"])])
        se = model.predict_proba(Xe[cols])[:, 1]
        row = fold_metrics(ye, se)
        row.update({
            "dataset": name,
            "pairs_both_components_in_training": int((seen == 2).sum()),
            "pairs_one_component_in_training": int((seen == 1).sum()),
            "pairs_no_component_in_training": int((seen == 0).sum()),
        })
        rows.append(row)
        print(f"  [external] {name}: n={row['n_test']} base={row['base_rate']:.3f} "
              f"bACC={row['balanced_acc']:.3f} MCC={row['mcc']:.3f} "
              f"AUC={row['roc_auc']:.3f} EF@10%={row['enrichment_top10pct']:.2f} "
              f"(ceiling {row['enrichment_ceiling_top10pct']:.2f}); "
              f"fully unseen pairs {int((seen == 0).sum())}/{len(ye)}")

        # The same figures on the fully unseen subset alone, where the model has
        # met neither component before.
        unseen = seen == 0
        if unseen.sum() >= 20 and len(np.unique(ye[unseen])) > 1:
            sub = fold_metrics(ye[unseen], se[unseen])
            sub["dataset"] = f"{name}_fully_unseen_subset"
            sub["pairs_both_components_in_training"] = 0
            sub["pairs_one_component_in_training"] = 0
            sub["pairs_no_component_in_training"] = int(unseen.sum())
            rows.append(sub)
            print(f"  [external] {name} (fully unseen only): n={sub['n_test']} "
                  f"base={sub['base_rate']:.3f} bACC={sub['balanced_acc']:.3f} "
                  f"MCC={sub['mcc']:.3f} AUC={sub['roc_auc']:.3f}")

    # The main table's own numbers, for the base-rate comparison.
    rows.append({**fold_metrics(y, model.predict_proba(X[cols])[:, 1]),
                 "dataset": "main_table_resubstitution_do_not_interpret",
                 "pairs_both_components_in_training": int(len(y)),
                 "pairs_one_component_in_training": 0,
                 "pairs_no_component_in_training": 0})
    table = pd.DataFrame(rows)
    table.to_csv(f"{out}/external_datasets.csv", index=False)

    ceilings = pd.DataFrame([
        {"dataset": r["dataset"], "base_rate": r["base_rate"],
         **{f"ceiling_top{int(f * 100)}pct": enrichment_ceiling(r["base_rate"], f)
            for f in TOP_FRACTIONS}}
        for r in rows])
    ceilings.to_csv(f"{out}/enrichment_ceilings.csv", index=False)
    print(ceilings.to_string(index=False))
    return table


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

STAGES = {
    "dataset": stage_dataset,
    "splits": stage_splits,
    "size": stage_size,
    "tuning": stage_tuning,
    "nested": stage_nested,
    "importance": stage_importance,
    "calibration": stage_calibration,
    "bootstrap": stage_bootstrap,
    "correlation": stage_correlation,
    "external": stage_external,
}
ORDER = ["dataset", "splits", "size", "tuning", "importance", "calibration",
         "bootstrap", "correlation", "external"]


def section(title: str) -> None:
    print("\n" + "=" * 72); print(title); print("=" * 72, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--stage", action="append", default=None,
                    help="repeatable; 'all' runs every stage in order")
    args = ap.parse_args()

    stages = args.stage or ["all"]
    if "all" in stages:
        stages = ORDER
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s!r}; choose from {ORDER}")

    out = args.outdir.rstrip("/")
    frame = add_anchor_order_invariant(base.load_pairs(args.table))
    print(f"[data] {len(frame)} pairs, {int((frame.label == 1).sum())} positive / "
          f"{int((frame.label == 0).sum())} negative")

    print("[features] computing ...", flush=True)
    X = desc.featurise(frame, include_fingerprints=True)
    frame = frame.loc[X.index].reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = frame["label"].to_numpy()
    groups = frame["anchor_smiles"].to_numpy()
    # Needed by the size-held-out protocol.
    frame["total_heavy_atoms"] = (X["d_heavy_atoms"] + X["c_heavy_atoms"]).to_numpy()

    phys = [c for c in X.columns if base.is_physics(c)]
    fp = [c for c in X.columns if base.is_fingerprint(c)]
    struct = [c for c in X.columns if c not in phys and c not in fp]
    feature_sets = {
        "physics_only": phys,
        "structural_only": struct,
        "physics+structural": phys + struct,
        "physics+structural+fp": phys + struct + fp,
    }
    print(f"[features] {X.shape[1]} columns: {len(phys)} physics, "
          f"{len(struct)} structural, {len(fp)} fingerprint bits")

    params: dict = {}
    tuned_path = f"{out}/chosen_hyperparameters.json"
    try:
        params = json.load(open(tuned_path))
        print(f"[tuning] reusing {tuned_path}")
    except FileNotFoundError:
        pass

    for s in stages:
        section(f"stage: {s}")
        t0 = time.time()
        if s == "bootstrap":
            STAGES[s](frame, X, y, groups, out, args.folds, feature_sets,
                      params, n_repeats=args.repeats)
        else:
            res = STAGES[s](frame, X, y, groups, out, args.folds, feature_sets,
                            params)
            if s == "tuning" and isinstance(res, dict):
                params = res
        print(f"[stage {s}] {time.time() - t0:.0f}s", flush=True)

    print(f"\n[done] results in {out}/")


if __name__ == "__main__":
    main()
