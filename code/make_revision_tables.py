"""Render the revised manuscript's tables straight from the result CSVs.

Every table in the revision is generated here rather than typed, so a number in
the manuscript cannot drift from the number the analysis produced. Writes one
markdown file per table into --outdir, plus tables.md holding all of them.

Usage:
    python3 make_revision_tables.py --results ../results/revision --outdir ../results/revision/tables
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

PROTOCOL_LABEL = {
    "random": "Random over pairs",
    "anchor_held_out": "Anchor held out",
    "one_unseen": "One component unseen",
    "both_unseen": "Both components unseen",
    "size_held_out": "Size band held out",
}
MODEL_LABEL = {
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "extra_trees": "Extremely randomised trees",
    "grad_boost": "Histogram gradient boosting",
    "naive_bayes": "Gaussian naive Bayes",
}
DATASET_LABEL = {
    "ccgnet_heldout_test": "Distributed held-out test set",
    "energetic_cocrystals": "Energetic co-crystals",
    "energetic_cocrystals_fully_unseen_subset":
        "Energetic co-crystals, pairs sharing no component with training",
}
FEATURE_LABEL = {
    "physics_only": "Pair descriptors only",
    "structural_only": "Molecular descriptors only",
    "physics+structural": "Pair + molecular",
    "physics+structural+fp": "Pair + molecular + fingerprints",
}


def md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in frame.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def f3(x) -> str:
    return "-" if pd.isna(x) else f"{x:.3f}"


def f2(x) -> str:
    return "-" if pd.isna(x) else f"{x:.2f}"


def table_protocols(res: str) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/protocol_comparison.csv")
    out = pd.DataFrame({
        "Feature set": d["feature_set"].map(FEATURE_LABEL),
        "Protocol": d["protocol"].map(PROTOCOL_LABEL),
        "Test pairs per fold": d["n_test"].round(0).astype(int),
        "Balanced accuracy": [f"{a:.3f} ± {b:.3f}" for a, b in
                              zip(d["balanced_acc"], d["balanced_acc_sd"])],
        "MCC": [f"{a:.3f} ± {b:.3f}" for a, b in zip(d["mcc"], d["mcc_sd"])],
        "ROC-AUC": d["roc_auc"].map(f3),
        "EF at top 10%": d["enrichment_top10pct"].map(f3),
        "EF ceiling": d["enrichment_ceiling_top10pct"].map(f3),
    })
    return "Protocol and feature set, random forest", md(out)


def table_models(res: str) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/tuned_model_families.csv")
    out = pd.DataFrame({
        "Model": d["model"].map(MODEL_LABEL),
        "Protocol": d["protocol"].map(PROTOCOL_LABEL),
        "Balanced accuracy": [f"{a:.3f} ± {b:.3f}" for a, b in
                              zip(d["balanced_acc"], d["balanced_acc_sd"])],
        "MCC": d["mcc"].map(f3),
        "ROC-AUC": d["roc_auc"].map(f3),
        "EF at top 10%": d["enrichment_top10pct"].map(f3),
        "EF ceiling": d["enrichment_ceiling_top10pct"].map(f3),
    })
    return "Tuned model families", md(out)


def table_penalty(res: str) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/penalty_confidence_intervals.csv")
    out = pd.DataFrame({
        "Metric": d["metric"].replace({"balanced_acc": "Balanced accuracy",
                                       "mcc": "MCC"}),
        "Strict protocol": d["strict_protocol"].map(PROTOCOL_LABEL),
        "Penalty against a random split": [
            f"{m:.3f} (95% CI {lo:.3f} to {hi:.3f})"
            for m, lo, hi in zip(d["penalty_mean"], d["penalty_lo95"],
                                 d["penalty_hi95"])],
        "Repeats": d["n_repeats"],
    })
    return "Penalty for a stricter protocol, over repeated partitions", md(out)


def table_external(res: str) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/external_datasets.csv")
    d = d[~d["dataset"].str.startswith("main_table_resubstitution")]
    out = pd.DataFrame({
        "Data set": [DATASET_LABEL.get(v, v) for v in d["dataset"]],
        "Pairs": d["n_test"],
        "Base rate": d["base_rate"].map(f3),
        "Pairs with neither component in training": d["pairs_no_component_in_training"],
        "Balanced accuracy": d["balanced_acc"].map(f3),
        "MCC": d["mcc"].map(f3),
        "ROC-AUC": d["roc_auc"].map(f3),
        "EF at top 10%": d["enrichment_top10pct"].map(f2),
        "EF ceiling at top 10%": d["enrichment_ceiling_top10pct"].map(f2),
    })
    return "Two further public data sets", md(out)


def table_folds(res: str) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/fold_composition.csv")
    out = pd.DataFrame({
        "Protocol": d["protocol"].map(PROTOCOL_LABEL),
        "Fold": d["fold"],
        "Train pairs": d["train_pairs"],
        "Train +": d["train_pos"], "Train -": d["train_neg"],
        "Test pairs": d["test_pairs"],
        "Test +": d["test_pos"], "Test -": d["test_neg"],
        "Test base rate": d["test_base_rate"].map(f3),
        "Test pairs with a component seen in training":
            d["test_pairs_both_components_seen"] + d["test_pairs_one_component_seen"],
    })
    return "Class counts per fold, every protocol", md(out)


def table_importance(res: str, top: int = 12) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/permutation_importance_across_folds.csv")
    rows = []
    for protocol in ("anchor_held_out", "both_unseen"):
        sub = d[d.protocol == protocol].nlargest(top, "mean")
        for _, r in sub.iterrows():
            rows.append({
                "Protocol": PROTOCOL_LABEL[protocol],
                "Feature": r["feature"],
                "Block": r["block"],
                "Mean importance": f"{r['mean']:+.4f} ± {0.0 if pd.isna(r['std']) else r['std']:.4f}",
                "Mean rank": f"{r['rank_mean']:.1f}",
                "Best rank": int(r["rank_best"]),
                "Worst rank": int(r["rank_worst"]),
            })
    return "Permutation importance over every fold", md(pd.DataFrame(rows))


def table_calibration(res: str) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/calibration.csv")
    d = d[d.protocol == "both_unseen"]
    out = pd.DataFrame({
        "Predicted probability bin": [f"{a:.1f}-{b:.1f}" for a, b in
                                      zip(d["bin_low"], d["bin_high"])],
        "Pairs": d["n"],
        "Mean predicted": d["mean_predicted"].map(f3),
        "Observed positive rate": d["observed_positive_rate"].map(f3),
    })
    return "Calibration under the component-disjoint protocol", md(out)


def table_threshold(res: str) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/threshold_sweep.csv")
    d = d[(d.protocol == "both_unseen")
          & (d.threshold.round(2).isin([0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9]))]
    out = pd.DataFrame({
        "Threshold": d["threshold"].map(lambda x: f"{x:.2f}"),
        "Balanced accuracy": d["balanced_acc"].map(f3),
        "MCC": d["mcc"].map(f3),
        "Precision": d["precision"].map(f3),
        "Recall": d["recall"].map(f3),
        "Share called positive": d["predicted_positive_share"].map(f3),
    })
    return "Metrics against the decision threshold, component-disjoint protocol", md(out)


def table_correlation(res: str, top: int = 10) -> tuple[str, str]:
    d = pd.read_csv(f"{res}/feature_correlation_pairs.csv").nlargest(top, "abs_spearman")
    out = pd.DataFrame({
        "Feature": d["feature_a"], "Feature ": d["feature_b"],
        "Spearman rho": d["spearman"].map(f3),
    })
    return "Most strongly correlated feature pairs", md(out)


def table_hyperparameters(res: str) -> tuple[str, str]:
    """Selected hyperparameters, read from the file the tuning stage wrote."""
    with open(f"{res}/chosen_hyperparameters.json") as fh:
        chosen = json.load(fh)
    rows = []
    for family, params in chosen.items():
        setting = ("no tunable hyperparameter" if not params
                   else "; ".join(f"{k} = {v}" for k, v in params.items()))
        rows.append({"Model family": MODEL_LABEL.get(family, family),
                     "Selected setting": setting})
    return ("Hyperparameters selected inside the training part of each evaluation",
            md(pd.DataFrame(rows)))


def table_constant(res: str) -> tuple[str, str]:
    """Feature columns that take one value across the whole table."""
    d = pd.read_csv(f"{res}/constant_features.csv")
    col = "feature" if "feature" in d.columns else d.columns[0]
    kind = ["delta-pKa term" if "pka" in str(v).lower() else "fingerprint bit"
            for v in d[col]]
    out = pd.DataFrame({"Feature column": d[col], "Kind": kind})
    return "Feature columns carrying no information", md(out)


def table_baserate(res: str) -> tuple[str, str]:
    """Metrics on one fixed set of predictions as the base rate is resampled."""
    d = pd.read_csv(f"{res}/base_rate_sensitivity.csv")
    out = pd.DataFrame({
        "Base rate": d["target_base_rate"].map(f3),
        "n": d["n_evaluated"].astype(int),
        "Balanced acc.": d["balanced_acc"].map(f3),
        "ROC-AUC": d["roc_auc"].map(f3),
        "MCC": d["mcc"].map(f3),
        "Precision": d["precision"].map(f3),
        "Brier": d["brier"].map(f3),
        "EF 10%": d["enrichment_top10pct"].map(f2),
        "EF ceiling 10%": d["enrichment_ceiling_top10pct"].map(f2),
    })
    return ("Effect of the evaluation set's base rate on each metric, with the "
            "model and its predictions held fixed", md(out))


def table_sizebands(res: str) -> tuple[str, str]:
    """Per-band results of the molecule-level size-held-out protocol."""
    d = pd.read_csv(f"{res}/molecule_size_held_out.csv")
    out = pd.DataFrame({
        "Band": d["band"].astype(int),
        "Heavy atoms held out": [
            f"{int(a)}-{int(b)}" for a, b in
            zip(d["min_test_molecule_size"], d["max_test_molecule_size"])],
        "Test pairs": d["n_test"].astype(int),
        "Training pairs": d["n_train"].astype(int),
        "Test base rate": d["test_base_rate"].map(f3),
        "Balanced acc.": d["balanced_acc"].map(f3),
        "MCC": d["mcc"].map(f3),
        "ROC-AUC": d["roc_auc"].map(f3),
    })
    return ("Molecule-level size-held-out protocol, by band. Both components of "
            "every test pair fall inside the band", md(out))


def table_matched(res: str) -> tuple[str, str]:
    """Component-disjoint folds against random splits of the same training size."""
    d = pd.read_csv(f"{res}/matched_training_size.csv")
    out = pd.DataFrame({
        "Fold": d["fold"].astype(int),
        "Training pairs": d["n_train"].astype(int),
        "Test pairs": d["n_test"].astype(int),
        "Component-disjoint bal. acc.": d["strict_balanced_acc"].map(f3),
        "Size-matched random bal. acc.": d["matched_random_balanced_acc"].map(f3),
        "Component-disjoint MCC": d["strict_mcc"].map(f3),
        "Size-matched random MCC": d["matched_random_mcc"].map(f3),
    })
    return ("Component-disjoint folds against random splits subsampled to the "
            "same training size", md(out))


def table_representation(res: str) -> tuple[str, str]:
    """The four protocols under the anchor-based and order-invariant features."""
    d = pd.read_csv(f"{res}/representation_comparison.csv")
    label = {"anchor_based": "Anchor and partner roles",
             "symmetric": "Order-invariant (sum and absolute difference)"}
    out = pd.DataFrame({
        "Representation": [label.get(v, v) for v in d["representation"]],
        "Features": d["n_features"].astype(int),
        "Protocol": [PROTOCOL_LABEL.get(v, v) for v in d["protocol"]],
        "Balanced acc.": d["balanced_acc"].map(f3),
        "MCC": d["mcc"].map(f3),
    })
    return ("The four protocols under a representation that assigns the two "
            "components to roles and under one that does not", md(out))


def table_repartition(res: str) -> tuple[str, str]:
    """Paired protocol penalties with empirical repartition intervals."""
    d = pd.read_csv(f"{res}/repartition_intervals.csv")
    out = pd.DataFrame({
        "Metric": ["Balanced accuracy" if m == "balanced_acc" else "MCC"
                   for m in d["metric"]],
        "Stricter protocol": [PROTOCOL_LABEL.get(v, v)
                              for v in d["strict_protocol"]],
        "Partitions": d["n_partitions"].astype(int),
        "Paired penalty": d["paired_penalty_mean"].map(f3),
        "SD": d["paired_penalty_sd"].map(f3),
        "Repartition interval": [f"{lo:.3f} to {hi:.3f}" for lo, hi in
                                 zip(d["repartition_interval_lo"],
                                     d["repartition_interval_hi"])],
    })
    return ("Penalty for a stricter protocol, paired within each partition, "
            "with empirical repartition intervals over 50 partitions", md(out))


def table_ablation(res: str) -> tuple[str, str]:
    """Paired feature-ablation differences, fold by fold on identical splits."""
    d = pd.read_csv(f"{res}/ablation_paired_differences.csv")
    out = pd.DataFrame({
        "Protocol": [PROTOCOL_LABEL.get(v, v) for v in d["protocol"]],
        "Metric": ["Balanced accuracy" if m == "balanced_acc" else "MCC"
                   for m in d["metric"]],
        "From": [FEATURE_LABEL.get(v, v) for v in d["from_feature_set"]],
        "To": [FEATURE_LABEL.get(v, v) for v in d["to_feature_set"]],
        "Folds": d["n_folds"].astype(int),
        "Paired difference": d["paired_mean_difference"].map(f3),
        "SD": d["paired_sd"].map(f3),
        "Fold range": [f"{lo:.3f} to {hi:.3f}" for lo, hi in
                       zip(d["min_fold_difference"], d["max_fold_difference"])],
        "Folds improved": d["folds_improved"].astype(int),
    })
    return ("Effect of adding a feature block, computed paired fold by fold on "
            "identical splits", md(out))


def table_nested(res: str) -> tuple[str, str]:
    """Model families under nested hyperparameter selection."""
    d = pd.read_csv(f"{res}/tuned_model_families_nested.csv")
    out = pd.DataFrame({
        "Model family": [MODEL_LABEL.get(v, v) for v in d["model"]],
        "Protocol": [PROTOCOL_LABEL.get(v, v) for v in d["protocol"]],
        "Balanced acc.": d["balanced_acc"].map(f3),
        "MCC": d["mcc"].map(f3),
        "ROC-AUC": d["roc_auc"].map(f3),
    })
    return ("Model families with hyperparameters selected inside each outer "
            "training fold", md(out))


def table_nested_picks(res: str) -> tuple[str, str]:
    """Which setting the inner loop selected, per fold."""
    d = pd.read_csv(f"{res}/nested_selected_hyperparameters.csv")
    out = pd.DataFrame({
        "Model family": [MODEL_LABEL.get(v, v) for v in d["model"]],
        "Protocol": [PROTOCOL_LABEL.get(v, v) for v in d["protocol"]],
        "Fold": d["fold"].astype(int),
        "Training pairs": d["n_train"].astype(int),
        "Selected setting": d["selected"],
        "Inner ROC-AUC": d["inner_roc_auc"].map(f3),
    })
    return ("Hyperparameters selected by the inner loop of each outer training "
            "fold", md(out))


def table_solvation(res: str) -> tuple[str, str]:
    """What the component SMILES do and do not establish about solvation."""
    with open(f"{res}/solvate_report.json") as fh:
        r = json.load(fh)
    rows = [
        ("Distinct component molecules", r["distinct_molecules"]),
        ("Components that are water", r["components_that_are_water"]),
        ("Components that are a common laboratory solvent",
         r["components_that_are_a_common_solvent"]),
        ("Component SMILES with more than one fragment",
         r["multi_fragment_component_smiles"]),
        ("Components with three or fewer heavy atoms",
         r["components_with_three_or_fewer_heavy_atoms"]),
    ]
    out = pd.DataFrame(rows, columns=["Quantity", "Count"])
    return ("Solvation checks on the component SMILES. These counts establish "
            "that no record stands in for a hydrate or solvate; they do not "
            "establish that the crystal form behind a positive record is "
            "unsolvated", md(out))


def table_gnn(res: str) -> tuple[str, str]:
    """The pair graph neural network under the four protocols."""
    d = pd.read_csv(f"{res}/gnn_protocol_comparison.csv")
    out = pd.DataFrame({
        "Protocol": [PROTOCOL_LABEL.get(v, v) for v in d["protocol"]],
        "Folds": d["n_folds"].astype(int) if "n_folds" in d else d.get("folds"),
        "Balanced acc.": d["balanced_acc"].map(f3),
        "MCC": d["mcc"].map(f3),
        "ROC-AUC": d["roc_auc"].map(f3),
    })
    return ("A pair graph neural network implemented for this work, under the "
            "four protocols on the same curated table. It is a re-implementation "
            "in the architectural family of the published models and is not "
            "either of them", md(out))

def table_representation_runs(res: str) -> tuple[str, str]:
    """The protocol penalty for every representation, over repeated runs.

    The point of the table is the last column. Every row is measured on the
    same partitions, so the penalties are paired, and the two neural rows carry
    the spread over repeated weight initialisations so that a single lucky run
    cannot carry the comparison.
    """
    with open(f"{res}/gnn_penalty_summary.json") as fh:
        pen = json.load(fh)
    with open(f"{res}/gnn_seed_summary.json") as fh:
        seeds = json.load(fh)

    label = {"random_forest": "Random forest", "extra_trees": "Extremely randomized trees",
             "grad_boost": "Histogram gradient boosting", "logistic": "Logistic regression",
             "naive_bayes": "Gaussian naive Bayes"}
    rows = []
    for key in ("random_forest", "extra_trees", "grad_boost", "logistic", "naive_bayes"):
        fam = pen["descriptor_families"][key]
        strict = fam["balanced_acc_both_unseen"]
        rows.append({"Model": label[key], "Representation": "Per-molecule descriptors",
                     "Runs": "1", "Random": f3(strict + fam["penalty_balanced_acc"]),
                     "Component-disjoint": f3(strict),
                     "Penalty": f3(fam["penalty_balanced_acc"])})

    def neural(tag, model, rep):
        if tag not in seeds:
            return
        g = seeds[tag]
        def pm(key, fmt=f3):
            v = g[key]
            return fmt(v["mean"]) if v["n_runs"] < 2 else f"{fmt(v['mean'])} ± {fmt(v['sd'])}"
        rows.append({"Model": model, "Representation": rep, "Runs": str(g["n_runs"]),
                     "Random": pm("balanced_acc_random"),
                     "Component-disjoint": pm("balanced_acc_both_unseen"),
                     "Penalty": pm("penalty_balanced_acc")})

    neural("fp_mlp", "Fingerprint network", "Morgan fingerprints only")
    neural("pair_gnn", "Pair graph network", "Molecular graphs with descriptors")

    out = pd.DataFrame(rows)[["Model", "Representation", "Runs", "Random",
                              "Component-disjoint", "Penalty"]]
    return ("Balanced accuracy under a random split over pairs and under the "
            "component-disjoint protocol, and the penalty between them, for every "
            "representation evaluated in this work. All rows use the same five "
            "partitions, so the penalties are paired. For the two neural rows the "
            "value is the mean over repeated weight initialisations, with the "
            "standard deviation over those runs where there is more than one; the "
            "partitions are identical across runs. A penalty is read together with the "
            "random-split score beside it: the two weakest rows lose little "
            "because they learn little", md(out))


BUILDERS = [table_protocols, table_models, table_penalty, table_external,
            table_folds, table_importance, table_calibration, table_threshold,
            table_correlation, table_hyperparameters, table_constant,
            table_baserate, table_sizebands, table_matched,
            table_representation, table_repartition, table_ablation,
            table_nested, table_nested_picks, table_solvation, table_gnn,
            table_representation_runs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    chunks = []
    missing = []
    for i, fn in enumerate(BUILDERS, start=1):
        # A table whose result file has not been produced yet is skipped and
        # named at the end, rather than stopping the whole run. The assembly
        # step still fails on any token that cannot be resolved, so a skipped
        # table cannot reach a document unnoticed.
        try:
            title, body = fn(args.results)
        except FileNotFoundError as exc:
            missing.append((f"R{i}", fn.__name__, os.path.basename(str(exc.filename))))
            print(f"[table R{i}] SKIPPED, missing {os.path.basename(str(exc.filename))}")
            continue
        text = f"**Table R{i}.** {title}\n\n{body}\n"
        with open(f"{args.outdir}/R{i}.md", "w") as fh:
            fh.write(text)
        chunks.append(text)
        print(f"[table R{i}] {title}")
    if missing:
        print("\n[incomplete] these tables were not produced:")
        for ref, fn_name, fname in missing:
            print(f"  {ref}  {fn_name}  needs {fname}")
    with open(f"{args.outdir}/tables.md", "w") as fh:
        fh.write("\n\n".join(chunks))
    print(f"[done] {args.outdir}/tables.md")


if __name__ == "__main__":
    main()
