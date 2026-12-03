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


BUILDERS = [table_protocols, table_models, table_penalty, table_external,
            table_folds, table_importance, table_calibration, table_threshold,
            table_correlation, table_hyperparameters, table_constant]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    chunks = []
    for i, fn in enumerate(BUILDERS, start=1):
        title, body = fn(args.results)
        text = f"**Table R{i}.** {title}\n\n{body}\n"
        with open(f"{args.outdir}/R{i}.md", "w") as fh:
            fh.write(text)
        chunks.append(text)
        print(f"[table R{i}] {title}")
    with open(f"{args.outdir}/tables.md", "w") as fh:
        fh.write("\n\n".join(chunks))
    print(f"[done] {args.outdir}/tables.md")


if __name__ == "__main__":
    main()
