"""Assemble a manuscript from a template whose numbers are tokens, not text.

The template holds three kinds of placeholder:

  {{table:R3}}
      inserts results/revision/tables/R3.md

  {{v:protocol_comparison|feature_set=physics+structural,protocol=both_unseen|balanced_acc|.3f}}
      looks the value up in results/revision/protocol_comparison.csv, in the row
      matching the filters, and formats it

  {{j:correlation_summary|max_abs_rho|.2f}}
      the same for a key of a JSON report

Writing the manuscript this way means a number in the text cannot disagree with
the number in the result file: if the analysis is re-run and a value moves, the
sentence moves with it, and a token that matches no row is an error rather than
a stale figure.

Usage:
    python3 assemble_manuscript.py --template manuscript_revised.md \
        --results ../results/revision --out manuscript_assembled.md
"""

from __future__ import annotations

import argparse
import json
import os
import re

import pandas as pd
import textwrap

TOKEN = re.compile(r"\{\{(table|v|j):([^}]+)\}\}")


def fmt(value, spec: str) -> str:
    if spec in ("", "s"):
        return str(value)
    if spec.endswith("d"):
        return format(int(round(float(value))), spec)
    return format(float(value), spec)


def resolve(kind: str, body: str, results: str, relabel: dict | None = None) -> str:
    if kind == "table":
        name = body.strip()
        path = os.path.join(results, "tables", f"{name}.md")
        with open(path) as fh:
            text = fh.read().rstrip("\n")
        # The generator numbers its tables R1..Rn. The manuscript and the
        # Supporting Information each give them their own final numbering, so
        # the caption is rewritten here rather than being typed twice.
        if relabel and name in relabel:
            text = text.replace(f"**Table {name}.**", f"**{relabel[name]}.**", 1)
        return text

    parts = body.split("|")
    if kind == "j":
        name, key, spec = (parts + ["", ""])[:3]
        with open(os.path.join(results, f"{name.strip()}.json")) as fh:
            data = json.load(fh)
        # A dotted key walks into nested objects, so a report that groups its
        # numbers under a heading can be addressed without flattening the file.
        k = key.strip()
        if k in data:
            return fmt(data[k], spec.strip())
        node = data
        for part in k.split("."):
            node = node[part]
        return fmt(node, spec.strip())

    name, filters, column, spec = (parts + ["", "", "", ""])[:4]
    frame = pd.read_csv(os.path.join(results, f"{name.strip()}.csv"))
    sel = frame
    for clause in filters.split(","):
        clause = clause.strip()
        if not clause:
            continue
        key, _, want = clause.partition("=")
        sel = sel[sel[key.strip()].astype(str) == want.strip()]
    if len(sel) != 1:
        raise SystemExit(
            f"token {{{{v:{body}}}}} matched {len(sel)} rows, expected exactly 1")
    return fmt(sel.iloc[0][column.strip()], spec.strip())


def reflow(text: str, width: int = 95) -> str:
    """Rewrap prose paragraphs after substitution.

    A token is replaced by a number much shorter than itself, which leaves the
    source wrapped at ragged widths. Tables, headings, lists and blank lines are
    left exactly as they are.
    """
    out = []
    for block in text.split("\n\n"):
        stripped = block.lstrip()
        if (not stripped or stripped[0] in "|#*-^\\" or stripped.startswith("(")
                or re.match(r"\d+[.)]\s", stripped)):
            out.append(block)
            continue
        out.append(textwrap.fill(" ".join(block.split()), width=width))
    return "\n\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--relabel", default="",
                    help="comma list such as R1=Table 1,R5=Table S1")
    args = ap.parse_args()

    relabel = {}
    for clause in args.relabel.split(","):
        if clause.strip():
            key, _, value = clause.partition("=")
            relabel[key.strip()] = value.strip()

    text = open(args.template, encoding="utf-8").read()
    n = 0

    def sub(match: re.Match) -> str:
        nonlocal n
        n += 1
        return resolve(match.group(1), match.group(2), args.results, relabel)

    out = reflow(TOKEN.sub(sub, text))
    if "{{" in out:
        leftover = sorted(set(re.findall(r"\{\{[^}]*\}\}", out)))
        raise SystemExit(f"unresolved placeholders remain: {leftover}")
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(out)
    print(f"[done] {args.out}: {n} tokens resolved from {args.results}")


if __name__ == "__main__":
    main()
