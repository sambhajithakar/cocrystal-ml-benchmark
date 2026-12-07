#!/usr/bin/env python3
"""A fingerprint-only neural network over the same folds (26 Oct 2026 pipeline).

Purpose. Section 3.11 shows that the component-disjoint penalty is 0.067 for a
pair graph network and 0.171 to 0.185 for the tree ensembles on descriptors, so
the size of the penalty is not a property of the data alone. Two points do not
establish a trend. This script adds a third representation that is neither a
tree ensemble nor a graph: a multilayer perceptron whose only input is the
Morgan fingerprints of the two components, combined in an order-free way.

The prediction is that this representation pays a LARGE penalty, because a
fingerprint bit names a substructure of a specific molecule, so a model built
on fingerprints alone can only recognise molecules it has met. If that holds,
the ordering across the three representations is mechanistic rather than
incidental: the penalty tracks how far a representation relies on molecule
identity instead of on pair compatibility.

Folds. iter_splits is called with the module-level SEED, exactly as the
descriptor models and the graph network call it, so every number produced here
is measured on the same partitions and the comparison is paired fold by fold.
--init-seed sets weight initialisation and mini-batch order only.

Writes <outdir>/fp_mlp_protocol_comparison.csv and fp_mlp_per_fold.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_analysis import (add_anchor_order_invariant, fold_metrics,   # noqa: E402
                               iter_splits, summarise)

RDLogger.DisableLog("rdApp.*")
SEED = 0
N_BITS = 1024
RADIUS = 2


class PairMLP(nn.Module):
    """Two hidden layers over the order-free fingerprint pair representation."""

    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def pair_features(frame: pd.DataFrame) -> np.ndarray:
    """Sum and absolute difference of the two component fingerprints.

    Both operations are symmetric in the two components, so exchanging the
    input columns leaves the feature vector unchanged and no anchor rule enters.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
    cache: dict[str, np.ndarray] = {}

    def fp(smiles: str) -> np.ndarray:
        if smiles not in cache:
            mol = Chem.MolFromSmiles(smiles)
            arr = np.zeros(N_BITS, dtype=np.float32)
            if mol is not None:
                for bit in gen.GetFingerprint(mol).GetOnBits():
                    arr[bit] = 1.0
            cache[smiles] = arr
        return cache[smiles]

    rows = []
    for a, b in zip(frame["smiles_a"], frame["smiles_b"]):
        fa, fb = fp(a), fp(b)
        rows.append(np.concatenate([fa + fb, np.abs(fa - fb)]))
    return np.asarray(rows, dtype=np.float32)


def train_one(model, opt, batches, pos_weight, device) -> float:
    model.train()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    total, n = 0.0, 0
    for xb, yb in batches:
        opt.zero_grad()
        loss = lossf(model(xb.to(device)), yb.to(device))
        loss.backward()
        opt.step()
        total += float(loss.detach()) * len(yb)
        n += len(yb)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, X, idx, batch_size, device) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(idx), batch_size):
        sl = idx[start:start + batch_size]
        out.append(torch.sigmoid(model(torch.from_numpy(X[sl]).to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--protocols", default="random,anchor_held_out,one_unseen,both_unseen")
    ap.add_argument("--init-seed", type=int, default=SEED)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(args.init_seed)
    np.random.seed(args.init_seed)
    device = torch.device("cpu")

    raw = pd.read_csv(args.table, sep="\t", header=None,
                      names=["smiles_a", "smiles_b", "label", "pair_id"])
    frame = add_anchor_order_invariant(raw)
    y = frame["label"].to_numpy().astype(int)
    groups = frame["anchor_smiles"].to_numpy()
    print(f"[fp-mlp] {len(frame)} pairs, {y.sum()} positive", flush=True)

    X = pair_features(frame)
    print(f"[fp-mlp] {X.shape[1]} order-free fingerprint features", flush=True)

    results, per_fold = [], []
    for protocol in args.protocols.split(","):
        protocol = protocol.strip()
        folds = []
        for k, (tr, te) in enumerate(iter_splits(frame, y, groups, protocol,
                                                 args.folds, SEED), start=1):
            if len(np.unique(y[tr])) < 2:
                continue
            started = time.time()
            model = PairMLP(X.shape[1], hidden=args.hidden).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
            n_pos = int(y[tr].sum())
            n_neg = int(len(tr) - n_pos)
            pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)

            rng = np.random.default_rng(args.init_seed * 1000 + k)
            for epoch in range(args.epochs):
                order = rng.permutation(tr)
                batches = []
                for start in range(0, len(order), args.batch):
                    sl = order[start:start + args.batch]
                    batches.append((torch.from_numpy(X[sl]),
                                    torch.from_numpy(y[sl].astype(np.float32))))
                loss = train_one(model, opt, batches, pos_weight, device)
                if (epoch + 1) % 20 == 0:
                    print(f"  [{protocol} fold {k}] epoch {epoch + 1} "
                          f"loss {loss:.4f} ({time.time() - started:.0f}s)", flush=True)

            score = predict(model, X, te, args.batch * 8, device)
            metrics = fold_metrics(y[te], score)
            metrics.update(protocol=protocol, fold=k)
            folds.append(metrics)
            per_fold.append(metrics)
            print(f"  [{protocol} fold {k}] n_test {len(te)} "
                  f"bACC {metrics['balanced_acc']:.3f} MCC {metrics['mcc']:.3f} "
                  f"AUC {metrics['roc_auc']:.3f} ({time.time() - started:.0f}s)", flush=True)
        if folds:
            results.append(summarise(folds, protocol=protocol,
                                     model="fp_mlp", n_features=X.shape[1]))

    out = pd.DataFrame(results)
    out.to_csv(f"{args.outdir}/fp_mlp_protocol_comparison.csv", index=False)
    pd.DataFrame(per_fold).to_csv(f"{args.outdir}/fp_mlp_per_fold.csv", index=False)
    with open(f"{args.outdir}/fp_mlp_config.json", "w") as fh:
        json.dump({"epochs": args.epochs, "hidden": args.hidden,
                   "batch": args.batch, "folds": args.folds,
                   "fingerprint_bits": N_BITS, "fingerprint_radius": RADIUS,
                   "feature_dim": int(X.shape[1]),
                   "init_seed": args.init_seed, "fold_seed": SEED,
                   "parameters": sum(p.numel() for p in
                                     PairMLP(X.shape[1], hidden=args.hidden).parameters()),
                   "symmetric_pair_representation": True,
                   "uses_descriptors": False,
                   "uses_component_frequency": False}, fh, indent=2)
    print(out[["protocol", "balanced_acc", "mcc", "roc_auc"]].to_string(index=False))
    print(f"[done] {args.outdir}/fp_mlp_protocol_comparison.csv")


if __name__ == "__main__":
    main()
