"""A graph neural network for co-crystal formability, under the same protocols.

Why this file exists
--------------------
Reviewer 1 asked for an established published architecture to be re-evaluated
under the strict protocol, so that the protocol penalty is not an artefact of
using only feature-based classifiers. CCGNet itself cannot be run here: its
featuriser imports the CCDC Python API, which is commercial and is not
distributed with the code, and its released weights are TensorFlow 1
checkpoints for which no build exists on current Python. The attempt and its
error output are recorded in results/revision/reproduction_attempt.md.

What this is instead: the CCGNet family's architecture, re-implemented from the
published description with open-source featurisation only. Multi-channel graph
convolution over each molecular graph (one channel per bond order, as in the
Graph-CNN block CCGNet builds on), global pooling, fusion of the two molecule
embeddings, concatenation of the prior-knowledge pair descriptors, and an MLP
head. It is NOT CCGNet and is not described as CCGNet anywhere: it has no CSD
hydrogen-bond typing and no 3D information, so its absolute numbers are not
comparable with the published ones. What it supports is the within-this-study
comparison it was built for, which is whether a deep graph model pays the same
protocol penalty as the feature-based models on identical splits.

The pair representation is symmetric by construction. The two molecule
embeddings enter only as their sum and the absolute value of their difference,
so exchanging the two components cannot change the input, and no component
frequency computed over the whole data set is used anywhere. That also answers
the leakage question raised against the anchor-based representation.

Usage:
    python3 gnn_baseline.py --table ../results/ccgnet_pairs_smiles.tab \
        --outdir ../results/revision [--epochs 40] [--protocols random,both_unseen]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import descriptors as desc                                    # noqa: E402
from revision_analysis import (add_anchor_order_invariant, fold_metrics,   # noqa: E402
                               iter_splits, summarise)

RDLogger.DisableLog("rdApp.*")
SEED = 0
MAX_ATOMS = 56                      # the largest component has 54 atoms
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]
BOND_CHANNELS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
                 Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
HYBRID = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
          Chem.HybridizationType.SP3]


def atom_features(atom: Chem.Atom) -> list[float]:
    symbol = atom.GetSymbol()
    vec = [1.0 if symbol == e else 0.0 for e in ELEMENTS]
    vec.append(1.0 if symbol not in ELEMENTS else 0.0)
    vec += [1.0 if atom.GetHybridization() == h else 0.0 for h in HYBRID]
    vec += [
        atom.GetDegree() / 4.0,
        atom.GetTotalNumHs() / 4.0,
        atom.GetFormalCharge(),
        1.0 if atom.GetIsAromatic() else 0.0,
        1.0 if atom.IsInRing() else 0.0,
        atom.GetMass() / 100.0,
    ]
    return vec


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))


def molecule_graph(smiles: str):
    """(node features, multi-channel adjacency, atom count) for one molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparsable SMILES: {smiles}")
    n = min(mol.GetNumAtoms(), MAX_ATOMS)
    nodes = np.zeros((MAX_ATOMS, ATOM_DIM), dtype=np.float32)
    adj = np.zeros((len(BOND_CHANNELS), MAX_ATOMS, MAX_ATOMS), dtype=np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        if i >= MAX_ATOMS:
            break
        nodes[i] = atom_features(atom)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i >= MAX_ATOMS or j >= MAX_ATOMS:
            continue
        if bond.GetBondType() in BOND_CHANNELS:
            c = BOND_CHANNELS.index(bond.GetBondType())
            adj[c, i, j] = adj[c, j, i] = 1.0
    # Row-normalise each channel with a self-loop, so pooling does not scale
    # with molecule size.
    for c in range(len(BOND_CHANNELS)):
        adj[c] += np.eye(MAX_ATOMS, dtype=np.float32)
        adj[c] /= adj[c].sum(axis=1, keepdims=True)
    return nodes, adj, n


class GraphBlock(nn.Module):
    """One multi-channel graph convolution, as in the Graph-CNN block."""

    def __init__(self, din: int, dout: int, channels: int):
        super().__init__()
        self.lin = nn.Linear(din * channels, dout)
        self.self_lin = nn.Linear(din, dout)
        self.norm = nn.LayerNorm(dout)
        self.act = nn.ReLU()

    def forward(self, h, adj):
        # h: [B, N, D]; adj: [B, C, N, N]
        msg = torch.einsum("bcij,bjd->bcid", adj, h)
        msg = msg.permute(0, 2, 1, 3).flatten(2)
        return self.act(self.norm(self.lin(msg) + self.self_lin(h)))


class PairGNN(nn.Module):
    def __init__(self, atom_dim: int, desc_dim: int, hidden: int = 64,
                 layers: int = 3, dropout: float = 0.1):
        super().__init__()
        dims = [atom_dim] + [hidden] * layers
        self.blocks = nn.ModuleList(
            GraphBlock(dims[i], dims[i + 1], len(BOND_CHANNELS))
            for i in range(layers))
        self.desc = nn.Sequential(nn.Linear(desc_dim, hidden), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(hidden * 4 + hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def embed(self, nodes, adj, mask):
        h = nodes
        for block in self.blocks:
            h = block(h, adj) * mask
        summed = h.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return torch.cat([summed, summed / counts], dim=1)

    def forward(self, na, aa, ma, nb, ab, mb, d):
        ea = self.embed(na, aa, ma)
        eb = self.embed(nb, ab, mb)
        # Symmetric in the two components by construction.
        pair = torch.cat([ea + eb, (ea - eb).abs()], dim=1)
        return self.head(torch.cat([pair, self.desc(d)], dim=1)).squeeze(-1)


def build_cache(frame: pd.DataFrame):
    """Featurise every distinct molecule once."""
    mols = pd.unique(pd.concat([frame["smiles_a"], frame["smiles_b"]]))
    index = {s: i for i, s in enumerate(mols)}
    nodes = np.zeros((len(mols), MAX_ATOMS, ATOM_DIM), dtype=np.float32)
    adj = np.zeros((len(mols), len(BOND_CHANNELS), MAX_ATOMS, MAX_ATOMS),
                   dtype=np.float32)
    mask = np.zeros((len(mols), MAX_ATOMS, 1), dtype=np.float32)
    for s, i in index.items():
        nodes[i], adj[i], n = molecule_graph(s)
        mask[i, :n, 0] = 1.0
    print(f"[gnn] featurised {len(mols)} molecules, "
          f"{adj.nbytes / 1e6:.0f} MB adjacency", flush=True)
    return index, nodes, adj, mask


def train_one(model, opt, batches, pos_weight, device):
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model.train()
    total = 0.0
    for args, yb in batches:
        opt.zero_grad()
        out = model(*[a.to(device) for a in args])
        loss = loss_fn(out, yb.to(device))
        loss.backward()
        opt.step()
        total += float(loss) * len(yb)
    return total / sum(len(y) for _, y in batches)


@torch.no_grad()
def predict(model, args_all, idx, batch_size, device):
    model.eval()
    out = []
    for start in range(0, len(idx), batch_size):
        sl = idx[start:start + batch_size]
        args = [torch.from_numpy(a[sl]).to(device) for a in args_all]
        out.append(torch.sigmoid(model(*args)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--protocols", default="random,anchor_held_out,one_unseen,both_unseen")
    # Seed for weight initialisation and mini-batch order ONLY. The fold
    # construction below always uses SEED, so every run of this script is
    # evaluated on exactly the same partitions as the descriptor models and
    # repeats remain paired fold by fold.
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
    print(f"[gnn] {len(frame)} pairs, {y.sum()} positive", flush=True)

    index, nodes, adjacency, mask = build_cache(frame)
    ia = frame["smiles_a"].map(index).to_numpy()
    ib = frame["smiles_b"].map(index).to_numpy()

    # The prior-knowledge descriptor block, made symmetric: every per-molecule
    # descriptor enters as the sum and the absolute difference of the two
    # components, never as "this one is the anchor".
    print("[gnn] pair descriptors ...", flush=True)
    rows = []
    for a, b in zip(frame["smiles_a"], frame["smiles_b"]):
        ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
        da = desc.molecule_descriptors(ma, "x")
        db = desc.molecule_descriptors(mb, "x")
        row = {}
        for key in da:
            row[f"sum_{key[2:]}"] = da[key] + db[key]
            row[f"absdiff_{key[2:]}"] = abs(da[key] - db[key])
        rows.append(row)
    D = pd.DataFrame(rows).to_numpy(dtype=np.float32)
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"[gnn] {D.shape[1]} symmetric pair descriptors", flush=True)

    results, per_fold = [], []
    for protocol in args.protocols.split(","):
        protocol = protocol.strip()
        folds = []
        for k, (tr, te) in enumerate(iter_splits(frame, y, groups, protocol,
                                                 args.folds, SEED), start=1):
            if len(np.unique(y[tr])) < 2:
                continue
            started = time.time()
            # Scale the descriptors on the training fold only.
            mu, sd = D[tr].mean(axis=0), D[tr].std(axis=0)
            sd[sd == 0] = 1.0
            Dz = (D - mu) / sd

            args_all = [nodes[ia], adjacency[ia], mask[ia],
                        nodes[ib], adjacency[ib], mask[ib], Dz]
            model = PairGNN(ATOM_DIM, D.shape[1], hidden=args.hidden).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            n_pos = int(y[tr].sum())
            n_neg = int(len(tr) - n_pos)
            pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)

            rng = np.random.default_rng(args.init_seed * 1000 + k)
            for epoch in range(args.epochs):
                order = rng.permutation(tr)
                batches = []
                for start in range(0, len(order), args.batch):
                    sl = order[start:start + args.batch]
                    batches.append((
                        [torch.from_numpy(a[sl]) for a in args_all],
                        torch.from_numpy(y[sl].astype(np.float32))))
                loss = train_one(model, opt, batches, pos_weight, device)
                if (epoch + 1) % 10 == 0:
                    print(f"  [{protocol} fold {k}] epoch {epoch + 1} "
                          f"loss {loss:.4f} ({time.time() - started:.0f}s)",
                          flush=True)

            score = predict(model, args_all, te, args.batch * 4, device)
            metrics = fold_metrics(y[te], score)
            metrics.update(protocol=protocol, fold=k)
            folds.append(metrics)
            per_fold.append(metrics)
            print(f"  [{protocol} fold {k}] n_test {len(te)} "
                  f"bACC {metrics['balanced_acc']:.3f} MCC {metrics['mcc']:.3f} "
                  f"AUC {metrics['roc_auc']:.3f} ({time.time() - started:.0f}s)",
                  flush=True)
        if folds:
            results.append(summarise(folds, protocol=protocol,
                                     model="pair_gnn", n_features=D.shape[1]))

    out = pd.DataFrame(results)
    out.to_csv(f"{args.outdir}/gnn_protocol_comparison.csv", index=False)
    pd.DataFrame(per_fold).to_csv(f"{args.outdir}/gnn_per_fold.csv", index=False)
    with open(f"{args.outdir}/gnn_config.json", "w") as fh:
        json.dump({"epochs": args.epochs, "hidden": args.hidden,
                   "batch": args.batch, "folds": args.folds,
                   "atom_feature_dim": ATOM_DIM,
                   "descriptor_dim": int(D.shape[1]),
                   "bond_channels": len(BOND_CHANNELS),
                   "parameters": sum(p.numel() for p in
                                     PairGNN(ATOM_DIM, D.shape[1],
                                             hidden=args.hidden).parameters()),
                   "init_seed": args.init_seed,
                   "fold_seed": SEED,
                   "symmetric_pair_representation": True,
                   "uses_component_frequency": False}, fh, indent=2)
    print(out[["protocol", "balanced_acc", "mcc", "roc_auc"]].to_string(index=False))
    print(f"[done] {args.outdir}/gnn_protocol_comparison.csv")


if __name__ == "__main__":
    main()
