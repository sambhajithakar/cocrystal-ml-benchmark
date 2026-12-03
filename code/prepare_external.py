"""Build two further public evaluation sets from the same public repository.

Reviewer 1 point 6 says the evaluation is confined to one dataset. The CCGNet
distribution (Jiang et al., Nat. Commun. 2021, DOI 10.1038/s41467-021-26226-7,
MIT licence) carries two further labelled tables that the first submission did
not use, and both are useful here precisely because their class balance is not
the main table's:

  Test/Test_Table.tab   the authors' own held-out test set, built around
                        carbamazepine, indomethacin, nicotinamide, paracetamol
                        and CL-20. Components are named either by a SMILES
                        string with a .sdf suffix or by an identifier resolved
                        through Mol_Blocks.dir or Test/coformers/<id>.sdf.
  CC_Table/ECC_Table.tab  energetic cocrystals, already SMILES, and mostly
                        negative. A different chemical domain, so it is used
                        as a transfer probe, not as a pharmaceutical test.

Together with the main table these give base rates near 0.87, 0.65 and 0.16,
which is what makes the enrichment ceiling testable rather than merely stated.

Usage:
    python3 prepare_external.py --repo /path/to/ccgnet --out ../results
"""

from __future__ import annotations

import argparse
import ast
import os

from rdkit import Chem, RDLogger

import prepare_ccgnet as prep

RDLogger.DisableLog("rdApp.*")


def parse_smiles_tolerant(text: str):
    """Parse a SMILES, repairing the one notation RDKit rejects here.

    The energetic table writes nitro groups as N(=O)=O, which is pentavalent
    nitrogen and fails sanitisation. The charge-separated form [N+](=O)[O-] is
    the same molecule, so the string is rewritten and reparsed. Anything that
    still fails is reported as unparseable rather than guessed at.
    """
    mol = Chem.MolFromSmiles(text)
    if mol is not None:
        return mol
    if "N(=O)=O" in text:
        mol = Chem.MolFromSmiles(text.replace("N(=O)=O", "[N+](=O)[O-]"))
        if mol is not None:
            return mol
    if "n(=O)=O" in text:
        mol = Chem.MolFromSmiles(text.replace("n(=O)=O", "[n+](=O)[O-]"))
        if mol is not None:
            return mol
    return None


def resolve(token: str, blocks: dict, coformer_dir: str) -> str | None:
    """A component token -> canonical SMILES, or None if it cannot be resolved."""
    name = token[:-4] if token.endswith(".sdf") else token
    if name in blocks:
        smi = prep.block_to_smiles(blocks[name])
        if smi is not None:
            return smi
    mol = parse_smiles_tolerant(name)
    if mol is not None:
        return Chem.MolToSmiles(mol)
    path = os.path.join(coformer_dir, f"{name}.sdf") if coformer_dir else ""
    if path and os.path.exists(path):
        return prep.block_to_smiles(open(path, encoding="utf-8",
                                         errors="replace").read())
    return None


def write(rows, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for a, b, label, pid in rows:
            fh.write(f"{a}\t{b}\t{label}\t{pid}\n")


def build_test_set(repo: str, blocks: dict, out: str) -> None:
    table = os.path.join(repo, "data", "Test", "Test_Table.tab")
    coformers = os.path.join(repo, "data", "Test", "coformers")
    raw, unresolved = [], 0
    for line in open(table, encoding="utf-8", errors="replace"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3 or parts[2] not in ("0", "1"):
            continue
        a = resolve(parts[0], blocks, coformers)
        b = resolve(parts[1], blocks, coformers)
        if a is None or b is None:
            unresolved += 1
            continue
        raw.append([a, b, int(parts[2]), parts[3] if len(parts) > 3 else ""])
    kept, repeats, contradictions, _ = prep.curate(raw)
    dest = os.path.join(out, "ccgnet_heldout_test_smiles.tab")
    write(kept, dest)
    pos = sum(r[2] for r in kept)
    print(f"[ccgnet held-out test] {len(kept)} pairs, {pos} positive / "
          f"{len(kept) - pos} negative, base rate {pos / len(kept):.3f}; "
          f"{unresolved} unresolved, {repeats} duplicates collapsed, "
          f"{contradictions} contradictory records dropped -> {dest}")


def build_ecc_set(repo: str, blocks: dict, out: str) -> None:
    table = os.path.join(repo, "data", "CC_Table", "ECC_Table.tab")
    raw, unparsed = [], 0
    for line in open(table, encoding="utf-8", errors="replace"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3 or parts[2] not in ("0", "1"):
            continue
        # Positives are written as SMILES, negatives as compound names such as
        # "CL-20", which Mol_Blocks.dir resolves. resolve() covers both.
        a = resolve(parts[0], blocks, "")
        b = resolve(parts[1], blocks, "")
        if a is None or b is None:
            unparsed += 1
            continue
        raw.append([a, b, int(parts[2]), parts[3] if len(parts) > 3 else ""])
    kept, repeats, contradictions, _ = prep.curate(raw)
    dest = os.path.join(out, "ccgnet_energetic_smiles.tab")
    write(kept, dest)
    pos = sum(r[2] for r in kept)
    print(f"[energetic cocrystals] {len(kept)} pairs, {pos} positive / "
          f"{len(kept) - pos} negative, base rate {pos / len(kept):.3f}; "
          f"{unparsed} unparseable, {repeats} duplicates collapsed, "
          f"{contradictions} contradictory records dropped -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="a clone of Saoge123/ccgnet")
    ap.add_argument("--blocks", required=True, help="unzipped Mol_Blocks.dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    blocks = prep.load_blocks(args.blocks)
    print(f"[blocks] {len(blocks)} molecule records")
    build_test_set(args.repo, blocks, args.out.rstrip("/"))
    build_ecc_set(args.repo, blocks, args.out.rstrip("/"))


if __name__ == "__main__":
    main()
