"""Prepare the supplied ALMANAC-COSMIC files for CellFirstSyn training.

This dataset's target is NCI ComboScore, not O'Neil Loewe synergy.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import networkx as nx
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


DEEPDDS_ATOMS = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na',
                 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb',
                 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge',
                 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg',
                 'Pb', 'Unknown']


def deepdds_atom_features(atom):
    """78 features from the published DeepDDS SMILES featurizer."""
    def onehot(value, options, unknown=False):
        if value not in options:
            if not unknown:
                raise ValueError(f"Unexpected atom feature {value}")
            value = options[-1]
        return [float(value == item) for item in options]
    features = (onehot(atom.GetSymbol(), DEEPDDS_ATOMS, True)
                + onehot(atom.GetDegree(), list(range(11)))
                + onehot(atom.GetTotalNumHs(), list(range(11)), True)
                + onehot(atom.GetImplicitValence(), list(range(11)), True)
                + [float(atom.GetIsAromatic())])
    result = np.asarray(features, dtype=np.float32)
    if len(result) != 78:
        raise RuntimeError("DeepDDS atom width changed")
    return result / result.sum()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shortest_paths(mol):
    n = mol.GetNumAtoms()
    neighbors = [[a.GetIdx() for a in atom.GetNeighbors()] for atom in mol.GetAtoms()]
    result = np.full((n, n), -1, dtype=np.int16)
    for src in range(n):
        result[src, src] = 0
        frontier = [src]
        for vertex in frontier:
            for dst in neighbors[vertex]:
                if result[src, dst] == -1:
                    result[src, dst] = result[src, vertex] + 1
                    frontier.append(dst)
    return result


def graph_features(mol):
    atom_rows = []
    for atom in mol.GetAtoms():
        atom_rows.append([
            atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge() + 5,
            atom.GetTotalNumHs(), int(atom.GetHybridization()),
            int(atom.GetIsAromatic()), int(atom.IsInRing()),
        ])
    bond_type = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    edges, bonds = [], []
    for bond in mol.GetBonds():
        feature = [bond_type.get(bond.GetBondType(), 4),
                   int(bond.GetIsConjugated()), int(bond.IsInRing())]
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((a, b), (b, a)))
        bonds.extend((feature, feature))
    node = np.asarray(atom_rows, dtype=np.int64)
    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
    edge_attr = np.asarray(bonds, dtype=np.int64) if bonds else np.empty((0, 3), dtype=np.int64)
    for j, card in enumerate((119, 11, 11, 9, 8, 2, 2)):
        if node[:, j].min() < 0 or node[:, j].max() >= card:
            raise ValueError(f"Atom feature {j} exceeds original G0 schema")
    for j, card in enumerate((5, 2, 2)):
        if len(edge_attr) and (edge_attr[:, j].min() < 0 or edge_attr[:, j].max() >= card):
            raise ValueError(f"Bond feature {j} exceeds original G0 schema")
    return node, edge_index, edge_attr, shortest_paths(mol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing the three ALMANAC-COSMIC CSV files")
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "labels": args.data_dir / "drug_synergy.csv",
        "smiles": args.data_dir / "drug_smiles.csv",
        "expression": args.data_dir / "cell line_gene_expression.csv",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    labels = pd.read_csv(paths["labels"], dtype={"drug_a": str, "drug_b": str,
                                                  "cell_line": str})
    drugs = pd.read_csv(paths["smiles"], dtype={"pubchemid": str})
    cells = pd.read_csv(paths["expression"])
    if not {"drug_a", "drug_b", "cell_line", "synergy"}.issubset(labels.columns):
        raise ValueError("Unexpected drug_synergy.csv columns")
    if not {"pubchemid", "isosmiles"}.issubset(drugs.columns):
        raise ValueError("Unexpected drug_smiles.csv columns")
    if cells.columns[0] != "Cellline":
        raise ValueError("Expected Cellline as first expression column")
    if drugs.pubchemid.duplicated().any() or cells.Cellline.duplicated().any():
        raise ValueError("Duplicate drug or cell identity in feature files")
    labels["y"] = pd.to_numeric(labels.synergy, errors="raise")
    if not np.isfinite(labels.y.to_numpy()).all():
        raise ValueError("Non-finite NCI score")
    a = labels.drug_a.to_numpy(dtype=str)
    b = labels.drug_b.to_numpy(dtype=str)
    labels["drug_a"] = np.where(a < b, a, b)
    labels["drug_b"] = np.where(a < b, b, a)
    if (labels.drug_a == labels.drug_b).any():
        raise ValueError("Self-pair in synergy data")
    original_rows = len(labels)
    samples = (labels.groupby(["drug_a", "drug_b", "cell_line"], as_index=False,
                              sort=True).agg(y=("y", "median"), n_raw=("y", "size")))
    samples["pair_key"] = samples.drug_a + "|" + samples.drug_b
    samples.insert(0, "sample_id", np.arange(len(samples), dtype=np.int64))

    drug_ids = sorted(drugs.pubchemid.astype(str).tolist())
    cell_ids = sorted(cells.Cellline.astype(str).tolist())
    observed_drugs = set(samples.drug_a) | set(samples.drug_b)
    if not observed_drugs.issubset(drug_ids) or not set(samples.cell_line).issubset(cell_ids):
        raise ValueError("A label lacks a drug SMILES or cell expression vector")
    drug_to_idx = {key: i for i, key in enumerate(drug_ids)}
    cell_to_idx = {key: i for i, key in enumerate(cell_ids)}
    for col in ("drug_a", "drug_b"):
        samples[col + "_idx"] = samples[col].map(drug_to_idx).astype(np.int64)
    samples["cell_idx"] = samples.cell_line.map(cell_to_idx).astype(np.int64)
    samples.to_csv(args.out_dir / "samples.csv.gz", index=False)

    expr = cells.set_index("Cellline").loc[cell_ids]
    expression = expr.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(expression).all():
        raise ValueError("Non-finite expression value")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    smiles_lookup = drugs.set_index("pubchemid")
    morgan = np.empty((len(drug_ids), 2048), dtype=np.float32)
    graph_parts = []
    graph_78_parts = []
    graph_adj_parts = []
    graph_center = []
    max_atoms = 0
    for i, drug_id in enumerate(drug_ids):
        smiles = str(smiles_lookup.loc[drug_id, "isosmiles"])
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit could not parse PubChem {drug_id}: {smiles}")
        fp = np.zeros(2048, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), fp)
        morgan[i] = fp
        parts = graph_features(mol)
        graph_parts.append(parts)
        graph_78_parts.append(np.stack([deepdds_atom_features(atom)
                                        for atom in mol.GetAtoms()]))
        adjacency = np.eye(mol.GetNumAtoms(), dtype=bool)
        graph_nx = nx.Graph()
        graph_nx.add_nodes_from(range(mol.GetNumAtoms()))
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            adjacency[a, b] = adjacency[b, a] = True
            graph_nx.add_edge(a, b)
        graph_adj_parts.append(adjacency)
        centrality = nx.betweenness_centrality(graph_nx)
        graph_center.append(max(centrality, key=lambda k: (centrality[k], -k)))
        max_atoms = max(max_atoms, len(parts[0]))

    node_parts, edge_parts, bond_parts = [], [], []
    padded_index = np.full((len(drug_ids), max_atoms), -1, dtype=np.int64)
    valid_mask = np.zeros((len(drug_ids), max_atoms), dtype=bool)
    distance_bucket = np.full((len(drug_ids), max_atoms, max_atoms), 9, dtype=np.int64)
    atom_78 = np.zeros((len(drug_ids), max_atoms, 78), dtype=np.float32)
    adjacency = np.zeros((len(drug_ids), max_atoms, max_atoms), dtype=bool)
    offset = 0
    for i, (node, edge, bond, distance) in enumerate(graph_parts):
        n = len(node)
        node_parts.append(node)
        edge_parts.append(edge + offset)
        bond_parts.append(bond)
        padded_index[i, :n] = np.arange(offset, offset + n)
        valid_mask[i, :n] = True
        distance_bucket[i, :n, :n] = np.where(distance < 0, 9, np.minimum(distance, 8))
        atom_78[i, :n] = graph_78_parts[i]
        adjacency[i, :n, :n] = graph_adj_parts[i]
        offset += n
    np.savez_compressed(
        args.out_dir / "assets.npz",
        morgan=morgan,
        expression=expression,
        node_features=np.concatenate(node_parts),
        edge_index=np.concatenate(edge_parts, axis=1),
        edge_attr=np.concatenate(bond_parts),
        padded_index=padded_index,
        valid_mask=valid_mask,
        distance_bucket=distance_bucket,
        atom_78=atom_78,
        adjacency=adjacency,
        center_index=np.asarray(graph_center, dtype=np.int64),
        drug_ids=np.asarray(drug_ids),
        cell_ids=np.asarray(cell_ids),
        gene_names=np.asarray(expr.columns.astype(str)),
    )
    drugs.set_index("pubchemid").loc[drug_ids].reset_index().to_csv(
        args.out_dir / "drug_index.csv", index=False)
    pd.DataFrame({"cell_line": cell_ids, "cell_idx": range(len(cell_ids))}).to_csv(
        args.out_dir / "cell_index.csv", index=False)
    report = {
        "dataset": "ALMANAC-COSMIC processed NCI-ALMANAC",
        "target": "NCI ComboScore; not Loewe",
        "raw_rows": original_rows,
        "unordered_pair_cell_rows": len(samples),
        "collapsed_order_or_replicate_rows": original_rows - len(samples),
        "drugs": len(drug_ids), "cells": len(cell_ids),
        "unordered_pairs": int(samples.pair_key.nunique()),
        "score_quantiles": {str(q): float(v) for q, v in samples.y.quantile(
            [0, .01, .05, .5, .95, .99, 1]).items()},
        "rdkit_version": rdkit.__version__,
        "source_sha256": {key: sha256(value) for key, value in paths.items()},
    }
    (args.out_dir / "data_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
