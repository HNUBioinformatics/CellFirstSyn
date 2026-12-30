"""Read-only checks for the prepared NCI release and archived OOF predictions.

This script does not create splits or train a model. It checks frozen outer
assignments and reconstructed role files against archived OOF.
"""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "NCI_ALMANAC"


def archived_split_function():
    source = (ROOT / "train_nci.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "make_splits")
    namespace = {"np": np, "GroupKFold": GroupKFold,
                 "GroupShuffleSplit": GroupShuffleSplit, "KFold": KFold,
                 "train_test_split": train_test_split}
    exec(compile(ast.Module(body=[function], type_ignores=[]),
                 str(ROOT / "train_nci.py"), "exec"), namespace)
    return namespace["make_splits"]


def main():
    prepared = DATA / "prepared"
    report = json.loads((prepared / "data_report.json").read_text(encoding="utf-8"))
    samples = pd.read_csv(prepared / "samples.csv.gz",
                          dtype={"drug_a": str, "drug_b": str,
                                 "cell_line": str, "pair_key": str})
    assets = np.load(prepared / "assets.npz", allow_pickle=False)
    required = {"morgan": (87, 2048), "expression": (55, 651),
                "node_features": None, "edge_index": None, "edge_attr": None,
                "padded_index": None, "valid_mask": None, "distance_bucket": None,
                "drug_ids": (87,), "cell_ids": (55,)}
    shapes = {}
    for key, expected in required.items():
        value = assets[key]
        shapes[key] = list(value.shape)
        if expected and value.shape != expected:
            raise ValueError(f"Unexpected {key} shape: {value.shape}")
    if len(samples) != 74139 or samples.sample_id.tolist() != list(range(len(samples))):
        raise ValueError("Prepared sample count or order differs from the formal dataset")
    if samples.pair_key.nunique() != 1663 or samples.cell_line.nunique() != 55:
        raise ValueError("Prepared pair or cell count differs from the formal dataset")
    if samples.isna().any().any() or not np.isfinite(samples.y.to_numpy()).all():
        raise ValueError("Missing or nonfinite prepared sample values")
    drug_count = len(pd.unique(samples[["drug_a", "drug_b"]].to_numpy().ravel()))
    if drug_count != 87:
        raise ValueError(f"Unexpected drug count: {drug_count}")
    drug_indices = samples[["drug_a_idx", "drug_b_idx"]].to_numpy()
    cell_indices = samples.cell_idx.to_numpy()
    if ((drug_indices < 0).any() or (drug_indices >= 87).any()
            or (cell_indices < 0).any() or (cell_indices >= 55).any()):
        raise ValueError("Prepared feature index out of bounds")
    if assets["node_features"].shape[0] != assets["edge_index"].max() + 1:
        raise ValueError("Graph edge indices do not cover the expected node range")
    if assets["edge_index"].shape[1] != assets["edge_attr"].shape[0]:
        raise ValueError("Graph edge and edge-attribute counts differ")
    source_files = {"labels": "drug_synergy.csv", "smiles": "drug_smiles.csv",
                    "expression": "cell line_gene_expression.csv"}
    source_hashes = {}
    for key, name in source_files.items():
        path = DATA / "input_data" / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        source_hashes[key] = digest == report["source_sha256"][key]
    if not all(source_hashes.values()):
        raise ValueError("Raw input hash does not match prepared data report")

    split = archived_split_function()
    protocols = {}
    all_ids = set(samples.sample_id)
    for protocol in ("random", "pairout"):
        oof = pd.read_csv(DATA / "audit_oof" / f"{protocol}.csv.gz",
                          dtype={"drug_a": str, "drug_b": str,
                                 "cell_line": str, "pair_key": str})
        if not oof.sample_id.is_unique or set(oof.sample_id) != all_ids:
            raise ValueError(f"{protocol}: OOF coverage is incomplete")
        if not np.array_equal(oof.sort_values("sample_id").y.to_numpy(),
                              samples.y.to_numpy()):
            raise ValueError(f"{protocol}: OOF labels differ from prepared labels")
        outer = pd.read_csv(ROOT / "splits" / "NCI_ALMANAC" /
                            f"nci_{protocol}_outer_fold_assignments.csv")
        roles = pd.read_csv(ROOT / "splits" / "NCI_ALMANAC" /
                            f"nci_{protocol}_cv_roles.csv.gz")
        splits = split(samples, protocol, 2024)
        if not np.array_equal(outer.sample_id.to_numpy(), samples.sample_id.to_numpy()):
            raise ValueError(f"{protocol}: frozen outer sample order differs")
        if len(roles) != 5 * len(samples):
            raise ValueError(f"{protocol}: frozen role file has wrong size")
        fold_records = []
        for fold, (_, _, local_test_idx) in enumerate(splits):
            block = roles.loc[roles.fold == fold]
            if not np.array_equal(block.sample_id.to_numpy(), samples.sample_id.to_numpy()):
                raise ValueError(f"{protocol} fold {fold}: role sample order differs")
            for role in ("train", "val", "test"):
                role_block = block.loc[block.role == role]
                if set(role_block.role_order) != set(range(len(role_block))):
                    raise ValueError(f"{protocol} fold {fold}: invalid {role} order")
            train_idx, val_idx, test_idx = (
                block.loc[block.role == role].sort_values("role_order").sample_id.to_numpy()
                for role in ("train", "val", "test"))
            if sum(map(len, (train_idx, val_idx, test_idx))) != len(samples):
                raise ValueError(f"{protocol} fold {fold}: incomplete roles")
            reconstructed = set(test_idx)
            archived = set(oof.loc[oof.fold == fold, "sample_id"])
            frozen = set(outer.loc[outer.fold == fold, "sample_id"])
            if reconstructed != frozen or reconstructed != archived:
                raise ValueError(f"{protocol} fold {fold}: frozen test IDs differ from archived OOF")
            record = {"fold": fold, "train": len(train_idx), "validation": len(val_idx),
                      "test": len(test_idx), "test_ids_match_archived_oof": reconstructed == archived,
                      "matching_test_ids": len(reconstructed & archived),
                      "local_make_splits_test_match": set(local_test_idx) == frozen}
            if protocol == "pairout":
                groups = [set(samples.iloc[index].pair_key)
                          for index in (train_idx, val_idx, test_idx)]
                record["reconstructed_pair_groups_disjoint"] = not (
                    groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
            fold_records.append(record)
        if protocol == "pairout":
            fold_counts = oof.groupby("pair_key").fold.nunique()
            archived_pairout_disjoint = bool((fold_counts == 1).all())
        else:
            archived_pairout_disjoint = None
        branch_predictions = {}
        for kind in ("dcfirst", "fullgraph"):
            files = [DATA / "audit_oof" / protocol / f"{kind}_fold{fold}.csv.gz"
                     for fold in range(5)]
            branch = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
            if not branch.sample_id.is_unique or set(branch.sample_id) != all_ids:
                raise ValueError(f"{protocol}: {kind} OOF coverage is incomplete")
            branch_predictions[kind] = branch.sort_values("sample_id").prediction.to_numpy()
        fused = oof.sort_values("sample_id").prediction.to_numpy()
        fusion_max_difference = float(np.max(np.abs(
            fused - 0.5 * branch_predictions["dcfirst"]
            - 0.5 * branch_predictions["fullgraph"])))
        protocols[protocol] = {"folds": fold_records,
                               "all_test_ids_match_archived_oof": all(
                                   item["test_ids_match_archived_oof"] for item in fold_records),
                               "archived_pairout_groups_disjoint": archived_pairout_disjoint,
                               "fusion_max_absolute_difference": fusion_max_difference}
    result = {"audit_sklearn_version": sklearn.__version__,
              "audit_numpy_version": np.__version__,
              "prepared_rows": len(samples), "drug_count": drug_count,
              "cell_count": samples.cell_line.nunique(),
              "unordered_pair_count": samples.pair_key.nunique(),
              "asset_shapes": shapes, "raw_source_hashes_match_report": source_hashes,
              "protocols": protocols}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
