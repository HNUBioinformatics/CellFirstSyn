"""Freeze NCI train/validation roles around verified original test folds.

Run with scikit-learn 1.7.2. The outer assignments are supplied by the
author's server audit; historical inner roles were not archived.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "splits" / "NCI_ALMANAC"
DATA = ROOT / "data" / "NCI_ALMANAC"


def original_make_splits():
    tree = ast.parse((ROOT / "train_nci.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "make_splits")
    namespace = {"np": np, "GroupKFold": GroupKFold,
                 "GroupShuffleSplit": GroupShuffleSplit, "KFold": KFold,
                 "train_test_split": train_test_split}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "train_nci.py", "exec"), namespace)
    return namespace["make_splits"]


def main():
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError(f"Expected scikit-learn 1.7.2, found {sklearn.__version__}")
    samples = pd.read_csv(DATA / "prepared" / "samples.csv.gz",
                          dtype={"pair_key": str})
    if len(samples) != 74139 or not np.array_equal(samples.sample_id, np.arange(len(samples))):
        raise ValueError("Unexpected prepared sample order")
    for protocol in ("random", "pairout"):
        outer = pd.read_csv(SPLITS / f"nci_{protocol}_outer_fold_assignments.csv")
        if len(outer) != len(samples) or not np.array_equal(outer.sample_id, samples.sample_id):
            raise ValueError(f"{protocol}: outer sample IDs differ from prepared data")
        oof = pd.read_csv(DATA / "audit_oof" / f"{protocol}.csv.gz")
        expected_fold = oof.set_index("sample_id").loc[samples.sample_id, "fold"].to_numpy()
        if not np.array_equal(outer.fold.to_numpy(), expected_fold):
            raise ValueError(f"{protocol}: supplied outer folds differ from archived OOF")
        rebuilt = original_make_splits()(samples, protocol, 2024)
        original_outer_matches = True
        records = []
        for fold, (old_train, old_val, test_idx) in enumerate(rebuilt):
            frozen_test = np.flatnonzero(outer.fold.to_numpy() == fold)
            if not np.array_equal(np.sort(test_idx), frozen_test):
                original_outer_matches = False
            train_val_idx = np.flatnonzero(outer.fold.to_numpy() != fold)
            if protocol == "pairout":
                inner = GroupShuffleSplit(n_splits=1, test_size=0.1,
                                          random_state=2024 + fold)
                train_local, val_local = next(inner.split(
                    samples.iloc[train_val_idx],
                    groups=samples.iloc[train_val_idx].pair_key))
                train_idx, val_idx = train_val_idx[train_local], train_val_idx[val_local]
            else:
                train_idx, val_idx = train_test_split(
                    train_val_idx, test_size=0.1, random_state=2024 + fold,
                    shuffle=True)
                if not np.array_equal(train_idx, old_train) or \
                   not np.array_equal(val_idx, old_val):
                    raise ValueError("Random inner roles differ from original split function")
            roles = np.full(len(samples), "", dtype="<U5")
            roles[train_idx] = "train"
            roles[val_idx] = "val"
            roles[frozen_test] = "test"
            role_order = np.full(len(samples), -1, dtype=np.int64)
            role_order[train_idx] = np.arange(len(train_idx))
            role_order[val_idx] = np.arange(len(val_idx))
            role_order[frozen_test] = np.arange(len(frozen_test))
            if np.any(roles == "") or len(set(train_idx) & set(val_idx)):
                raise ValueError(f"{protocol} fold {fold}: invalid roles")
            if np.any(role_order < 0):
                raise ValueError(f"{protocol} fold {fold}: incomplete role order")
            if protocol == "pairout":
                groups = [set(samples.iloc[idx].pair_key) for idx in
                          (train_idx, val_idx, frozen_test)]
                if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
                    raise ValueError(f"{protocol} fold {fold}: pair leakage")
            records.append(pd.DataFrame({"sample_id": samples.sample_id,
                                         "fold": fold, "role": roles,
                                         "role_order": role_order}))
        result = pd.concat(records, ignore_index=True)
        result.to_csv(SPLITS / f"nci_{protocol}_cv_roles.csv.gz", index=False)
        print(f"{protocol}: five archived-OOF-matched outer folds and reconstructed inner roles saved; "
              f"local make_splits outer match={original_outer_matches}")


if __name__ == "__main__":
    main()
