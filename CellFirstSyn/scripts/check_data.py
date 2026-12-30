"""Check the files required by the O'Neil training scripts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def required_paths(root: Path) -> list[Path]:
    data = root / "data"
    paths = [
        data / "frozen/oneil_fold_local_preprocessing_v1/drug_morgan_radius2_2048.npy",
        data / "frozen/oneil_fold_local_preprocessing_v1/drug_structure_index_v1.csv.gz",
        data / "processed/mechanism/cell_expression_39x3384_d2b.npy",
        data / "processed/mechanism/cell_expression_manifest_d2b.csv",
        data / "processed/cfgraph/drug_graph_assets_v1/drug_graph_manifest_v1.csv",
        data / "processed/cfgraph/drug_graph_assets_v1/graph_schema_v1.json",
    ]
    graph_dir = data / "processed/cfgraph/drug_graph_assets_v1"
    paths.extend(graph_dir / f"drug_{drug:02d}.npz" for drug in range(38))
    for split in ("fold_local_clipped_v1", "fold_local_clipped_random_v1"):
        directory = data / "processed/cfgraph" / split
        for fold in range(5):
            paths.extend(directory / f"fold{fold}_{role}_v1.csv.gz" for role in ("train", "val", "test", "all_roles"))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    missing = [path for path in required_paths(root) if not path.is_file()]
    if missing:
        print(f"Missing {len(missing)} required files under {root}:")
        for path in missing:
            print(path.relative_to(root))
        raise SystemExit(1)
    print(f"All {len(required_paths(root))} expected files are present under {root}")
    data = root / "data"
    morgan = np.load(data / "frozen/oneil_fold_local_preprocessing_v1/drug_morgan_radius2_2048.npy")
    expression = np.load(data / "processed/mechanism/cell_expression_39x3384_d2b.npy")
    if morgan.shape != (38, 2048) or expression.shape != (39, 3384):
        raise SystemExit("Formal O'Neil feature dimensions differ from 38x2048 and 39x3384")
    manifest = pd.read_csv(data / "processed/mechanism/cell_expression_manifest_d2b.csv")
    if len(manifest) != 39 or not {"expression_row", "cell_key"}.issubset(manifest.columns):
        raise SystemExit("Formal cell manifest must have 39 rows and expression_row/cell_key columns")
    if set(manifest.expression_row) != set(range(39)) or not manifest.cell_key.is_unique:
        raise SystemExit("Formal cell manifest has invalid rows or duplicate cell keys")
    benchmark = pd.read_csv(data / "processed/cfgraph/fold_local_clipped_v1/fold0_all_roles_v1.csv.gz")
    if set(manifest.cell_key.str.upper()) != set(benchmark.cell_key.str.upper()):
        raise SystemExit("Formal cell manifest differs from O'Neil benchmark cells")
    if not np.isfinite(expression).all() or not np.isfinite(morgan).all():
        raise SystemExit("O'Neil feature arrays contain nonfinite values")
    print("O'Neil feature dimensions and cell manifest are consistent")


if __name__ == "__main__":
    main()
