"""Read-only checks of the frozen O'Neil fold files and evaluation labels."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "cfgraph"


def main():
    for protocol, folder in (("random", "fold_local_clipped_random_v1"),
                             ("pairout", "fold_local_clipped_v1")):
        test_parts = []
        for fold in range(5):
            parts = {role: pd.read_csv(DATA / folder /
                                       f"fold{fold}_{role}_v1.csv.gz")
                     for role in ("train", "val", "test")}
            ids = [set(part.sample_id) for part in parts.values()]
            if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
                raise ValueError(f"{protocol} fold {fold}: sample leakage")
            if sum(map(len, parts.values())) != 22737:
                raise ValueError(f"{protocol} fold {fold}: incomplete roles")
            if protocol == "pairout":
                groups = [set(part.canonical_pair) for part in parts.values()]
                if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
                    raise ValueError(f"{protocol} fold {fold}: unordered-pair leakage")
            for role, part in parts.items():
                if not np.isfinite(part.raw_y).all() or not np.isfinite(part.clipped_y).all():
                    raise ValueError(f"{protocol} fold {fold} {role}: nonfinite target")
            test_parts.append(parts["test"])
        tests = pd.concat(test_parts, ignore_index=True)
        if len(tests) != 22737 or not tests.sample_id.is_unique:
            raise ValueError(f"{protocol}: invalid OOF coverage")
        if tests.canonical_pair.nunique() != 583 or tests.cell_key.nunique() != 39:
            raise ValueError(f"{protocol}: incorrect pair or cell count")
        print(f"PASS {protocol}: 22,737 OOF samples, 583 pairs, 39 cells, no role leakage")


if __name__ == "__main__":
    main()
