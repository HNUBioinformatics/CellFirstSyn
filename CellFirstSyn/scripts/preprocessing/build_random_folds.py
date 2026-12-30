from pathlib import Path
import os
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, train_test_split


# ============================================================
# Paths
# ============================================================

ROOT = Path(os.environ.get("CELLFIRSTSYN_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

# We use the already-audited PairOut benchmark only as the
# canonical 22,737-sample master table.
#
# IMPORTANT:
# Its old fold assignment and old clipped_y are NOT reused.
# Only raw sample identities / raw_y are retained.
SOURCE_MASTER = (
    ROOT
    / "data/processed/cfgraph/fold_local_clipped_v1"
    / "fold0_all_roles_v1.csv.gz"
)

OUT_DIR = (
    ROOT
    / "data/processed/cfgraph/fold_local_clipped_random_v1"
)

REPORT_DIR = (
    ROOT
    / "reports/cfgraph/random_benchmark_v1"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Frozen protocol
# ============================================================

SEED = 2024
N_FOLDS = 5

# Validation = 10% of each outer-fold development pool.
VAL_FRACTION_OF_DEV = 0.10

CLIP_SIGMA = 3.0
STD_DDOF = 0

EXPECTED_SAMPLES = 22737
EXPECTED_PAIRS = 583
EXPECTED_DRUGS = 38
EXPECTED_CELLS = 39


# ============================================================
# Columns required by downstream models
# ============================================================

REQUIRED_COLUMNS = {
    "sample_id",
    "canonical_pair",
    "drug_a_key",
    "drug_b_key",
    "cell_key",
    "raw_y",
}


# ============================================================
# Fold-specific columns from the PairOut benchmark that must
# never be inherited into this new Random benchmark.
# ============================================================

FOLD_SPECIFIC_COLUMNS = {
    "role",
    "outer_fold",
    "clipped_y",
    "was_clipped",
    "clipped_side",
    "clip_lower",
    "clip_upper",
    "clip_low",
    "clip_high",
    "clip_mean",
    "clip_std",
    "train_mean",
    "train_std",
    "target_train_mean",
    "target_train_std",
}


# ============================================================
# Utilities
# ============================================================

def clip_with_train_bounds(
    df,
    lower,
    upper,
):

    out = df.copy()

    raw = out[
        "raw_y"
    ].to_numpy(
        dtype=np.float64
    )

    clipped = np.clip(
        raw,
        lower,
        upper
    )

    low_mask = raw < lower
    high_mask = raw > upper

    side = np.full(
        len(out),
        "none",
        dtype=object
    )

    side[
        low_mask
    ] = "low"

    side[
        high_mask
    ] = "high"

    out[
        "clipped_y"
    ] = clipped

    out[
        "was_clipped"
    ] = (
        low_mask
        |
        high_mask
    )

    out[
        "clipped_side"
    ] = side

    out[
        "clip_lower"
    ] = lower

    out[
        "clip_upper"
    ] = upper

    return out


def sample_set(
    df
):

    return set(
        df[
            "sample_id"
        ].astype(str)
    )


def pair_set(
    df
):

    return set(
        df[
            "canonical_pair"
        ].astype(str)
    )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=" * 110
    )

    print(
        "CFGraph-Syn RANDOM 5-FOLD BENCHMARK v1"
    )

    print(
        "=" * 110
    )


    # ========================================================
    # Load canonical master table
    # ========================================================

    if not SOURCE_MASTER.exists():

        raise RuntimeError(
            f"Missing source master: "
            f"{SOURCE_MASTER}"
        )


    source = pd.read_csv(
        SOURCE_MASTER
    )


    missing = (
        REQUIRED_COLUMNS
        -
        set(
            source.columns
        )
    )


    if missing:

        raise RuntimeError(
            f"Source master missing columns: "
            f"{sorted(missing)}"
        )


    # ========================================================
    # Remove all old fold/clipping information.
    #
    # raw_y is retained and clipping is rebuilt from scratch.
    # ========================================================

    drop_columns = [
        col
        for col in FOLD_SPECIFIC_COLUMNS
        if col in source.columns
    ]


    master = source.drop(
        columns=drop_columns
    ).copy()


    # ========================================================
    # Fundamental audits
    # ========================================================

    if len(
        master
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} samples, "
            f"found {len(master)}"
        )


    if master[
        "sample_id"
    ].duplicated().any():

        duplicate_ids = (
            master.loc[
                master[
                    "sample_id"
                ].duplicated(
                    keep=False
                ),
                "sample_id"
            ]
            .astype(str)
            .tolist()
        )

        raise RuntimeError(
            "Duplicate sample_id values detected. "
            f"Examples: {duplicate_ids[:10]}"
        )


    if master[
        "canonical_pair"
    ].nunique() != EXPECTED_PAIRS:

        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS} canonical pairs, "
            f"found "
            f"{master['canonical_pair'].nunique()}"
        )


    benchmark_drugs = (
        set(
            master[
                "drug_a_key"
            ].astype(str)
        )
        |
        set(
            master[
                "drug_b_key"
            ].astype(str)
        )
    )


    if len(
        benchmark_drugs
    ) != EXPECTED_DRUGS:

        raise RuntimeError(
            f"Expected {EXPECTED_DRUGS} drugs, "
            f"found {len(benchmark_drugs)}"
        )


    if master[
        "cell_key"
    ].nunique() != EXPECTED_CELLS:

        raise RuntimeError(
            f"Expected {EXPECTED_CELLS} cells, "
            f"found "
            f"{master['cell_key'].nunique()}"
        )


    raw_y = pd.to_numeric(
        master[
            "raw_y"
        ],
        errors="raise"
    ).to_numpy(
        dtype=np.float64
    )


    if not np.isfinite(
        raw_y
    ).all():

        raise RuntimeError(
            "Non-finite raw_y values."
        )


    master[
        "raw_y"
    ] = raw_y


    # ========================================================
    # Stable row order before random splitting.
    #
    # This prevents accidental fold changes if the source CSV
    # is regenerated in a different row order.
    # ========================================================

    master[
        "_stable_sample_id"
    ] = (
        master[
            "sample_id"
        ].astype(str)
    )


    master = (
        master
        .sort_values(
            "_stable_sample_id",
            kind="mergesort"
        )
        .reset_index(
            drop=True
        )
    )


    master = master.drop(
        columns=[
            "_stable_sample_id"
        ]
    )


    print()
    print(
        "MASTER TABLE AUDIT"
    )

    print(
        "-" * 110
    )

    print(
        "samples       :",
        len(master)
    )

    print(
        "pairs         :",
        master[
            "canonical_pair"
        ].nunique()
    )

    print(
        "drugs         :",
        len(
            benchmark_drugs
        )
    )

    print(
        "cells         :",
        master[
            "cell_key"
        ].nunique()
    )

    print(
        f"raw mean      : "
        f"{master['raw_y'].mean():.9f}"
    )

    print(
        f"raw std       : "
        f"{master['raw_y'].std(ddof=0):.9f}"
    )

    print(
        f"raw min       : "
        f"{master['raw_y'].min():.9f}"
    )

    print(
        f"raw max       : "
        f"{master['raw_y'].max():.9f}"
    )


    # ========================================================
    # Outer RANDOM five-fold split
    #
    # Sample-level random KFold.
    #
    # Same pair is intentionally allowed in train/test.
    # ========================================================

    outer = KFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED,
    )


    all_indices = np.arange(
        len(master),
        dtype=np.int64
    )


    fold_audits = []

    oof_test_ids = []

    oof_clipped_values = []
    oof_clipped_flags = []
    oof_clipped_sides = []


    for fold, (
        dev_idx,
        test_idx
    ) in enumerate(
        outer.split(
            all_indices
        )
    ):

        # ====================================================
        # Inner train/validation split
        #
        # Random SAMPLE split from outer development pool.
        #
        # Validation samples are never used for clipping fit.
        # ====================================================

        (
            train_idx,
            val_idx
        ) = train_test_split(
            dev_idx,
            test_size=
                VAL_FRACTION_OF_DEV,
            random_state=
                SEED
                +
                100
                +
                fold,
            shuffle=True,
        )


        train_idx = np.asarray(
            train_idx,
            dtype=np.int64
        )

        val_idx = np.asarray(
            val_idx,
            dtype=np.int64
        )

        test_idx = np.asarray(
            test_idx,
            dtype=np.int64
        )


        train_raw = (
            master.iloc[
                train_idx
            ]
            .copy()
        )

        val_raw = (
            master.iloc[
                val_idx
            ]
            .copy()
        )

        test_raw = (
            master.iloc[
                test_idx
            ]
            .copy()
        )


        # ====================================================
        # Sample leakage must be exactly zero.
        # ====================================================

        train_samples = sample_set(
            train_raw
        )

        val_samples = sample_set(
            val_raw
        )

        test_samples = sample_set(
            test_raw
        )


        train_val_sample_overlap = len(
            train_samples
            &
            val_samples
        )

        train_test_sample_overlap = len(
            train_samples
            &
            test_samples
        )

        val_test_sample_overlap = len(
            val_samples
            &
            test_samples
        )


        if (
            train_val_sample_overlap
            != 0
            or
            train_test_sample_overlap
            != 0
            or
            val_test_sample_overlap
            != 0
        ):

            raise RuntimeError(
                f"Fold {fold}: sample leakage detected."
            )


        # ====================================================
        # Pair overlap is EXPECTED in Random benchmark.
        #
        # We record it explicitly instead of treating it as
        # leakage.
        # ====================================================

        train_pairs = pair_set(
            train_raw
        )

        val_pairs = pair_set(
            val_raw
        )

        test_pairs = pair_set(
            test_raw
        )


        train_test_pair_overlap = len(
            train_pairs
            &
            test_pairs
        )

        train_val_pair_overlap = len(
            train_pairs
            &
            val_pairs
        )

        val_test_pair_overlap = len(
            val_pairs
            &
            test_pairs
        )


        # ====================================================
        # TRAIN-ONLY clipping statistics
        # ====================================================

        train_y = train_raw[
            "raw_y"
        ].to_numpy(
            dtype=np.float64
        )


        train_mean = float(
            train_y.mean()
        )

        train_std = float(
            train_y.std(
                ddof=STD_DDOF
            )
        )


        if (
            not np.isfinite(
                train_mean
            )
            or
            not np.isfinite(
                train_std
            )
            or
            train_std <= 0
        ):

            raise RuntimeError(
                f"Fold {fold}: invalid "
                f"train mean/std."
            )


        lower = (
            train_mean
            -
            CLIP_SIGMA
            *
            train_std
        )

        upper = (
            train_mean
            +
            CLIP_SIGMA
            *
            train_std
        )


        # ====================================================
        # Apply SAME train-derived bounds to all roles
        # ====================================================

        train = clip_with_train_bounds(
            train_raw,
            lower,
            upper
        )

        val = clip_with_train_bounds(
            val_raw,
            lower,
            upper
        )

        test = clip_with_train_bounds(
            test_raw,
            lower,
            upper
        )


        train[
            "outer_fold"
        ] = fold

        val[
            "outer_fold"
        ] = fold

        test[
            "outer_fold"
        ] = fold


        train[
            "role"
        ] = "train"

        val[
            "role"
        ] = "val"

        test[
            "role"
        ] = "test"


        # ----------------------------------------------------
        # Train-derived preprocessing metadata
        # ----------------------------------------------------

        for frame in (
            train,
            val,
            test
        ):

            frame[
                "clip_train_mean"
            ] = train_mean

            frame[
                "clip_train_std"
            ] = train_std

            frame[
                "clip_sigma"
            ] = CLIP_SIGMA

            frame[
                "clip_std_ddof"
            ] = STD_DDOF

            frame[
                "split_type"
            ] = "random_sample"


        # ====================================================
        # Deterministic output ordering
        # ====================================================

        train = (
            train
            .sort_values(
                "sample_id",
                kind="mergesort"
            )
            .reset_index(
                drop=True
            )
        )

        val = (
            val
            .sort_values(
                "sample_id",
                kind="mergesort"
            )
            .reset_index(
                drop=True
            )
        )

        test = (
            test
            .sort_values(
                "sample_id",
                kind="mergesort"
            )
            .reset_index(
                drop=True
            )
        )


        all_roles = pd.concat(
            [
                train,
                val,
                test,
            ],
            ignore_index=True
        )


        all_roles = (
            all_roles
            .sort_values(
                "sample_id",
                kind="mergesort"
            )
            .reset_index(
                drop=True
            )
        )


        # ====================================================
        # Fold coverage audit
        # ====================================================

        if len(
            all_roles
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"Fold {fold}: all-role "
                f"sample count mismatch."
            )


        if all_roles[
            "sample_id"
        ].duplicated().any():

            raise RuntimeError(
                f"Fold {fold}: duplicate samples "
                f"in all_roles."
            )


        if set(
            all_roles[
                "sample_id"
            ].astype(str)
        ) != set(
            master[
                "sample_id"
            ].astype(str)
        ):

            raise RuntimeError(
                f"Fold {fold}: all-role "
                f"coverage mismatch."
            )


        # ====================================================
        # Save fold
        # ====================================================

        train.to_csv(
            OUT_DIR
            /
            f"fold{fold}_train_v1.csv.gz",
            index=False,
            compression="gzip",
        )


        val.to_csv(
            OUT_DIR
            /
            f"fold{fold}_val_v1.csv.gz",
            index=False,
            compression="gzip",
        )


        test.to_csv(
            OUT_DIR
            /
            f"fold{fold}_test_v1.csv.gz",
            index=False,
            compression="gzip",
        )


        all_roles.to_csv(
            OUT_DIR
            /
            f"fold{fold}_all_roles_v1.csv.gz",
            index=False,
            compression="gzip",
        )


        # ====================================================
        # OOF bookkeeping
        # ====================================================

        oof_test_ids.extend(
            test[
                "sample_id"
            ].astype(str)
            .tolist()
        )


        oof_clipped_values.extend(
            test[
                "clipped_y"
            ].to_numpy(
                dtype=np.float64
            )
            .tolist()
        )


        oof_clipped_flags.extend(
            test[
                "was_clipped"
            ].astype(bool)
            .tolist()
        )


        oof_clipped_sides.extend(
            test[
                "clipped_side"
            ].astype(str)
            .tolist()
        )


        # ====================================================
        # Fold audit
        # ====================================================

        audit = {
            "fold":
                fold,

            "n_train":
                int(
                    len(train)
                ),

            "n_val":
                int(
                    len(val)
                ),

            "n_test":
                int(
                    len(test)
                ),

            "n_train_pairs":
                int(
                    len(
                        train_pairs
                    )
                ),

            "n_val_pairs":
                int(
                    len(
                        val_pairs
                    )
                ),

            "n_test_pairs":
                int(
                    len(
                        test_pairs
                    )
                ),

            "train_test_pair_overlap":
                int(
                    train_test_pair_overlap
                ),

            "train_val_pair_overlap":
                int(
                    train_val_pair_overlap
                ),

            "val_test_pair_overlap":
                int(
                    val_test_pair_overlap
                ),

            "sample_overlap_total":
                int(
                    train_val_sample_overlap
                    +
                    train_test_sample_overlap
                    +
                    val_test_sample_overlap
                ),

            "train_raw_mean":
                train_mean,

            "train_raw_std":
                train_std,

            "clip_lower":
                float(
                    lower
                ),

            "clip_upper":
                float(
                    upper
                ),

            "train_n_clipped":
                int(
                    train[
                        "was_clipped"
                    ].sum()
                ),

            "val_n_clipped":
                int(
                    val[
                        "was_clipped"
                    ].sum()
                ),

            "test_n_clipped":
                int(
                    test[
                        "was_clipped"
                    ].sum()
                ),

            "test_n_clipped_low":
                int(
                    (
                        test[
                            "clipped_side"
                        ]
                        ==
                        "low"
                    ).sum()
                ),

            "test_n_clipped_high":
                int(
                    (
                        test[
                            "clipped_side"
                        ]
                        ==
                        "high"
                    ).sum()
                ),
        }


        fold_audits.append(
            audit
        )


        print()
        print(
            f"FOLD {fold}"
        )

        print(
            "-" * 110
        )

        print(
            f"train / val / test     : "
            f"{len(train)} / "
            f"{len(val)} / "
            f"{len(test)}"
        )

        print(
            f"train / val / test pairs: "
            f"{len(train_pairs)} / "
            f"{len(val_pairs)} / "
            f"{len(test_pairs)}"
        )

        print(
            f"train-test pair overlap : "
            f"{train_test_pair_overlap}"
        )

        print(
            f"sample overlap total    : "
            f"0"
        )

        print(
            f"train mean/std          : "
            f"{train_mean:.6f} / "
            f"{train_std:.6f}"
        )

        print(
            f"clip bounds             : "
            f"[{lower:.6f}, "
            f"{upper:.6f}]"
        )

        print(
            f"test clipped            : "
            f"{int(test['was_clipped'].sum())}"
        )


    # ========================================================
    # OOF test coverage audit
    # ========================================================

    if len(
        oof_test_ids
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"OOF test count mismatch: "
            f"{len(oof_test_ids)}"
        )


    if len(
        set(
            oof_test_ids
        )
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "OOF test sample IDs are not unique."
        )


    master_ids = set(
        master[
            "sample_id"
        ].astype(str)
    )


    if set(
        oof_test_ids
    ) != master_ids:

        raise RuntimeError(
            "OOF test coverage does not equal "
            "master sample set."
        )


    oof_clipped_values = np.asarray(
        oof_clipped_values,
        dtype=np.float64
    )


    oof_clipped_flags = np.asarray(
        oof_clipped_flags,
        dtype=bool
    )


    oof_clipped_sides = np.asarray(
        oof_clipped_sides,
        dtype=object
    )


    n_oof_clipped = int(
        oof_clipped_flags.sum()
    )


    n_oof_low = int(
        (
            oof_clipped_sides
            ==
            "low"
        ).sum()
    )


    n_oof_high = int(
        (
            oof_clipped_sides
            ==
            "high"
        ).sum()
    )


    # ========================================================
    # Freeze manifest
    # ========================================================

    fold_df = pd.DataFrame(
        fold_audits
    )


    fold_df.to_csv(
        REPORT_DIR
        /
        "fold_audit_v1.csv",
        index=False
    )


    summary = {
        "benchmark":
            "CFGraph-Syn fold-local clipped RANDOM v1",

        "split_unit":
            "sample",

        "outer_split":
            "5-fold shuffled KFold",

        "outer_seed":
            SEED,

        "inner_validation":
            (
                "random 10% of outer-fold "
                "development samples"
            ),

        "validation_fraction_of_dev":
            VAL_FRACTION_OF_DEV,

        "samples":
            EXPECTED_SAMPLES,

        "pairs":
            EXPECTED_PAIRS,

        "drugs":
            EXPECTED_DRUGS,

        "cells":
            EXPECTED_CELLS,

        "clip_sigma":
            CLIP_SIGMA,

        "std_ddof":
            STD_DDOF,

        "clip_bounds_source":
            "outer-fold training labels only",

        "sample_deletion":
            False,

        "test_labels_used_for_clip_fit":
            False,

        "raw_global_mean":
            float(
                master[
                    "raw_y"
                ].mean()
            ),

        "raw_global_std":
            float(
                master[
                    "raw_y"
                ].std(
                    ddof=0
                )
            ),

        "raw_global_min":
            float(
                master[
                    "raw_y"
                ].min()
            ),

        "raw_global_max":
            float(
                master[
                    "raw_y"
                ].max()
            ),

        "oof_test_n_clipped":
            n_oof_clipped,

        "oof_test_fraction_clipped":
            float(
                n_oof_clipped
                /
                EXPECTED_SAMPLES
            ),

        "oof_test_n_clipped_low":
            n_oof_low,

        "oof_test_n_clipped_high":
            n_oof_high,

        "oof_clipped_min":
            float(
                oof_clipped_values.min()
            ),

        "oof_clipped_max":
            float(
                oof_clipped_values.max()
            ),

        "sample_leakage_total":
            int(
                fold_df[
                    "sample_overlap_total"
                ].sum()
            ),

        # Pair overlap is expected for RANDOM split.
        "mean_train_test_pair_overlap":
            float(
                fold_df[
                    "train_test_pair_overlap"
                ].mean()
            ),

        "oof_test_coverage":
            (
                f"{len(oof_test_ids)}"
                f"/"
                f"{EXPECTED_SAMPLES}"
            ),

        "verdict":
            "PASS",
    }


    with open(
        REPORT_DIR
        /
        "benchmark_summary_v1.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )


    # ========================================================
    # Human-readable report
    # ========================================================

    lines = []

    lines.append(
        "=" * 110
    )

    lines.append(
        "CFGraph-Syn RANDOM 5-FOLD BENCHMARK v1"
    )

    lines.append(
        "=" * 110
    )

    lines.append(
        f"samples={EXPECTED_SAMPLES}"
    )

    lines.append(
        f"pairs={EXPECTED_PAIRS}"
    )

    lines.append(
        f"drugs={EXPECTED_DRUGS}"
    )

    lines.append(
        f"cells={EXPECTED_CELLS}"
    )

    lines.append(
        "split_unit=sample"
    )

    lines.append(
        "outer_split=5-fold shuffled random KFold"
    )

    lines.append(
        f"outer_seed={SEED}"
    )

    lines.append(
        (
            "validation=random 10% "
            "of each outer development pool"
        )
    )

    lines.append(
        f"clip_sigma={CLIP_SIGMA}"
    )

    lines.append(
        f"std_ddof={STD_DDOF}"
    )

    lines.append(
        (
            "clip_bounds_source="
            "outer-fold training labels only"
        )
    )

    lines.append(
        "sample_deletion=False"
    )

    lines.append(
        "test_labels_used_for_clip_fit=False"
    )

    lines.append(
        (
            f"raw_global_mean="
            f"{summary['raw_global_mean']:.9f}"
        )
    )

    lines.append(
        (
            f"raw_global_std="
            f"{summary['raw_global_std']:.9f}"
        )
    )

    lines.append(
        (
            f"raw_global_min="
            f"{summary['raw_global_min']:.9f}"
        )
    )

    lines.append(
        (
            f"raw_global_max="
            f"{summary['raw_global_max']:.9f}"
        )
    )

    lines.append(
        (
            f"oof_test_n_clipped="
            f"{n_oof_clipped}"
        )
    )

    lines.append(
        (
            "oof_test_fraction_clipped="
            f"{summary['oof_test_fraction_clipped']:.9f}"
        )
    )

    lines.append(
        (
            f"oof_test_n_clipped_low="
            f"{n_oof_low}"
        )
    )

    lines.append(
        (
            f"oof_test_n_clipped_high="
            f"{n_oof_high}"
        )
    )

    lines.append(
        (
            f"oof_clipped_min="
            f"{summary['oof_clipped_min']:.9f}"
        )
    )

    lines.append(
        (
            f"oof_clipped_max="
            f"{summary['oof_clipped_max']:.9f}"
        )
    )

    lines.append(
        (
            f"sample_leakage_total="
            f"{summary['sample_leakage_total']}"
        )
    )

    lines.append(
        (
            "mean_train_test_pair_overlap="
            f"{summary['mean_train_test_pair_overlap']:.3f}"
        )
    )

    lines.append(
        (
            f"oof_test_coverage="
            f"{summary['oof_test_coverage']}"
        )
    )

    lines.append(
        "verdict=PASS"
    )


    report = "\n".join(
        lines
    )


    with open(
        REPORT_DIR
        /
        "benchmark_report_v1.txt",
        "w"
    ) as f:

        f.write(
            report
            +
            "\n"
        )


    print()
    print(
        "=" * 110
    )

    print(
        "FINAL RANDOM BENCHMARK AUDIT"
    )

    print(
        "=" * 110
    )

    print(
        report
    )

    print()
    print(
        "Fold audit:"
    )

    print(
        fold_df.to_string(
            index=False
        )
    )

    print()
    print(
        "WROTE:"
    )

    print(
        OUT_DIR
    )

    print(
        REPORT_DIR
        /
        "benchmark_report_v1.txt"
    )

    print(
        REPORT_DIR
        /
        "benchmark_summary_v1.json"
    )

    print(
        REPORT_DIR
        /
        "fold_audit_v1.csv"
    )


if __name__ == "__main__":

    main()
