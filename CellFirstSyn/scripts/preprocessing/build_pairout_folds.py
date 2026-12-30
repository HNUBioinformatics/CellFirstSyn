from pathlib import Path
import os
import importlib.util
import json

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

ROOT = Path(os.environ.get("CELLFIRSTSYN_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

BASE_SCRIPT = (
    ROOT /
    "scripts/shared/oneil_source_adapter.py"
)

OUT_DIR = (
    ROOT /
    "data/processed/cfgraph/fold_local_clipped_v1"
)

REPORT_DIR = (
    ROOT /
    "reports/cfgraph/benchmark_v1"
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
# Contract
# ============================================================

N_FOLDS = 5
CLIP_SIGMA = 3.0

# Population standard deviation.
# Frozen explicitly for reproducibility.
STD_DDOF = 0

EXPECTED_SAMPLES = 22737
EXPECTED_PAIRS = 583
EXPECTED_DRUGS = 38
EXPECTED_CELLS = 39


# ============================================================
# Load frozen benchmark implementation
# ============================================================

spec = importlib.util.spec_from_file_location(
    "loewe_base",
    BASE_SCRIPT,
)

base = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    base
)


# ============================================================
# Helpers
# ============================================================

def assert_no_pair_overlap(
    train_df,
    val_df,
    test_df,
    fold,
):
    train_pairs = set(
        train_df["canonical_pair"]
    )

    val_pairs = set(
        val_df["canonical_pair"]
    )

    test_pairs = set(
        test_df["canonical_pair"]
    )

    tv = train_pairs & val_pairs
    tt = train_pairs & test_pairs
    vt = val_pairs & test_pairs

    if tv:
        raise RuntimeError(
            f"Fold {fold}: "
            f"train/val pair leakage: "
            f"{len(tv)} pairs"
        )

    if tt:
        raise RuntimeError(
            f"Fold {fold}: "
            f"train/test pair leakage: "
            f"{len(tt)} pairs"
        )

    if vt:
        raise RuntimeError(
            f"Fold {fold}: "
            f"val/test pair leakage: "
            f"{len(vt)} pairs"
        )

    return {
        "n_train_pairs":
            len(train_pairs),

        "n_val_pairs":
            len(val_pairs),

        "n_test_pairs":
            len(test_pairs),

        "train_val_pair_overlap":
            0,

        "train_test_pair_overlap":
            0,

        "val_test_pair_overlap":
            0,
    }


def summarize_role(
    df,
    role,
    clip_low,
    clip_high,
):
    raw = df[
        "raw_y"
    ].to_numpy(
        dtype=np.float64
    )

    clipped = df[
        "clipped_y"
    ].to_numpy(
        dtype=np.float64
    )

    low_mask = (
        raw < clip_low
    )

    high_mask = (
        raw > clip_high
    )

    changed = (
        np.abs(
            raw - clipped
        )
        >
        1e-12
    )

    return {
        "role":
            role,

        "n":
            len(df),

        "raw_mean":
            float(
                raw.mean()
            ),

        "raw_std":
            float(
                raw.std(
                    ddof=STD_DDOF
                )
            ),

        "raw_min":
            float(
                raw.min()
            ),

        "raw_max":
            float(
                raw.max()
            ),

        "clipped_mean":
            float(
                clipped.mean()
            ),

        "clipped_std":
            float(
                clipped.std(
                    ddof=STD_DDOF
                )
            ),

        "clipped_min":
            float(
                clipped.min()
            ),

        "clipped_max":
            float(
                clipped.max()
            ),

        "n_clipped_low":
            int(
                low_mask.sum()
            ),

        "n_clipped_high":
            int(
                high_mask.sum()
            ),

        "n_clipped_total":
            int(
                changed.sum()
            ),

        "fraction_clipped":
            float(
                changed.mean()
            ),
    }


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=" * 100
    )
    print(
        "CFGraph-Syn Fold-Local ±3σ Benchmark Builder"
    )
    print(
        "=" * 100
    )

    # --------------------------------------------------------
    # Load frozen O'Neil benchmark
    # --------------------------------------------------------

    benchmark = (
        base.load_benchmark()
        .copy()
    )

    roles = (
        base.build_cv_roles(
            benchmark
        )
        .copy()
    )

    print()
    print(
        "Loaded benchmark:",
        len(benchmark)
    )

    print(
        "Unique pairs:",
        benchmark[
            "canonical_pair"
        ].nunique()
    )

    print(
        "Unique drugs:",
        len(
            set(
                benchmark[
                    "drug_a_key"
                ]
            )
            |
            set(
                benchmark[
                    "drug_b_key"
                ]
            )
        )
    )

    print(
        "Unique cells:",
        benchmark[
            "cell_key"
        ].nunique()
    )


    # --------------------------------------------------------
    # Frozen benchmark audits
    # --------------------------------------------------------

    if len(
        benchmark
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_SAMPLES} samples, "
            f"found {len(benchmark)}"
        )


    if benchmark[
        "canonical_pair"
    ].nunique() != EXPECTED_PAIRS:

        raise RuntimeError(
            "Pair count mismatch."
        )


    unique_drugs = (
        set(
            benchmark[
                "drug_a_key"
            ]
        )
        |
        set(
            benchmark[
                "drug_b_key"
            ]
        )
    )

    if len(
        unique_drugs
    ) != EXPECTED_DRUGS:

        raise RuntimeError(
            "Drug count mismatch."
        )


    if benchmark[
        "cell_key"
    ].nunique() != EXPECTED_CELLS:

        raise RuntimeError(
            "Cell count mismatch."
        )


    if benchmark[
        "sample_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate sample_id "
            "in benchmark."
        )


    # ========================================================
    # Global raw-label summary
    #
    # Diagnostic only.
    # NOT used for clipping.
    # ========================================================

    raw_y_global = benchmark[
        "synergy"
    ].to_numpy(
        dtype=np.float64
    )

    global_summary = {
        "n_samples":
            len(benchmark),

        "n_pairs":
            benchmark[
                "canonical_pair"
            ].nunique(),

        "n_drugs":
            len(
                unique_drugs
            ),

        "n_cells":
            benchmark[
                "cell_key"
            ].nunique(),

        "raw_mean":
            float(
                raw_y_global.mean()
            ),

        "raw_std":
            float(
                raw_y_global.std(
                    ddof=STD_DDOF
                )
            ),

        "raw_min":
            float(
                raw_y_global.min()
            ),

        "raw_max":
            float(
                raw_y_global.max()
            ),

        "raw_q01":
            float(
                np.quantile(
                    raw_y_global,
                    0.01
                )
            ),

        "raw_q05":
            float(
                np.quantile(
                    raw_y_global,
                    0.05
                )
            ),

        "raw_q50":
            float(
                np.quantile(
                    raw_y_global,
                    0.50
                )
            ),

        "raw_q95":
            float(
                np.quantile(
                    raw_y_global,
                    0.95
                )
            ),

        "raw_q99":
            float(
                np.quantile(
                    raw_y_global,
                    0.99
                )
            ),
    }


    # ========================================================
    # Build fold-local clipped benchmark
    # ========================================================

    fold_manifest_rows = []
    role_summary_rows = []
    all_fold_rows = []
    test_oof_rows = []


    for fold in range(
        N_FOLDS
    ):

        print()
        print(
            "#" * 100
        )
        print(
            f"OUTER FOLD {fold}"
        )
        print(
            "#" * 100
        )


        fold_roles = roles[
            roles[
                "outer_fold"
            ] == fold
        ][
            [
                "sample_id",
                "role"
            ]
        ].copy()


        fold_df = benchmark.merge(
            fold_roles,
            on="sample_id",
            how="inner",
            validate="one_to_one"
        )


        if len(
            fold_df
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"Fold {fold}: "
                f"role coverage incomplete."
            )


        train_df = fold_df[
            fold_df[
                "role"
            ] == "train"
        ].copy()

        val_df = fold_df[
            fold_df[
                "role"
            ] == "val"
        ].copy()

        test_df = fold_df[
            fold_df[
                "role"
            ] == "test"
        ].copy()


        # ----------------------------------------------------
        # Pair-disjoint audit
        # ----------------------------------------------------

        pair_audit = (
            assert_no_pair_overlap(
                train_df,
                val_df,
                test_df,
                fold,
            )
        )


        # ----------------------------------------------------
        # TRAIN-ONLY clipping parameters
        # ----------------------------------------------------

        train_y = train_df[
            "synergy"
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
                f"Fold {fold}: "
                f"invalid train label stats."
            )


        clip_low = float(
            train_mean
            -
            CLIP_SIGMA
            *
            train_std
        )

        clip_high = float(
            train_mean
            +
            CLIP_SIGMA
            *
            train_std
        )


        print(
            f"train mean = "
            f"{train_mean:.6f}"
        )

        print(
            f"train std  = "
            f"{train_std:.6f}"
        )

        print(
            f"clip low   = "
            f"{clip_low:.6f}"
        )

        print(
            f"clip high  = "
            f"{clip_high:.6f}"
        )


        # ----------------------------------------------------
        # Apply SAME train-derived bounds to train/val/test
        # ----------------------------------------------------

        processed_roles = {}


        for role_name, source_df in [
            (
                "train",
                train_df
            ),
            (
                "val",
                val_df
            ),
            (
                "test",
                test_df
            ),
        ]:

            x = (
                source_df
                .copy()
                .reset_index(
                    drop=True
                )
            )

            x[
                "raw_y"
            ] = x[
                "synergy"
            ].astype(
                np.float64
            )

            x[
                "clipped_y"
            ] = np.clip(
                x[
                    "raw_y"
                ].to_numpy(
                    dtype=np.float64
                ),
                clip_low,
                clip_high,
            )

            x[
                "was_clipped"
            ] = (
                np.abs(
                    x[
                        "raw_y"
                    ]
                    -
                    x[
                        "clipped_y"
                    ]
                )
                >
                1e-12
            )

            x[
                "clipped_side"
            ] = np.where(
                x[
                    "raw_y"
                ]
                <
                clip_low,
                "LOW",
                np.where(
                    x[
                        "raw_y"
                    ]
                    >
                    clip_high,
                    "HIGH",
                    "NONE",
                )
            )

            x[
                "outer_fold"
            ] = fold

            x[
                "clip_train_mean"
            ] = train_mean

            x[
                "clip_train_std"
            ] = train_std

            x[
                "clip_sigma"
            ] = CLIP_SIGMA

            x[
                "clip_low"
            ] = clip_low

            x[
                "clip_high"
            ] = clip_high

            processed_roles[
                role_name
            ] = x


            # Save role-specific table.
            role_file = (
                OUT_DIR /
                f"fold{fold}_{role_name}_v1.csv.gz"
            )

            x.to_csv(
                role_file,
                index=False,
                compression="gzip"
            )


            role_summary = summarize_role(
                x,
                role_name,
                clip_low,
                clip_high,
            )

            role_summary[
                "fold"
            ] = fold

            role_summary[
                "clip_low"
            ] = clip_low

            role_summary[
                "clip_high"
            ] = clip_high

            role_summary_rows.append(
                role_summary
            )


            print()
            print(
                f"{role_name.upper():5s} "
                f"n={len(x):5d} "
                f"clipped="
                f"{int(x['was_clipped'].sum()):4d} "
                f"("
                f"{x['was_clipped'].mean()*100:.2f}%"
                f") "
                f"raw=["
                f"{x['raw_y'].min():.2f}, "
                f"{x['raw_y'].max():.2f}"
                f"] "
                f"clip=["
                f"{x['clipped_y'].min():.2f}, "
                f"{x['clipped_y'].max():.2f}"
                f"]"
            )


        # ----------------------------------------------------
        # Combined per-fold table
        # ----------------------------------------------------

        fold_processed = pd.concat(
            [
                processed_roles[
                    "train"
                ],
                processed_roles[
                    "val"
                ],
                processed_roles[
                    "test"
                ],
            ],
            ignore_index=True
        )


        if len(
            fold_processed
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"Fold {fold}: "
                f"processed sample count mismatch."
            )


        combined_file = (
            OUT_DIR /
            f"fold{fold}_all_roles_v1.csv.gz"
        )

        fold_processed.to_csv(
            combined_file,
            index=False,
            compression="gzip"
        )


        all_fold_rows.append(
            fold_processed
        )


        # ----------------------------------------------------
        # OOF TEST audit
        # ----------------------------------------------------

        test_oof_rows.append(
            processed_roles[
                "test"
            ][
                [
                    "sample_id",
                    "canonical_pair",
                    "cell_key",
                    "outer_fold",
                    "raw_y",
                    "clipped_y",
                    "was_clipped",
                    "clipped_side",
                    "clip_low",
                    "clip_high",
                ]
            ].copy()
        )


        # ----------------------------------------------------
        # Fold manifest
        # ----------------------------------------------------

        fold_manifest_rows.append(
            {
                "fold":
                    fold,

                "n_train":
                    len(
                        processed_roles[
                            "train"
                        ]
                    ),

                "n_val":
                    len(
                        processed_roles[
                            "val"
                        ]
                    ),

                "n_test":
                    len(
                        processed_roles[
                            "test"
                        ]
                    ),

                **pair_audit,

                "train_label_mean_raw":
                    train_mean,

                "train_label_std_raw":
                    train_std,

                "clip_sigma":
                    CLIP_SIGMA,

                "clip_low":
                    clip_low,

                "clip_high":
                    clip_high,

                "train_n_clipped":
                    int(
                        processed_roles[
                            "train"
                        ][
                            "was_clipped"
                        ].sum()
                    ),

                "val_n_clipped":
                    int(
                        processed_roles[
                            "val"
                        ][
                            "was_clipped"
                        ].sum()
                    ),

                "test_n_clipped":
                    int(
                        processed_roles[
                            "test"
                        ][
                            "was_clipped"
                        ].sum()
                    ),
            }
        )


    # ========================================================
    # OOF TEST coverage audit
    # ========================================================

    test_oof = pd.concat(
        test_oof_rows,
        ignore_index=True
    )


    if len(
        test_oof
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"OOF test coverage expected "
            f"{EXPECTED_SAMPLES}, "
            f"found {len(test_oof)}"
        )


    if test_oof[
        "sample_id"
    ].duplicated().any():

        dup_n = int(
            test_oof[
                "sample_id"
            ].duplicated().sum()
        )

        raise RuntimeError(
            f"OOF test duplicate samples: "
            f"{dup_n}"
        )


    benchmark_ids = set(
        benchmark[
            "sample_id"
        ]
    )

    oof_ids = set(
        test_oof[
            "sample_id"
        ]
    )

    if benchmark_ids != oof_ids:

        raise RuntimeError(
            "OOF test sample IDs "
            "do not exactly cover benchmark."
        )


    if test_oof[
        "canonical_pair"
    ].nunique() != EXPECTED_PAIRS:

        raise RuntimeError(
            "OOF test pair coverage mismatch."
        )


    # ========================================================
    # Save manifests
    # ========================================================

    fold_manifest = pd.DataFrame(
        fold_manifest_rows
    )

    role_summary = pd.DataFrame(
        role_summary_rows
    )


    fold_manifest.to_csv(
        OUT_DIR /
        "fold_manifest_v1.csv",
        index=False
    )


    role_summary.to_csv(
        OUT_DIR /
        "role_label_summary_v1.csv",
        index=False
    )


    test_oof.to_csv(
        OUT_DIR /
        "oof_test_clipped_labels_v1.csv.gz",
        index=False,
        compression="gzip"
    )


    # Full expanded table:
    # each original sample appears once per outer fold.
    all_fold_expanded = pd.concat(
        all_fold_rows,
        ignore_index=True
    )


    expected_expanded = (
        EXPECTED_SAMPLES
        *
        N_FOLDS
    )


    if len(
        all_fold_expanded
    ) != expected_expanded:

        raise RuntimeError(
            "Expanded fold table "
            "count mismatch."
        )


    all_fold_expanded.to_csv(
        OUT_DIR /
        "all_folds_all_roles_v1.csv.gz",
        index=False,
        compression="gzip"
    )


    # ========================================================
    # Benchmark audit summary
    # ========================================================

    oof_raw = test_oof[
        "raw_y"
    ].to_numpy(
        dtype=np.float64
    )

    oof_clipped = test_oof[
        "clipped_y"
    ].to_numpy(
        dtype=np.float64
    )

    changed = test_oof[
        "was_clipped"
    ].to_numpy(
        dtype=bool
    )


    final_audit = {
        **global_summary,

        "n_folds":
            N_FOLDS,

        "clip_sigma":
            CLIP_SIGMA,

        "std_ddof":
            STD_DDOF,

        "sample_deletion_count":
            0,

        "oof_test_n":
            len(
                test_oof
            ),

        "oof_unique_samples":
            test_oof[
                "sample_id"
            ].nunique(),

        "oof_unique_pairs":
            test_oof[
                "canonical_pair"
            ].nunique(),

        "oof_n_clipped":
            int(
                changed.sum()
            ),

        "oof_fraction_clipped":
            float(
                changed.mean()
            ),

        "oof_n_clipped_low":
            int(
                (
                    test_oof[
                        "clipped_side"
                    ]
                    ==
                    "LOW"
                ).sum()
            ),

        "oof_n_clipped_high":
            int(
                (
                    test_oof[
                        "clipped_side"
                    ]
                    ==
                    "HIGH"
                ).sum()
            ),

        "oof_raw_min":
            float(
                oof_raw.min()
            ),

        "oof_raw_max":
            float(
                oof_raw.max()
            ),

        "oof_clipped_min":
            float(
                oof_clipped.min()
            ),

        "oof_clipped_max":
            float(
                oof_clipped.max()
            ),

        "pair_leakage_total":
            int(
                fold_manifest[
                    [
                        "train_val_pair_overlap",
                        "train_test_pair_overlap",
                        "val_test_pair_overlap",
                    ]
                ]
                .to_numpy()
                .sum()
            ),

        "test_labels_used_to_fit_clip_bounds":
            False,

        "verdict":
            "PASS",
    }


    with open(
        OUT_DIR /
        "benchmark_audit_v1.json",
        "w"
    ) as f:

        json.dump(
            final_audit,
            f,
            indent=2
        )


    # ========================================================
    # Human-readable report
    # ========================================================

    with open(
        REPORT_DIR /
        "benchmark_report_v1.txt",
        "w"
    ) as f:

        f.write(
            "CFGraph-Syn fold-local clipped benchmark v1\n"
        )

        f.write(
            "=" * 72
            +
            "\n"
        )

        f.write(
            f"samples="
            f"{EXPECTED_SAMPLES}\n"
        )

        f.write(
            f"pairs="
            f"{EXPECTED_PAIRS}\n"
        )

        f.write(
            f"drugs="
            f"{EXPECTED_DRUGS}\n"
        )

        f.write(
            f"cells="
            f"{EXPECTED_CELLS}\n"
        )

        f.write(
            f"folds="
            f"{N_FOLDS}\n"
        )

        f.write(
            f"clip_sigma="
            f"{CLIP_SIGMA}\n"
        )

        f.write(
            f"std_ddof="
            f"{STD_DDOF}\n"
        )

        f.write(
            "clip_bounds_source="
            "outer-fold training labels only\n"
        )

        f.write(
            "sample_deletion=False\n"
        )

        f.write(
            "test_labels_used_for_clip_fit=False\n"
        )

        f.write(
            f"raw_global_mean="
            f"{global_summary['raw_mean']:.9f}\n"
        )

        f.write(
            f"raw_global_std="
            f"{global_summary['raw_std']:.9f}\n"
        )

        f.write(
            f"raw_global_min="
            f"{global_summary['raw_min']:.9f}\n"
        )

        f.write(
            f"raw_global_max="
            f"{global_summary['raw_max']:.9f}\n"
        )

        f.write(
            f"oof_test_n_clipped="
            f"{final_audit['oof_n_clipped']}\n"
        )

        f.write(
            f"oof_test_fraction_clipped="
            f"{final_audit['oof_fraction_clipped']:.9f}\n"
        )

        f.write(
            f"oof_test_n_clipped_low="
            f"{final_audit['oof_n_clipped_low']}\n"
        )

        f.write(
            f"oof_test_n_clipped_high="
            f"{final_audit['oof_n_clipped_high']}\n"
        )

        f.write(
            f"oof_clipped_min="
            f"{final_audit['oof_clipped_min']:.9f}\n"
        )

        f.write(
            f"oof_clipped_max="
            f"{final_audit['oof_clipped_max']:.9f}\n"
        )

        f.write(
            f"pair_leakage_total="
            f"{final_audit['pair_leakage_total']}\n"
        )

        f.write(
            "oof_test_coverage="
            "22737/22737\n"
        )

        f.write(
            "verdict=PASS\n"
        )


    # ========================================================
    # Console output
    # ========================================================

    print()
    print(
        "=" * 100
    )
    print(
        "FINAL AUDIT"
    )
    print(
        "=" * 100
    )

    print(
        f"samples                : "
        f"{EXPECTED_SAMPLES}"
    )

    print(
        f"pairs                  : "
        f"{EXPECTED_PAIRS}"
    )

    print(
        f"drugs                  : "
        f"{EXPECTED_DRUGS}"
    )

    print(
        f"cells                  : "
        f"{EXPECTED_CELLS}"
    )

    print(
        f"sample deletion        : "
        f"0"
    )

    print(
        f"pair leakage total     : "
        f"{final_audit['pair_leakage_total']}"
    )

    print(
        f"OOF test coverage      : "
        f"{len(test_oof)}/"
        f"{EXPECTED_SAMPLES}"
    )

    print(
        f"OOF clipped samples    : "
        f"{final_audit['oof_n_clipped']} "
        f"("
        f"{final_audit['oof_fraction_clipped']*100:.2f}%"
        f")"
    )

    print(
        f"OOF clipped LOW        : "
        f"{final_audit['oof_n_clipped_low']}"
    )

    print(
        f"OOF clipped HIGH       : "
        f"{final_audit['oof_n_clipped_high']}"
    )

    print(
        f"raw global range       : "
        f"["
        f"{global_summary['raw_min']:.6f}, "
        f"{global_summary['raw_max']:.6f}"
        f"]"
    )

    print(
        f"OOF clipped range      : "
        f"["
        f"{final_audit['oof_clipped_min']:.6f}, "
        f"{final_audit['oof_clipped_max']:.6f}"
        f"]"
    )

    print(
        f"test used to fit bounds: "
        f"False"
    )

    print()
    print(
        "FOLD MANIFEST"
    )
    print(
        "-" * 100
    )

    print(
        fold_manifest[
            [
                "fold",
                "n_train",
                "n_val",
                "n_test",
                "n_train_pairs",
                "n_val_pairs",
                "n_test_pairs",
                "train_label_mean_raw",
                "train_label_std_raw",
                "clip_low",
                "clip_high",
                "train_n_clipped",
                "val_n_clipped",
                "test_n_clipped",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "VERDICT: PASS"
    )

    print()
    print(
        "WROTE:"
    )

    for p in [
        OUT_DIR /
        "fold_manifest_v1.csv",

        OUT_DIR /
        "role_label_summary_v1.csv",

        OUT_DIR /
        "oof_test_clipped_labels_v1.csv.gz",

        OUT_DIR /
        "all_folds_all_roles_v1.csv.gz",

        OUT_DIR /
        "benchmark_audit_v1.json",

        REPORT_DIR /
        "benchmark_report_v1.txt",
    ]:
        print(
            p
        )


if __name__ == "__main__":
    main()
