from pathlib import Path
import os
import copy
import math
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from scipy.stats import pearsonr, spearmanr


# ============================================================
# Paths
# ============================================================

ROOT = Path(os.environ.get("CELLFIRSTSYN_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
SCNARL = ROOT

LOEWE_FILE = (
    ROOT /
    "data/raw/oneil_loewe_benchmark/"
    "synergyloewe_madsp.txt"
)

CELL_ID_FILE = (
    ROOT /
    "data/raw/oneil_loewe_benchmark/"
    "madsp_cell/cell2id.tsv"
)

CELL_FEATURE_FILE = (
    ROOT /
    "data/raw/oneil_loewe_benchmark/"
    "madsp_cell/oneil_cellline_feat.npy"
)

MORGAN_FILE = (
    SCNARL /
    "data/frozen/oneil_fold_local_preprocessing_v1/"
    "drug_morgan_radius2_2048.npy"
)

DRUG_MANIFEST_FILE = (
    SCNARL /
    "data/frozen/oneil_fold_local_preprocessing_v1/"
    "drug_structure_index_v1.csv.gz"
)

ROLE_FILE = (
    ROOT /
    "splits/loewe_pairout_cv_roles_v1.csv"
)

REPORT_DIR = (
    ROOT /
    "reports/loewe_morgan_cell"
)

CHECKPOINT_DIR = (
    ROOT /
    "checkpoints/loewe_morgan_cell"
)


# ============================================================
# Frozen training contract
# ============================================================

SEED = 2024
N_FOLDS = 5

VALIDATION_PAIR_FRACTION = 0.10

BATCH_SIZE = 512
MAX_EPOCHS = 500
PATIENCE = 40

LR = 1e-3
WEIGHT_DECAY = 1e-4

DRUG_DIM = 256
CELL_DIM = 256

DROPOUT = 0.15


# ============================================================
# Reproducibility
# ============================================================

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# Utilities
# ============================================================

def normalize_name(x):

    return str(x).strip().upper()


def calculate_metrics(
    y_true,
    y_pred,
):

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    diff = (
        y_true - y_pred
    )

    mse = float(
        np.mean(
            diff ** 2
        )
    )

    rmse = float(
        np.sqrt(mse)
    )

    mae = float(
        np.mean(
            np.abs(diff)
        )
    )

    if (
        np.std(y_true) < 1e-12
        or
        np.std(y_pred) < 1e-12
    ):

        pearson = np.nan
        spearman = np.nan

    else:

        pearson = float(
            pearsonr(
                y_true,
                y_pred
            ).statistic
        )

        spearman = float(
            spearmanr(
                y_true,
                y_pred
            ).statistic
        )

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "pearson": pearson,
        "spearman": spearman,
    }


def count_trainable_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# Load and audit benchmark
# ============================================================

def load_benchmark():

    df = pd.read_csv(
        LOEWE_FILE,
        sep="\t"
    )

    required = [
        "drugname1",
        "drugname2",
        "cell_line",
        "synergy",
        "fold",
    ]

    for c in required:

        if c not in df.columns:

            raise RuntimeError(
                f"Missing benchmark column: {c}"
            )

    df = df.copy()

    a = (
        df["drugname1"]
        .astype(str)
    )

    b = (
        df["drugname2"]
        .astype(str)
    )

    df["drug_a_key"] = [
        normalize_name(x)
        for x in a
    ]

    df["drug_b_key"] = [
        normalize_name(x)
        for x in b
    ]

    df["cell_key"] = [
        normalize_name(x)
        for x in df["cell_line"]
    ]

    df["canonical_pair"] = np.where(
        df["drug_a_key"]
        <= df["drug_b_key"],

        df["drug_a_key"]
        + "||"
        + df["drug_b_key"],

        df["drug_b_key"]
        + "||"
        + df["drug_a_key"],
    )

    df["sample_id"] = (
        df["canonical_pair"]
        + "||"
        + df["cell_key"]
    )

    if len(df) != 22737:
        raise RuntimeError(
            f"Expected 22737 samples, got {len(df)}"
        )

    drugs = (
        set(
            df["drug_a_key"]
        )
        |
        set(
            df["drug_b_key"]
        )
    )

    if len(drugs) != 38:
        raise RuntimeError(
            f"Expected 38 drugs, got {len(drugs)}"
        )

    if (
        df["canonical_pair"]
        .nunique()
        != 583
    ):
        raise RuntimeError(
            "Expected 583 drug pairs."
        )

    if (
        df["cell_key"]
        .nunique()
        != 39
    ):
        raise RuntimeError(
            "Expected 39 cells."
        )

    if (
        df["sample_id"]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "Duplicate pair-cell samples."
        )

    pair_fold_n = (
        df.groupby(
            "canonical_pair"
        )["fold"]
        .nunique()
    )

    if (
        pair_fold_n.max()
        != 1
    ):
        raise RuntimeError(
            "MADSP outer-fold pair leakage detected."
        )

    expected_folds = {
        0, 1, 2, 3, 4
    }

    actual_folds = set(
        df["fold"]
        .astype(int)
        .unique()
        .tolist()
    )

    if actual_folds != expected_folds:

        raise RuntimeError(
            f"Unexpected folds: {actual_folds}"
        )

    return df


# ============================================================
# Fixed CV roles
#
# OUTER TEST:
#   exactly MADSP supplied fold.
#
# VALIDATION:
#   deterministic pair-level 10% split from remaining pairs.
#
# This does NOT modify the literature-compatible outer test fold.
# ============================================================

def build_cv_roles(df):

    rows = []

    for outer_fold in range(
        N_FOLDS
    ):

        test_pairs = set(
            df.loc[
                df["fold"] == outer_fold,
                "canonical_pair"
            ].unique()
        )

        trainval_pairs = sorted(
            set(
                df["canonical_pair"].unique()
            )
            - test_pairs
        )

        rng = np.random.default_rng(
            SEED + outer_fold
        )

        permuted = np.asarray(
            trainval_pairs,
            dtype=object
        ).copy()

        rng.shuffle(
            permuted
        )

        n_val_pairs = int(
            round(
                len(trainval_pairs)
                * VALIDATION_PAIR_FRACTION
            )
        )

        n_val_pairs = max(
            1,
            n_val_pairs
        )

        val_pairs = set(
            permuted[
                :n_val_pairs
            ].tolist()
        )

        train_pairs = (
            set(trainval_pairs)
            - val_pairs
        )

        if (
            train_pairs
            & val_pairs
        ):

            raise RuntimeError(
                "Train/val pair overlap."
            )

        if (
            train_pairs
            & test_pairs
        ):

            raise RuntimeError(
                "Train/test pair overlap."
            )

        if (
            val_pairs
            & test_pairs
        ):

            raise RuntimeError(
                "Val/test pair overlap."
            )

        for r in df[
            [
                "sample_id",
                "canonical_pair"
            ]
        ].itertuples(
            index=False
        ):

            if r.canonical_pair in test_pairs:
                role = "test"

            elif r.canonical_pair in val_pairs:
                role = "val"

            elif r.canonical_pair in train_pairs:
                role = "train"

            else:
                raise RuntimeError(
                    "Unassigned drug pair."
                )

            rows.append(
                {
                    "sample_id":
                        r.sample_id,

                    "outer_fold":
                        outer_fold,

                    "role":
                        role,
                }
            )

    roles = pd.DataFrame(
        rows
    )

    expected_rows = (
        len(df)
        * N_FOLDS
    )

    if len(roles) != expected_rows:
        raise RuntimeError(
            "Role table size mismatch."
        )

    ROLE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    roles.to_csv(
        ROLE_FILE,
        index=False
    )

    return roles


# ============================================================
# Drug feature loading / alignment
# ============================================================

def load_morgan(df):

    x = np.load(
        MORGAN_FILE
    ).astype(
        np.float32
    )

    manifest = pd.read_csv(
        DRUG_MANIFEST_FILE
    )

    if x.shape != (
        38,
        2048
    ):

        raise RuntimeError(
            f"Unexpected Morgan shape: {x.shape}"
        )

    manifest = (
        manifest
        .sort_values(
            "morgan_row_idx"
        )
        .reset_index(
            drop=True
        )
    )

    if len(manifest) != 38:
        raise RuntimeError(
            "Morgan manifest does not contain 38 drugs."
        )

    name_to_source_row = {}

    for r in manifest.itertuples(
        index=False
    ):

        key = normalize_name(
            r.drug_name
        )

        if key in name_to_source_row:

            raise RuntimeError(
                f"Duplicate normalized drug name: {key}"
            )

        name_to_source_row[
            key
        ] = int(
            r.morgan_row_idx
        )

    benchmark_drugs = sorted(
        set(
            df["drug_a_key"]
        )
        |
        set(
            df["drug_b_key"]
        )
    )

    missing = [
        d
        for d in benchmark_drugs
        if d not in name_to_source_row
    ]

    if missing:

        raise RuntimeError(
            "Missing Morgan drugs: "
            f"{missing}"
        )

    drug_to_model_row = {
        d: i
        for i, d
        in enumerate(
            benchmark_drugs
        )
    }

    aligned = np.stack(
        [
            x[
                name_to_source_row[
                    d
                ]
            ]
            for d in benchmark_drugs
        ],
        axis=0
    ).astype(
        np.float32
    )

    return (
        aligned,
        drug_to_model_row,
    )


# ============================================================
# Cell feature loading / alignment
# ============================================================

def load_cell_features(df):

    manifest = pd.read_csv(
        CELL_ID_FILE,
        sep="\t"
    )

    raw = np.load(
        CELL_FEATURE_FILE
    ).astype(
        np.float32
    )

    if (
        "cell" not in manifest.columns
        or
        "id" not in manifest.columns
    ):

        raise RuntimeError(
            "Expected cell2id columns: cell, id"
        )

    if len(manifest) != 39:
        raise RuntimeError(
            f"Expected 39 cell rows, got {len(manifest)}"
        )

    if raw.shape != (
        39,
        768
    ):

        raise RuntimeError(
            f"Expected cell features (39,768), got {raw.shape}"
        )

    if not np.isfinite(
        raw
    ).all():

        raise RuntimeError(
            "Non-finite cell features."
        )

    source_cell_to_row = {}

    for r in manifest.itertuples(
        index=False
    ):

        key = normalize_name(
            r.cell
        )

        source_row = int(
            r.id
        )

        if source_row < 0 or source_row >= 39:
            raise RuntimeError(
                f"Invalid cell id: {source_row}"
            )

        if key in source_cell_to_row:
            raise RuntimeError(
                f"Duplicate cell: {key}"
            )

        source_cell_to_row[
            key
        ] = source_row

    benchmark_cells = sorted(
        df["cell_key"]
        .unique()
        .tolist()
    )

    missing = [
        c
        for c in benchmark_cells
        if c not in source_cell_to_row
    ]

    if missing:

        raise RuntimeError(
            "Missing benchmark cells: "
            f"{missing}"
        )

    cell_to_model_row = {
        c: i
        for i, c
        in enumerate(
            benchmark_cells
        )
    }

    aligned = np.stack(
        [
            raw[
                source_cell_to_row[
                    c
                ]
            ]
            for c in benchmark_cells
        ],
        axis=0
    ).astype(
        np.float32
    )

    return (
        aligned,
        cell_to_model_row,
    )


# ============================================================
# Fold-local cell feature normalization
#
# Since every O'Neil drug pair has all 39 cells, all 39 cell
# lines occur in the training partition of every PairOut fold.
#
# Still, we fit normalization from unique TRAIN cells only.
# ============================================================

def normalize_cell_features(
    raw,
    train_df,
    cell_to_row,
):

    training_cells = sorted(
        train_df[
            "cell_key"
        ]
        .unique()
        .tolist()
    )

    rows = np.asarray(
        [
            cell_to_row[
                c
            ]
            for c in training_cells
        ],
        dtype=np.int64
    )

    X = raw[
        rows
    ].astype(
        np.float64
    )

    mean = X.mean(
        axis=0
    )

    std = X.std(
        axis=0,
        ddof=0
    )

    zero_var = (
        std < 1e-8
    )

    safe_std = std.copy()

    safe_std[
        zero_var
    ] = 1.0

    normalized = (
        (
            raw.astype(
                np.float64
            )
            - mean
        )
        / safe_std
    ).astype(
        np.float32
    )

    return (
        normalized,
        int(
            zero_var.sum()
        ),
        len(
            training_cells
        ),
    )


# ============================================================
# Dataset
# ============================================================

class LoeweDataset(Dataset):

    def __init__(
        self,
        df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    ):

        self.drug_a = np.asarray(
            [
                drug_to_row[
                    x
                ]
                for x in df[
                    "drug_a_key"
                ]
            ],
            dtype=np.int64
        )

        self.drug_b = np.asarray(
            [
                drug_to_row[
                    x
                ]
                for x in df[
                    "drug_b_key"
                ]
            ],
            dtype=np.int64
        )

        self.cell = np.asarray(
            [
                cell_to_row[
                    x
                ]
                for x in df[
                    "cell_key"
                ]
            ],
            dtype=np.int64
        )

        y = df[
            "synergy"
        ].to_numpy(
            dtype=np.float32
        )

        self.y = (
            (
                y
                - y_mean
            )
            / y_std
        ).astype(
            np.float32
        )

    def __len__(self):

        return len(
            self.y
        )

    def __getitem__(
        self,
        i
    ):

        return (
            torch.tensor(
                self.drug_a[i],
                dtype=torch.long
            ),

            torch.tensor(
                self.drug_b[i],
                dtype=torch.long
            ),

            torch.tensor(
                self.cell[i],
                dtype=torch.long
            ),

            torch.tensor(
                self.y[i],
                dtype=torch.float32
            ),

            i,
        )


# ============================================================
# Model
# ============================================================

class MorganEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                2048,
                512
            ),

            nn.LayerNorm(
                512
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                512,
                DRUG_DIM
            ),

            nn.LayerNorm(
                DRUG_DIM
            ),

            nn.GELU(),
        )

    def forward(
        self,
        x
    ):

        return self.net(
            x
        )


class CellEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                768,
                512
            ),

            nn.LayerNorm(
                512
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                512,
                CELL_DIM
            ),

            nn.LayerNorm(
                CELL_DIM
            ),

            nn.GELU(),
        )

    def forward(
        self,
        x
    ):

        return self.net(
            x
        )


class LoeweMorganCellModel(nn.Module):

    def __init__(
        self,
        morgan_matrix,
        cell_matrix,
    ):

        super().__init__()

        self.register_buffer(
            "morgan_matrix",
            torch.tensor(
                morgan_matrix,
                dtype=torch.float32
            )
        )

        self.register_buffer(
            "cell_matrix",
            torch.tensor(
                cell_matrix,
                dtype=torch.float32
            )
        )

        self.drug_encoder = (
            MorganEncoder()
        )

        self.cell_encoder = (
            CellEncoder()
        )

        predictor_dim = (
            DRUG_DIM * 3
            + CELL_DIM
        )

        self.regressor = nn.Sequential(

            nn.Linear(
                predictor_dim,
                512
            ),

            nn.LayerNorm(
                512
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                512,
                256
            ),

            nn.LayerNorm(
                256
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                256,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                128,
                1
            ),
        )

    def forward(
        self,
        drug_a,
        drug_b,
        cell,
    ):

        fp_a = self.morgan_matrix[
            drug_a
        ]

        fp_b = self.morgan_matrix[
            drug_b
        ]

        cell_feature = self.cell_matrix[
            cell
        ]

        # Shared drug encoder.
        a = self.drug_encoder(
            fp_a
        )

        b = self.drug_encoder(
            fp_b
        )

        c = self.cell_encoder(
            cell_feature
        )

        # Strict A/B exchange invariance.
        pair = torch.cat(
            [
                a + b,
                torch.abs(
                    a - b
                ),
                a * b,
            ],
            dim=-1
        )

        z = torch.cat(
            [
                pair,
                c,
            ],
            dim=-1
        )

        return (
            self.regressor(
                z
            )
            .squeeze(-1)
        )


# ============================================================
# Prediction
# ============================================================

@torch.no_grad()
def predict(
    model,
    loader,
    device,
    y_mean,
    y_std,
):

    model.eval()

    ys = []
    ps = []
    ids = []

    for (
        a,
        b,
        c,
        y,
        idx
    ) in loader:

        a = a.to(
            device
        )

        b = b.to(
            device
        )

        c = c.to(
            device
        )

        pred_std = model(
            a,
            b,
            c
        )

        pred = (
            pred_std
            .detach()
            .cpu()
            .numpy()
            * y_std
            + y_mean
        )

        y_raw = (
            y.numpy()
            * y_std
            + y_mean
        )

        ys.append(
            y_raw
        )

        ps.append(
            pred
        )

        ids.append(
            idx.numpy()
        )

    return (
        np.concatenate(
            ys
        ),

        np.concatenate(
            ps
        ),

        np.concatenate(
            ids
        ),
    )


# ============================================================
# One fold
# ============================================================

def run_fold(
    fold,
    benchmark,
    roles,
    morgan,
    cell_features,
    drug_to_row,
    cell_to_row,
    device,
):

    fold_seed = (
        SEED + fold
    )

    seed_everything(
        fold_seed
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
    ]

    df = benchmark.merge(
        fold_roles,
        on="sample_id",
        how="inner",
        validate="one_to_one"
    )

    if len(df) != len(
        benchmark
    ):
        raise RuntimeError(
            "Role coverage incomplete."
        )

    train_df = df[
        df["role"]
        == "train"
    ].copy()

    val_df = df[
        df["role"]
        == "val"
    ].copy()

    test_df = df[
        df["role"]
        == "test"
    ].copy()

    # --------------------------------------------------------
    # Explicit pair leakage audit
    # --------------------------------------------------------

    train_pairs = set(
        train_df[
            "canonical_pair"
        ]
    )

    val_pairs = set(
        val_df[
            "canonical_pair"
        ]
    )

    test_pairs = set(
        test_df[
            "canonical_pair"
        ]
    )

    if train_pairs & val_pairs:
        raise RuntimeError(
            "Train/val pair leakage."
        )

    if train_pairs & test_pairs:
        raise RuntimeError(
            "Train/test pair leakage."
        )

    if val_pairs & test_pairs:
        raise RuntimeError(
            "Val/test pair leakage."
        )

    # --------------------------------------------------------
    # Train-only target normalization
    # --------------------------------------------------------

    y_mean = float(
        train_df[
            "synergy"
        ].mean()
    )

    y_std = float(
        train_df[
            "synergy"
        ].std(
            ddof=0
        )
    )

    if (
        not math.isfinite(
            y_std
        )
        or y_std <= 0
    ):

        raise RuntimeError(
            f"Invalid target std: {y_std}"
        )

    # --------------------------------------------------------
    # Fold-local cell normalization
    # --------------------------------------------------------

    fold_cells, n_zero_var, n_train_cells = (
        normalize_cell_features(
            cell_features,
            train_df,
            cell_to_row,
        )
    )

    # All 39 cells should occur in every PairOut train set.
    if n_train_cells != 39:

        raise RuntimeError(
            f"Expected 39 training cells, "
            f"found {n_train_cells}"
        )

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_set = LoeweDataset(
        train_df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    )

    val_set = LoeweDataset(
        val_df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    )

    test_set = LoeweDataset(
        test_df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    )

    generator = (
        torch.Generator()
    )

    generator.manual_seed(
        fold_seed
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = LoeweMorganCellModel(
        morgan_matrix=morgan,
        cell_matrix=fold_cells,
    ).to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = nn.MSELoss()

    best_val = float(
        "inf"
    )

    best_epoch = -1
    best_state = None

    bad_epochs = 0

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        running_loss = 0.0
        n_seen = 0

        for (
            a,
            b,
            c,
            y,
            _
        ) in train_loader:

            a = a.to(
                device
            )

            b = b.to(
                device
            )

            c = c.to(
                device
            )

            y = y.to(
                device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            pred = model(
                a,
                b,
                c
            )

            loss = criterion(
                pred,
                y
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            running_loss += (
                float(
                    loss.item()
                )
                * len(y)
            )

            n_seen += len(
                y
            )

        train_loss = (
            running_loss
            / n_seen
        )

        y_val, p_val, _ = predict(
            model,
            val_loader,
            device,
            y_mean,
            y_std,
        )

        val_metrics = (
            calculate_metrics(
                y_val,
                p_val
            )
        )

        val_rmse = (
            val_metrics[
                "rmse"
            ]
        )

        if (
            val_rmse
            < best_val - 1e-6
        ):

            best_val = (
                val_rmse
            )

            best_epoch = (
                epoch
            )

            best_state = (
                copy.deepcopy(
                    model.state_dict()
                )
            )

            bad_epochs = 0

        else:

            bad_epochs += 1

        if (
            epoch == 1
            or epoch % 20 == 0
        ):

            print(
                f"[LOEWE BASELINE] "
                f"fold={fold} "
                f"epoch={epoch:03d} "
                f"train_mse_std="
                f"{train_loss:.6f} "
                f"val_rmse="
                f"{val_rmse:.6f} "
                f"best="
                f"{best_val:.6f}"
            )

        if bad_epochs >= PATIENCE:
            break

    if best_state is None:

        raise RuntimeError(
            "No best model state."
        )

    model.load_state_dict(
        best_state
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    y_test, p_test, test_idx = predict(
        model,
        test_loader,
        device,
        y_mean,
        y_std,
    )

    test_metrics = (
        calculate_metrics(
            y_test,
            p_test
        )
    )

    prediction_df = pd.DataFrame(
        {
            "sample_id":
                test_df.iloc[
                    test_idx
                ][
                    "sample_id"
                ].to_numpy(),

            "outer_fold":
                fold,

            "y_true":
                y_test,

            "y_pred":
                p_test,
        }
    )

    # --------------------------------------------------------
    # A/B invariance audit
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        batch = next(
            iter(
                test_loader
            )
        )

        a = batch[0].to(
            device
        )

        b = batch[1].to(
            device
        )

        c = batch[2].to(
            device
        )

        pred_ab = model(
            a,
            b,
            c
        )

        pred_ba = model(
            b,
            a,
            c
        )

        swap_max_abs_diff = float(
            torch.max(
                torch.abs(
                    pred_ab
                    - pred_ba
                )
            ).item()
        )

    # --------------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------------

    fold_dir = (
        CHECKPOINT_DIR /
        f"fold_{fold}"
    )

    fold_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "model_state_dict":
                best_state,

            "y_mean":
                y_mean,

            "y_std":
                y_std,

            "best_epoch":
                best_epoch,

            "best_val_rmse":
                best_val,

            "config": {
                "seed":
                    fold_seed,

                "batch_size":
                    BATCH_SIZE,

                "lr":
                    LR,

                "weight_decay":
                    WEIGHT_DECAY,

                "drug_dim":
                    DRUG_DIM,

                "cell_dim":
                    CELL_DIM,

                "dropout":
                    DROPOUT,
            },
        },

        fold_dir /
        "model.pt"
    )

    result = {
        "fold":
            fold,

        "n_train":
            len(train_df),

        "n_val":
            len(val_df),

        "n_test":
            len(test_df),

        "n_train_pairs":
            len(train_pairs),

        "n_val_pairs":
            len(val_pairs),

        "n_test_pairs":
            len(test_pairs),

        "best_epoch":
            best_epoch,

        "best_val_rmse":
            best_val,

        "target_train_mean":
            y_mean,

        "target_train_std":
            y_std,

        "cell_zero_variance_features":
            n_zero_var,

        "trainable_parameters":
            count_trainable_parameters(
                model
            ),

        "swap_max_abs_diff":
            swap_max_abs_diff,

        **test_metrics,
    }

    print()
    print(
        f"RESULT fold={fold}: "
        f"RMSE="
        f"{test_metrics['rmse']:.6f}, "
        f"MAE="
        f"{test_metrics['mae']:.6f}, "
        f"MSE="
        f"{test_metrics['mse']:.6f}, "
        f"Pearson="
        f"{test_metrics['pearson']:.6f}, "
        f"Spearman="
        f"{test_metrics['spearman']:.6f}, "
        f"best_epoch="
        f"{best_epoch}, "
        f"swap="
        f"{swap_max_abs_diff:.2e}"
    )
    print()

    return (
        result,
        prediction_df,
    )


# ============================================================
# Main
# ============================================================

def main():

    seed_everything(
        SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "DEVICE:",
        device
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            )
        )

    benchmark = (
        load_benchmark()
    )

    print(
        "BENCHMARK:",
        len(benchmark),
        "samples |",
        benchmark[
            "canonical_pair"
        ].nunique(),
        "pairs |",
        benchmark[
            "cell_key"
        ].nunique(),
        "cells"
    )

    morgan, drug_to_row = (
        load_morgan(
            benchmark
        )
    )

    cell_features, cell_to_row = (
        load_cell_features(
            benchmark
        )
    )

    print(
        "MORGAN:",
        morgan.shape
    )

    print(
        "CELL FEATURES:",
        cell_features.shape
    )

    roles = build_cv_roles(
        benchmark
    )

    # --------------------------------------------------------
    # Print split audit
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("CV ROLE AUDIT")
    print("=" * 80)

    for fold in range(
        N_FOLDS
    ):

        r = roles[
            roles[
                "outer_fold"
            ] == fold
        ]

        merged = benchmark[
            [
                "sample_id",
                "canonical_pair"
            ]
        ].merge(
            r,
            on="sample_id",
            how="inner"
        )

        print(
            "fold",
            fold,
            "| train",
            int(
                (
                    merged["role"]
                    == "train"
                ).sum()
            ),
            "| val",
            int(
                (
                    merged["role"]
                    == "val"
                ).sum()
            ),
            "| test",
            int(
                (
                    merged["role"]
                    == "test"
                ).sum()
            ),
            "| test pairs",
            merged.loc[
                merged["role"]
                == "test",
                "canonical_pair"
            ].nunique()
        )

    # --------------------------------------------------------
    # Run
    # --------------------------------------------------------

    results = []
    predictions = []

    for fold in range(
        N_FOLDS
    ):

        print()
        print("=" * 80)
        print(
            "OUTER FOLD",
            fold
        )
        print("=" * 80)

        result, pred = run_fold(
            fold=fold,
            benchmark=benchmark,
            roles=roles,
            morgan=morgan,
            cell_features=cell_features,
            drug_to_row=drug_to_row,
            cell_to_row=cell_to_row,
            device=device,
        )

        results.append(
            result
        )

        predictions.append(
            pred
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df = pd.DataFrame(
        results
    )

    prediction_df = pd.concat(
        predictions,
        ignore_index=True
    )

    result_df.to_csv(
        REPORT_DIR /
        "fold_metrics_v1.csv",
        index=False
    )

    prediction_df.to_csv(
        REPORT_DIR /
        "oof_predictions_v1.csv.gz",
        index=False,
        compression="gzip"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {}

    print()
    print("=" * 80)
    print(
        "STANDARD O'NEIL LOEWE "
        "MORGAN + CELL BASELINE"
    )
    print("=" * 80)

    for metric in [
        "mse",
        "rmse",
        "mae",
        "pearson",
        "spearman",
    ]:

        mean = float(
            result_df[
                metric
            ].mean()
        )

        std = float(
            result_df[
                metric
            ].std(
                ddof=1
            )
        )

        summary[
            f"{metric}_mean"
        ] = mean

        summary[
            f"{metric}_std"
        ] = std

        print(
            f"{metric:10s}: "
            f"{mean:.6f} "
            f"± {std:.6f}"
        )

    summary[
        "trainable_parameters"
    ] = int(
        result_df[
            "trainable_parameters"
        ].iloc[0]
    )

    summary[
        "max_swap_abs_diff"
    ] = float(
        result_df[
            "swap_max_abs_diff"
        ].max()
    )

    pd.DataFrame(
        [summary]
    ).to_csv(
        REPORT_DIR /
        "summary_v1.csv",
        index=False
    )

    print()
    print(
        "trainable parameters:",
        summary[
            "trainable_parameters"
        ]
    )

    print(
        "max A/B swap difference:",
        summary[
            "max_swap_abs_diff"
        ]
    )

    print()
    print("WROTE:")
    print(
        ROLE_FILE
    )
    print(
        REPORT_DIR /
        "fold_metrics_v1.csv"
    )
    print(
        REPORT_DIR /
        "summary_v1.csv"
    )
    print(
        REPORT_DIR /
        "oof_predictions_v1.csv.gz"
    )


if __name__ == "__main__":
    main()
