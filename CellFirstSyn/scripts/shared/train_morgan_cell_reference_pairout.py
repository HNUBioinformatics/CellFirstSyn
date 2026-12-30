from pathlib import Path
import os
import json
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

BENCHMARK_DIR = (
    ROOT /
    "data/processed/cfgraph/fold_local_clipped_v1"
)

MORGAN_FILE = (
    SCNARL /
    "data/frozen/"
    "oneil_fold_local_preprocessing_v1/"
    "drug_morgan_radius2_2048.npy"
)

DRUG_INDEX_FILE = (
    SCNARL /
    "data/frozen/"
    "oneil_fold_local_preprocessing_v1/"
    "drug_structure_index_v1.csv.gz"
)

EXPRESSION_FILE = (
    ROOT /
    "data/processed/mechanism/"
    "cell_expression_39x3384_d2b.npy"
)

MECHANISM_DIR = (
    ROOT /
    "data/processed/mechanism"
)

REPORT_DIR = (
    ROOT /
    "reports/cfgraph/b0_morgan_expression_v1"
)

CHECKPOINT_DIR = (
    ROOT /
    "checkpoints/cfgraph/b0_morgan_expression_v1"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Frozen contract
# ============================================================

SEED = 2024

N_FOLDS = 5

EXPECTED_SAMPLES = 22737
EXPECTED_PAIRS = 583
EXPECTED_DRUGS = 38
EXPECTED_CELLS = 39

BATCH_SIZE = 512

MAX_EPOCHS = 500
PATIENCE = 40

LR = 1e-3
WEIGHT_DECAY = 1e-4

DRUG_DIM = 256
CELL_DIM = 256
PAIR_DIM = 256

DROPOUT = 0.15

GRAD_CLIP = 5.0


# ============================================================
# Reproducibility
# ============================================================

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Metrics
# ============================================================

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

    error = (
        y_true
        -
        y_pred
    )

    mse = float(
        np.mean(
            error ** 2
        )
    )

    rmse = float(
        np.sqrt(
            mse
        )
    )

    mae = float(
        np.mean(
            np.abs(
                error
            )
        )
    )

    if (
        np.std(y_true) <= 1e-12
        or
        np.std(y_pred) <= 1e-12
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
        "mse":
            mse,

        "rmse":
            rmse,

        "mae":
            mae,

        "pearson":
            pearson,

        "spearman":
            spearman,
    }


# ============================================================
# Generic table reader
# ============================================================

def read_table(path):

    path = Path(path)

    if path.suffix == ".gz":

        return pd.read_csv(
            path,
            compression="gzip"
        )

    return pd.read_csv(
        path
    )


# ============================================================
# Drug mapping
# ============================================================

def find_drug_key_column(
    drug_index,
    benchmark_drugs,
):

    preferred = [
        "drug_key",
        "drug_name",
        "drugname",
        "name",
        "canonical_name",
        "drug",
    ]

    benchmark_drugs = set(
        str(x)
        for x in benchmark_drugs
    )


    # --------------------------------------------------------
    # First try preferred columns
    # --------------------------------------------------------

    for col in preferred:

        if col not in drug_index.columns:
            continue

        values = set(
            drug_index[
                col
            ]
            .dropna()
            .astype(str)
        )

        if benchmark_drugs.issubset(
            values
        ):

            return col


    # --------------------------------------------------------
    # Then search all columns
    # --------------------------------------------------------

    for col in drug_index.columns:

        values = set(
            drug_index[
                col
            ]
            .dropna()
            .astype(str)
        )

        if benchmark_drugs.issubset(
            values
        ):

            return col


    raise RuntimeError(
        "Could not find a drug identity column "
        "covering all benchmark drugs."
    )


def load_morgan(
    benchmark,
):

    if not MORGAN_FILE.exists():

        raise RuntimeError(
            f"Missing Morgan asset: "
            f"{MORGAN_FILE}"
        )

    if not DRUG_INDEX_FILE.exists():

        raise RuntimeError(
            f"Missing drug index: "
            f"{DRUG_INDEX_FILE}"
        )


    morgan = np.load(
        MORGAN_FILE
    ).astype(
        np.float32
    )


    drug_index = read_table(
        DRUG_INDEX_FILE
    )


    if len(
        drug_index
    ) != morgan.shape[0]:

        raise RuntimeError(
            "Morgan rows and drug-index rows "
            "do not match."
        )


    benchmark_drugs = sorted(
        set(
            benchmark[
                "drug_a_key"
            ].astype(str)
        )
        |
        set(
            benchmark[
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


    key_col = find_drug_key_column(
        drug_index,
        benchmark_drugs,
    )


    index_values = (
        drug_index[
            key_col
        ]
        .astype(str)
        .tolist()
    )


    if len(
        set(
            index_values
        )
    ) != len(
        index_values
    ):

        raise RuntimeError(
            f"Drug key column {key_col} "
            f"is not unique."
        )


    row_map = {
        key:
            i
        for i, key
        in enumerate(
            index_values
        )
    }


    missing = [
        x
        for x in benchmark_drugs
        if x not in row_map
    ]


    if missing:

        raise RuntimeError(
            f"Missing Morgan drugs: "
            f"{missing}"
        )


    # --------------------------------------------------------
    # Reorder exactly to benchmark-drug order
    # --------------------------------------------------------

    ordered = np.stack(
        [
            morgan[
                row_map[
                    drug
                ]
            ]
            for drug in benchmark_drugs
        ],
        axis=0
    ).astype(
        np.float32
    )


    drug_to_row = {
        drug:
            i
        for i, drug
        in enumerate(
            benchmark_drugs
        )
    }


    return (
        ordered,
        drug_to_row,
        key_col,
    )


# ============================================================
# Expression cell-row alignment
# ============================================================

CELL_EXPRESSION_MANIFEST = (
    ROOT /
    "data/processed/mechanism/"
    "cell_expression_manifest_d2b.csv"
)


def normalize_string(x):
    return str(x).strip().upper()


def load_expression(
    benchmark,
):

    if not EXPRESSION_FILE.exists():

        raise RuntimeError(
            f"Missing expression matrix: "
            f"{EXPRESSION_FILE}"
        )


    if not CELL_EXPRESSION_MANIFEST.exists():

        raise RuntimeError(
            f"Missing frozen cell-expression manifest: "
            f"{CELL_EXPRESSION_MANIFEST}"
        )


    expression = np.load(
        EXPRESSION_FILE
    ).astype(
        np.float32
    )


    manifest = pd.read_csv(
        CELL_EXPRESSION_MANIFEST
    )


    if expression.shape != (
        EXPECTED_CELLS,
        3384
    ):

        raise RuntimeError(
            f"Expected expression shape "
            f"({EXPECTED_CELLS},3384), "
            f"found {expression.shape}"
        )


    required = {
        "expression_row",
        "cell_key",
    }


    if not required.issubset(
        manifest.columns
    ):

        raise RuntimeError(
            f"Cell-expression manifest must contain "
            f"{sorted(required)}"
        )


    if len(
        manifest
    ) != EXPECTED_CELLS:

        raise RuntimeError(
            f"Expected {EXPECTED_CELLS} "
            f"cell manifest rows, "
            f"found {len(manifest)}"
        )


    manifest = (
        manifest
        .copy()
    )


    manifest[
        "expression_row"
    ] = pd.to_numeric(
        manifest[
            "expression_row"
        ],
        errors="raise"
    ).astype(
        int
    )


    manifest[
        "cell_key"
    ] = [
        normalize_string(x)
        for x in manifest[
            "cell_key"
        ]
    ]


    if manifest[
        "expression_row"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate expression_row "
            "in cell manifest."
        )


    if manifest[
        "cell_key"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate cell_key "
            "in cell manifest."
        )


    if set(
        manifest[
            "expression_row"
        ].tolist()
    ) != set(
        range(
            EXPECTED_CELLS
        )
    ):

        raise RuntimeError(
            "Expression rows must be exactly "
            "0..38."
        )


    benchmark_cells = sorted(
        normalize_string(x)
        for x in benchmark[
            "cell_key"
        ].unique()
    )


    source_map = {
        normalize_string(
            row.cell_key
        ):
        int(
            row.expression_row
        )
        for row
        in manifest.itertuples(
            index=False
        )
    }


    missing = [
        cell
        for cell in benchmark_cells
        if cell not in source_map
    ]


    extra = sorted(
        set(
            source_map
        )
        -
        set(
            benchmark_cells
        )
    )


    if missing or extra:

        raise RuntimeError(
            "Cell-expression identity mismatch. "
            f"missing={missing}, "
            f"extra={extra}"
        )


    # --------------------------------------------------------
    # Reorder source matrix into benchmark model-row order.
    #
    # From this point forward:
    #
    # expression[i] and cell_to_row[cell] refer to the same
    # benchmark cell identity.
    # --------------------------------------------------------

    aligned = np.stack(
        [
            expression[
                source_map[
                    cell
                ]
            ]
            for cell in benchmark_cells
        ],
        axis=0
    ).astype(
        np.float32
    )


    cell_to_row = {
        cell:
            i
        for i, cell
        in enumerate(
            benchmark_cells
        )
    }


    if not np.isfinite(
        aligned
    ).all():

        raise RuntimeError(
            "Non-finite values in "
            "aligned expression matrix."
        )


    print()
    print(
        "CELL EXPRESSION ALIGNMENT PASS"
    )

    print(
        "source matrix:",
        expression.shape
    )

    print(
        "aligned matrix:",
        aligned.shape
    )

    print(
        "manifest:",
        CELL_EXPRESSION_MANIFEST
    )

    print(
        "cell coverage:",
        len(
            cell_to_row
        ),
        "/",
        EXPECTED_CELLS
    )


    return (
        aligned,
        cell_to_row,
        CELL_EXPRESSION_MANIFEST,
        "expression_row",
    )


# ============================================================
# Fold-local expression normalization
# ============================================================

def normalize_expression_fold(
    expression,
    train_df,
    cell_to_row,
):

    train_cells = sorted(
        train_df[
            "cell_key"
        ]
        .astype(str)
        .unique()
        .tolist()
    )


    train_rows = np.asarray(
        [
            cell_to_row[
                cell
            ]
            for cell in train_cells
        ],
        dtype=np.int64
    )


    train_expression = expression[
        train_rows
    ]


    mean = train_expression.mean(
        axis=0,
        keepdims=True
    )

    std = train_expression.std(
        axis=0,
        ddof=0,
        keepdims=True
    )


    zero_var = (
        std
        <
        1e-8
    )


    n_zero_var = int(
        zero_var.sum()
    )


    safe_std = std.copy()

    safe_std[
        zero_var
    ] = 1.0


    normalized = (
        expression
        -
        mean
    ) / safe_std


    normalized = np.nan_to_num(
        normalized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(
        np.float32
    )


    return (
        normalized,
        n_zero_var,
        len(train_cells),
    )


# ============================================================
# Dataset
# ============================================================

class B0Dataset(Dataset):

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
                    str(x)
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
                    str(x)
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
                    str(x)
                ]
                for x in df[
                    "cell_key"
                ]
            ],
            dtype=np.int64
        )


        raw_y = df[
            "clipped_y"
        ].to_numpy(
            dtype=np.float32
        )


        self.y = (
            (
                raw_y
                -
                y_mean
            )
            /
            y_std
        ).astype(
            np.float32
        )


    def __len__(
        self
    ):

        return len(
            self.y
        )


    def __getitem__(
        self,
        idx
    ):

        return (
            torch.tensor(
                self.drug_a[
                    idx
                ],
                dtype=torch.long
            ),

            torch.tensor(
                self.drug_b[
                    idx
                ],
                dtype=torch.long
            ),

            torch.tensor(
                self.cell[
                    idx
                ],
                dtype=torch.long
            ),

            torch.tensor(
                self.y[
                    idx
                ],
                dtype=torch.float32
            ),

            idx,
        )


# ============================================================
# B0 architecture
# ============================================================

class DrugEncoder(nn.Module):

    def __init__(
        self,
        input_dim=2048,
        hidden_dim=512,
        output_dim=DRUG_DIM,
    ):

        super().__init__()


        self.net = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.LayerNorm(
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                hidden_dim,
                output_dim
            ),

            nn.LayerNorm(
                output_dim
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

    def __init__(
        self,
        input_dim,
    ):

        super().__init__()


        self.net = nn.Sequential(

            nn.Linear(
                input_dim,
                1024
            ),

            nn.LayerNorm(
                1024
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                1024,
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


class B0MorganExpressionModel(nn.Module):

    def __init__(
        self,
        morgan_matrix,
        expression_matrix,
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
            "expression_matrix",
            torch.tensor(
                expression_matrix,
                dtype=torch.float32
            )
        )


        self.drug_encoder = DrugEncoder(
            input_dim=
                morgan_matrix.shape[1]
        )


        self.cell_encoder = CellEncoder(
            input_dim=
                expression_matrix.shape[1]
        )


        # ----------------------------------------------------
        # Symmetric pair representation:
        #
        # [A+B, |A-B|, A*B]
        #
        # Exactly invariant to A/B exchange.
        # ----------------------------------------------------

        self.pair_encoder = nn.Sequential(

            nn.Linear(
                DRUG_DIM * 3,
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
                PAIR_DIM
            ),

            nn.LayerNorm(
                PAIR_DIM
            ),

            nn.GELU(),
        )


        # ----------------------------------------------------
        # Simple cell-conditioned pair modulation.
        #
        # This is deliberately simple.
        # It is NOT the future CFGraph innovation.
        # ----------------------------------------------------

        self.cell_gate = nn.Sequential(

            nn.Linear(
                CELL_DIM,
                PAIR_DIM
            ),

            nn.Tanh(),
        )


        # ----------------------------------------------------
        # Regression head
        # ----------------------------------------------------

        self.regressor = nn.Sequential(

            nn.Linear(
                PAIR_DIM
                +
                CELL_DIM
                +
                PAIR_DIM,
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

            nn.Linear(
                128,
                1
            ),
        )


    def encode_pair(
        self,
        a_idx,
        b_idx,
    ):

        m_a = self.morgan_matrix[
            a_idx
        ]

        m_b = self.morgan_matrix[
            b_idx
        ]


        h_a = self.drug_encoder(
            m_a
        )

        h_b = self.drug_encoder(
            m_b
        )


        symmetric = torch.cat(
            [
                h_a + h_b,

                torch.abs(
                    h_a - h_b
                ),

                h_a * h_b,
            ],
            dim=-1
        )


        pair = self.pair_encoder(
            symmetric
        )


        return pair


    def forward(
        self,
        a_idx,
        b_idx,
        cell_idx,
    ):

        pair = self.encode_pair(
            a_idx,
            b_idx,
        )


        expression = (
            self.expression_matrix[
                cell_idx
            ]
        )


        cell = self.cell_encoder(
            expression
        )


        gate = self.cell_gate(
            cell
        )


        conditioned_pair = (
            pair
            *
            (
                1.0
                +
                gate
            )
        )


        fused = torch.cat(
            [
                pair,
                cell,
                conditioned_pair,
            ],
            dim=-1
        )


        return (
            self.regressor(
                fused
            )
            .squeeze(
                -1
            )
        )


# ============================================================
# Utilities
# ============================================================

def count_trainable_parameters(
    model
):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


@torch.no_grad()
def predict(
    model,
    loader,
    device,
    y_mean,
    y_std,
):

    model.eval()


    all_y = []
    all_p = []
    all_idx = []


    for (
        a,
        b,
        cell,
        y_std_target,
        idx
    ) in loader:

        a = a.to(
            device,
            non_blocking=True
        )

        b = b.to(
            device,
            non_blocking=True
        )

        cell = cell.to(
            device,
            non_blocking=True
        )


        pred_std = model(
            a,
            b,
            cell,
        )


        pred = (
            pred_std
            .detach()
            .cpu()
            .numpy()
            *
            y_std
            +
            y_mean
        )


        target = (
            y_std_target
            .numpy()
            *
            y_std
            +
            y_mean
        )


        all_y.append(
            target
        )

        all_p.append(
            pred
        )

        all_idx.append(
            idx.numpy()
        )


    return (
        np.concatenate(
            all_y
        ),

        np.concatenate(
            all_p
        ),

        np.concatenate(
            all_idx
        ),
    )


# ============================================================
# One fold
# ============================================================

def run_fold(
    fold,
    morgan,
    expression,
    drug_to_row,
    cell_to_row,
    device,
):

    fold_seed = (
        SEED
        +
        fold
    )

    seed_everything(
        fold_seed
    )


    print()
    print(
        "#" * 100
    )
    print(
        f"B0 OUTER FOLD {fold}"
    )
    print(
        "#" * 100
    )


    train_file = (
        BENCHMARK_DIR /
        f"fold{fold}_train_v1.csv.gz"
    )

    val_file = (
        BENCHMARK_DIR /
        f"fold{fold}_val_v1.csv.gz"
    )

    test_file = (
        BENCHMARK_DIR /
        f"fold{fold}_test_v1.csv.gz"
    )


    train_df = read_table(
        train_file
    )

    val_df = read_table(
        val_file
    )

    test_df = read_table(
        test_file
    )


    # ========================================================
    # Basic role audits
    # ========================================================

    if (
        len(train_df)
        +
        len(val_df)
        +
        len(test_df)
        !=
        EXPECTED_SAMPLES
    ):

        raise RuntimeError(
            f"Fold {fold}: sample count mismatch."
        )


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


    # ========================================================
    # Fold-local expression normalization
    # ========================================================

    (
        expression_fold,
        n_zero_var,
        n_train_cells,
    ) = normalize_expression_fold(
        expression,
        train_df,
        cell_to_row,
    )


    # ========================================================
    # Train-only target standardization
    #
    # IMPORTANT:
    # target here is already fold-local clipped_y.
    # ========================================================

    train_y = train_df[
        "clipped_y"
    ].to_numpy(
        dtype=np.float64
    )


    y_mean = float(
        train_y.mean()
    )

    y_std = float(
        train_y.std(
            ddof=0
        )
    )


    if (
        not math.isfinite(
            y_mean
        )
        or
        not math.isfinite(
            y_std
        )
        or
        y_std <= 0
    ):

        raise RuntimeError(
            f"Invalid target scale "
            f"fold={fold}"
        )


    # ========================================================
    # Dataset
    # ========================================================

    train_set = B0Dataset(
        train_df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    )

    val_set = B0Dataset(
        val_df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    )

    test_set = B0Dataset(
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
        batch_size=
            BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=
            torch.cuda.is_available(),
        generator=generator,
    )


    val_loader = DataLoader(
        val_set,
        batch_size=
            BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=
            torch.cuda.is_available(),
    )


    test_loader = DataLoader(
        test_set,
        batch_size=
            BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=
            torch.cuda.is_available(),
    )


    # ========================================================
    # Model
    # ========================================================

    model = B0MorganExpressionModel(
        morgan_matrix=
            morgan,

        expression_matrix=
            expression_fold,
    ).to(
        device
    )


    n_params = (
        count_trainable_parameters(
            model
        )
    )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=
            LR,
        weight_decay=
            WEIGHT_DECAY,
    )


    criterion = nn.MSELoss()


    best_val_rmse = float(
        "inf"
    )

    best_epoch = -1
    best_state = None

    bad_epochs = 0


    # ========================================================
    # Training
    # ========================================================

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
            cell,
            y,
            _
        ) in train_loader:

            a = a.to(
                device,
                non_blocking=True
            )

            b = b.to(
                device,
                non_blocking=True
            )

            cell = cell.to(
                device,
                non_blocking=True
            )

            y = y.to(
                device,
                non_blocking=True
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            pred = model(
                a,
                b,
                cell,
            )


            loss = criterion(
                pred,
                y
            )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=
                    GRAD_CLIP
            )


            optimizer.step()


            running_loss += (
                float(
                    loss.item()
                )
                *
                len(y)
            )

            n_seen += len(
                y
            )


        train_loss = (
            running_loss
            /
            n_seen
        )


        # ----------------------------------------------------
        # Validation uses clipped Loewe in original units.
        # ----------------------------------------------------

        (
            y_val,
            p_val,
            _
        ) = predict(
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


        val_rmse = float(
            val_metrics[
                "rmse"
            ]
        )


        if (
            val_rmse
            <
            best_val_rmse - 1e-6
        ):

            best_val_rmse = (
                val_rmse
            )

            best_epoch = (
                epoch
            )

            best_state = {
                key:
                    value
                    .detach()
                    .cpu()
                    .clone()
                for key, value
                in model.state_dict().items()
            }

            bad_epochs = 0

        else:

            bad_epochs += 1


        if (
            epoch == 1
            or
            epoch % 20 == 0
        ):

            print(
                f"fold={fold} "
                f"epoch={epoch:03d} "
                f"train_mse_std="
                f"{train_loss:.6f} "
                f"val_rmse="
                f"{val_rmse:.6f} "
                f"best="
                f"{best_val_rmse:.6f}"
            )


        if (
            bad_epochs
            >=
            PATIENCE
        ):

            break


    if best_state is None:

        raise RuntimeError(
            f"No checkpoint selected "
            f"for fold {fold}"
        )


    model.load_state_dict(
        best_state
    )


    # ========================================================
    # Test
    # ========================================================

    (
        y_test,
        p_test,
        test_indices,
    ) = predict(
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


    ordered_test = (
        test_df.iloc[
            test_indices
        ]
        .reset_index(
            drop=True
        )
    )


    # ========================================================
    # A/B symmetry audit
    # ========================================================

    model.eval()


    with torch.no_grad():

        (
            a,
            b,
            cell,
            _,
            _
        ) = next(
            iter(
                test_loader
            )
        )


        a = a.to(
            device
        )

        b = b.to(
            device
        )

        cell = cell.to(
            device
        )


        pred_ab = model(
            a,
            b,
            cell,
        )


        pred_ba = model(
            b,
            a,
            cell,
        )


        swap_max_abs_diff = float(
            torch.max(
                torch.abs(
                    pred_ab
                    -
                    pred_ba
                )
            ).item()
        )


    if swap_max_abs_diff > 1e-6:

        raise RuntimeError(
            f"A/B symmetry failure "
            f"fold={fold}: "
            f"{swap_max_abs_diff}"
        )


    # ========================================================
    # Prediction table
    # ========================================================

    pred_df = pd.DataFrame(
        {
            "sample_id":
                ordered_test[
                    "sample_id"
                ].to_numpy(),

            "canonical_pair":
                ordered_test[
                    "canonical_pair"
                ].to_numpy(),

            "drug_a_key":
                ordered_test[
                    "drug_a_key"
                ].to_numpy(),

            "drug_b_key":
                ordered_test[
                    "drug_b_key"
                ].to_numpy(),

            "cell_key":
                ordered_test[
                    "cell_key"
                ].to_numpy(),

            "outer_fold":
                fold,

            "raw_y":
                ordered_test[
                    "raw_y"
                ].to_numpy(
                    dtype=np.float64
                ),

            "y_true":
                y_test,

            "y_pred":
                p_test,

            "was_clipped":
                ordered_test[
                    "was_clipped"
                ].to_numpy(),

            "clipped_side":
                ordered_test[
                    "clipped_side"
                ].to_numpy(),
        }
    )


    # ========================================================
    # Save checkpoint
    # ========================================================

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

            "fold":
                fold,

            "seed":
                fold_seed,

            "best_epoch":
                best_epoch,

            "best_val_rmse":
                best_val_rmse,

            "target_train_mean":
                y_mean,

            "target_train_std":
                y_std,

            "expression_zero_variance_features":
                n_zero_var,

            "n_train_cells":
                n_train_cells,

            "trainable_parameters":
                n_params,

            "benchmark":
                "CFGraph-Syn fold-local clipped v1",

            "model":
                "B0 Morgan + Expression",
        },

        fold_dir /
        "model.pt"
    )


    result = {
        "fold":
            fold,

        "n_train":
            len(
                train_df
            ),

        "n_val":
            len(
                val_df
            ),

        "n_test":
            len(
                test_df
            ),

        "n_train_pairs":
            len(
                train_pairs
            ),

        "n_val_pairs":
            len(
                val_pairs
            ),

        "n_test_pairs":
            len(
                test_pairs
            ),

        "best_epoch":
            best_epoch,

        "best_val_rmse":
            best_val_rmse,

        "target_train_mean":
            y_mean,

        "target_train_std":
            y_std,

        "expression_zero_variance_features":
            n_zero_var,

        "n_train_cells":
            n_train_cells,

        "trainable_parameters":
            n_params,

        "swap_max_abs_diff":
            swap_max_abs_diff,

        "n_test_clipped":
            int(
                ordered_test[
                    "was_clipped"
                ].sum()
            ),

        **test_metrics,
    }


    print()
    print(
        f"RESULT B0 fold={fold}: "
        f"RMSE="
        f"{test_metrics['rmse']:.6f} "
        f"MAE="
        f"{test_metrics['mae']:.6f} "
        f"PCC="
        f"{test_metrics['pearson']:.6f} "
        f"SCC="
        f"{test_metrics['spearman']:.6f} "
        f"epoch="
        f"{best_epoch} "
        f"swap="
        f"{swap_max_abs_diff:.2e}"
    )

    print()


    return (
        result,
        pred_df,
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
        else
        "cpu"
    )


    print(
        "=" * 100
    )
    print(
        "CFGraph-Syn B0"
    )
    print(
        "=" * 100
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


    # ========================================================
    # Benchmark identity from fold0
    # ========================================================

    benchmark = read_table(
        BENCHMARK_DIR /
        "fold0_all_roles_v1.csv.gz"
    )


    if len(
        benchmark
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "Benchmark sample count mismatch."
        )


    if benchmark[
        "canonical_pair"
    ].nunique() != EXPECTED_PAIRS:

        raise RuntimeError(
            "Benchmark pair count mismatch."
        )


    if benchmark[
        "cell_key"
    ].nunique() != EXPECTED_CELLS:

        raise RuntimeError(
            "Benchmark cell count mismatch."
        )


    # ========================================================
    # Load drug and cell assets
    # ========================================================

    (
        morgan,
        drug_to_row,
        drug_key_column,
    ) = load_morgan(
        benchmark
    )


    (
        expression,
        cell_to_row,
        cell_manifest_path,
        cell_manifest_column,
    ) = load_expression(
        benchmark
    )


    print()
    print(
        "B0 CONTRACT"
    )
    print(
        "-" * 100
    )


    print(
        "samples:",
        EXPECTED_SAMPLES
    )

    print(
        "pairs:",
        EXPECTED_PAIRS
    )

    print(
        "drugs:",
        EXPECTED_DRUGS
    )

    print(
        "cells:",
        EXPECTED_CELLS
    )

    print(
        "Morgan shape:",
        morgan.shape
    )

    print(
        "Expression shape:",
        expression.shape
    )

    print(
        "Drug index column:",
        drug_key_column
    )

    print(
        "Cell manifest:",
        cell_manifest_path
    )

    print(
        "Cell manifest column:",
        cell_manifest_column
    )

    print(
        "target:",
        "fold-local clipped Loewe"
    )

    print(
        "loss:",
        "MSE"
    )

    print(
        "split:",
        "frozen pair-disjoint 5-fold"
    )

    print(
        "drug representation:",
        "Morgan radius2 2048"
    )

    print(
        "cell representation:",
        "3384-gene expression"
    )

    print(
        "pair interaction:",
        "symmetric [A+B, |A-B|, A*B]"
    )

    print(
        "cell conditioning:",
        "simple pair feature modulation"
    )

    print(
        "signed magnitude:",
        False
    )

    print(
        "A/B invariance required:",
        True
    )


    # ========================================================
    # Run 5 folds
    # ========================================================

    fold_results = []
    oof_predictions = []


    for fold in range(
        N_FOLDS
    ):

        result, pred = run_fold(
            fold=fold,
            morgan=morgan,
            expression=expression,
            drug_to_row=drug_to_row,
            cell_to_row=cell_to_row,
            device=device,
        )

        fold_results.append(
            result
        )

        oof_predictions.append(
            pred
        )


    fold_df = pd.DataFrame(
        fold_results
    )


    oof = pd.concat(
        oof_predictions,
        ignore_index=True
    )


    # ========================================================
    # OOF audits
    # ========================================================

    if len(
        oof
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} OOF predictions, "
            f"found {len(oof)}"
        )


    if oof[
        "sample_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate OOF sample IDs."
        )


    if oof[
        "canonical_pair"
    ].nunique() != EXPECTED_PAIRS:

        raise RuntimeError(
            "OOF pair coverage mismatch."
        )


    # ========================================================
    # Pooled metrics
    # ========================================================

    pooled = calculate_metrics(
        oof[
            "y_true"
        ].to_numpy(
            dtype=np.float64
        ),

        oof[
            "y_pred"
        ].to_numpy(
            dtype=np.float64
        ),
    )


    # ========================================================
    # Fold summary
    # ========================================================

    summary = {
        "model":
            "B0_MORGAN_EXPRESSION",

        "benchmark":
            "CFGraph-Syn fold-local clipped v1",

        "n_folds":
            N_FOLDS,

        "trainable_parameters":
            int(
                fold_df[
                    "trainable_parameters"
                ].iloc[0]
            ),

        "max_swap_abs_diff":
            float(
                fold_df[
                    "swap_max_abs_diff"
                ].max()
            ),
    }


    for metric in [
        "mse",
        "rmse",
        "mae",
        "pearson",
        "spearman",
    ]:

        summary[
            f"{metric}_mean"
        ] = float(
            fold_df[
                metric
            ].mean()
        )

        summary[
            f"{metric}_std"
        ] = float(
            fold_df[
                metric
            ].std(
                ddof=1
            )
        )


    for metric, value in pooled.items():

        summary[
            f"pooled_{metric}"
        ] = value


    # ========================================================
    # Clipped vs non-clipped diagnostics
    # ========================================================

    clipped_mask = (
        oof[
            "was_clipped"
        ].astype(bool)
        .to_numpy()
    )


    if clipped_mask.any():

        clipped_metrics = (
            calculate_metrics(
                oof.loc[
                    clipped_mask,
                    "y_true"
                ],

                oof.loc[
                    clipped_mask,
                    "y_pred"
                ],
            )
        )

    else:

        clipped_metrics = {
            x:
                np.nan
            for x in [
                "mse",
                "rmse",
                "mae",
                "pearson",
                "spearman",
            ]
        }


    nonclipped_metrics = (
        calculate_metrics(
            oof.loc[
                ~clipped_mask,
                "y_true"
            ],

            oof.loc[
                ~clipped_mask,
                "y_pred"
            ],
        )
    )


    # ========================================================
    # Save
    # ========================================================

    fold_df.to_csv(
        REPORT_DIR /
        "fold_metrics_v1.csv",
        index=False
    )


    oof.to_csv(
        REPORT_DIR /
        "oof_predictions_v1.csv.gz",
        index=False,
        compression="gzip"
    )


    pd.DataFrame(
        [
            summary
        ]
    ).to_csv(
        REPORT_DIR /
        "summary_v1.csv",
        index=False
    )


    diagnostic = {
        "n_oof":
            len(oof),

        "n_clipped_oof":
            int(
                clipped_mask.sum()
            ),

        "n_nonclipped_oof":
            int(
                (
                    ~clipped_mask
                ).sum()
            ),

        "clipped_rmse":
            clipped_metrics[
                "rmse"
            ],

        "clipped_mae":
            clipped_metrics[
                "mae"
            ],

        "nonclipped_rmse":
            nonclipped_metrics[
                "rmse"
            ],

        "nonclipped_mae":
            nonclipped_metrics[
                "mae"
            ],
    }


    with open(
        REPORT_DIR /
        "diagnostic_v1.json",
        "w"
    ) as f:

        json.dump(
            diagnostic,
            f,
            indent=2
        )


    # ========================================================
    # Console summary
    # ========================================================

    print()
    print(
        "=" * 100
    )
    print(
        "B0 5-FOLD SUMMARY"
    )
    print(
        "=" * 100
    )


    print(
        fold_df[
            [
                "fold",
                "rmse",
                "mae",
                "pearson",
                "spearman",
                "best_epoch",
                "best_val_rmse",
                "swap_max_abs_diff",
            ]
        ].to_string(
            index=False
        )
    )


    print()
    print(
        "Mean fold metrics"
    )
    print(
        "-" * 100
    )


    print(
        f"RMSE     : "
        f"{summary['rmse_mean']:.6f} "
        f"± "
        f"{summary['rmse_std']:.6f}"
    )

    print(
        f"MAE      : "
        f"{summary['mae_mean']:.6f} "
        f"± "
        f"{summary['mae_std']:.6f}"
    )

    print(
        f"Pearson  : "
        f"{summary['pearson_mean']:.6f} "
        f"± "
        f"{summary['pearson_std']:.6f}"
    )

    print(
        f"Spearman : "
        f"{summary['spearman_mean']:.6f} "
        f"± "
        f"{summary['spearman_std']:.6f}"
    )


    print()
    print(
        "Pooled OOF metrics"
    )
    print(
        "-" * 100
    )


    print(
        f"MSE      : "
        f"{pooled['mse']:.6f}"
    )

    print(
        f"RMSE     : "
        f"{pooled['rmse']:.6f}"
    )

    print(
        f"MAE      : "
        f"{pooled['mae']:.6f}"
    )

    print(
        f"Pearson  : "
        f"{pooled['pearson']:.6f}"
    )

    print(
        f"Spearman : "
        f"{pooled['spearman']:.6f}"
    )


    print()
    print(
        "Clipping diagnostic"
    )
    print(
        "-" * 100
    )


    print(
        f"clipped samples     : "
        f"{int(clipped_mask.sum())}"
    )

    print(
        f"clipped RMSE        : "
        f"{clipped_metrics['rmse']:.6f}"
    )

    print(
        f"non-clipped RMSE    : "
        f"{nonclipped_metrics['rmse']:.6f}"
    )


    print()
    print(
        "Trainable parameters:",
        summary[
            "trainable_parameters"
        ]
    )

    print(
        "Max A/B swap diff:",
        summary[
            "max_swap_abs_diff"
        ]
    )


    print()
    print(
        "VERDICT: B0_COMPLETE"
    )


    with open(
        REPORT_DIR /
        "verdict_v1.txt",
        "w"
    ) as f:

        f.write(
            "model=B0_MORGAN_EXPRESSION\n"
        )

        f.write(
            f"mean_fold_rmse="
            f"{summary['rmse_mean']:.9f}\n"
        )

        f.write(
            f"pooled_rmse="
            f"{pooled['rmse']:.9f}\n"
        )

        f.write(
            f"pooled_mae="
            f"{pooled['mae']:.9f}\n"
        )

        f.write(
            f"pooled_pearson="
            f"{pooled['pearson']:.9f}\n"
        )

        f.write(
            f"pooled_spearman="
            f"{pooled['spearman']:.9f}\n"
        )

        f.write(
            f"clipped_oof_samples="
            f"{int(clipped_mask.sum())}\n"
        )

        f.write(
            f"clipped_rmse="
            f"{clipped_metrics['rmse']:.9f}\n"
        )

        f.write(
            f"nonclipped_rmse="
            f"{nonclipped_metrics['rmse']:.9f}\n"
        )

        f.write(
            f"max_swap_abs_diff="
            f"{summary['max_swap_abs_diff']:.12g}\n"
        )

        f.write(
            "verdict=B0_COMPLETE\n"
        )


    print()
    print(
        "WROTE:"
    )

    for path in [
        REPORT_DIR /
        "fold_metrics_v1.csv",

        REPORT_DIR /
        "summary_v1.csv",

        REPORT_DIR /
        "oof_predictions_v1.csv.gz",

        REPORT_DIR /
        "diagnostic_v1.json",

        REPORT_DIR /
        "verdict_v1.txt",
    ]:

        print(
            path
        )


if __name__ == "__main__":

    main()
