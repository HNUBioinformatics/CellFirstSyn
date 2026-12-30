from pathlib import Path
import os
import importlib.util
import json
import math
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader


# ============================================================
# Paths
# ============================================================

ROOT = Path(os.environ.get("CELLFIRSTSYN_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

B0_SCRIPT = (
    ROOT
    / "scripts/shared/train_morgan_cell_reference_pairout.py"
)

G0_SCRIPT = (
    ROOT
    / "scripts/shared/train_graph_cell_reference_pairout.py"
)

BENCHMARK_DIR = (
    ROOT
    / "data/processed/cfgraph/fold_local_clipped_random_v1"
)

REPORT_DIR = (
    ROOT
    / "reports/cfgraph/b0_morgan_expression_random_v1"
)

CHECKPOINT_DIR = (
    ROOT
    / "checkpoints/cfgraph/b0_morgan_expression_random_v1"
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
# Import validated data utilities
# ============================================================

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


b0_utils = load_module(
    "b0_pairout_utils",
    B0_SCRIPT
)

g0_utils = load_module(
    "g0_pairout_utils",
    G0_SCRIPT
)


# ============================================================
# Frozen protocol
# ============================================================

SEED = 2024
N_FOLDS = 5

EXPECTED_SAMPLES = 22737
EXPECTED_PAIRS = 583
EXPECTED_DRUGS = 38
EXPECTED_CELLS = 39

EXPECTED_PARAMETERS = 6460161

BATCH_SIZE = 512
MAX_EPOCHS = 500
PATIENCE = 40

LR = 1e-3
WEIGHT_DECAY = 1e-4

DROPOUT = 0.15
GRAD_CLIP = 5.0

DRUG_DIM = 256
CELL_DIM = 256


# ============================================================
# Reproducibility
# ============================================================

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
                drug_to_row[str(x)]
                for x in df["drug_a_key"]
            ],
            dtype=np.int64
        )

        self.drug_b = np.asarray(
            [
                drug_to_row[str(x)]
                for x in df["drug_b_key"]
            ],
            dtype=np.int64
        )

        self.cell = np.asarray(
            [
                cell_to_row[
                    g0_utils.norm_cell(x)
                ]
                for x in df["cell_key"]
            ],
            dtype=np.int64
        )

        y = df[
            "clipped_y"
        ].to_numpy(
            dtype=np.float32
        )

        self.y = (
            (y - y_mean)
            / y_std
        ).astype(
            np.float32
        )


    def __len__(self):

        return len(self.y)


    def __getitem__(self, idx):

        return (
            torch.tensor(
                self.drug_a[idx],
                dtype=torch.long
            ),

            torch.tensor(
                self.drug_b[idx],
                dtype=torch.long
            ),

            torch.tensor(
                self.cell[idx],
                dtype=torch.long
            ),

            torch.tensor(
                self.y[idx],
                dtype=torch.float32
            ),

            idx,
        )


# ============================================================
# Exact frozen B0 architecture
# ============================================================

class DrugEncoder(nn.Module):

    def __init__(
        self,
        input_dim
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                input_dim,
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
        )


    def forward(self, x):

        return self.net(x)


class CellEncoder(nn.Module):

    def __init__(
        self,
        input_dim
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
                256
            ),

            nn.LayerNorm(
                256
            ),

            nn.GELU(),
        )


    def forward(self, x):

        return self.net(x)


class B0MorganExpression(nn.Module):

    """
    Frozen B0 architecture.

    Drug:
        Morgan2048 -> 512 -> 256

    Cell:
        Expression3384 -> 1024 -> 512 -> 256

    Symmetric pair:
        [A+B, |A-B|, A*B]
        -> 512 -> 256

    Cell gate:
        tanh(Wc C)

    Conditioned pair:
        P * (1 + gate)

    Regression:
        [P, C, conditioned_P]
        -> 512 -> 256 -> 128 -> 1

    Exact exchange invariance:
        f(A,B,C) == f(B,A,C)
    """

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
            morgan_matrix.shape[1]
        )


        self.cell_encoder = CellEncoder(
            expression_matrix.shape[1]
        )


        # ====================================================
        # Symmetric drug-pair encoder
        # ====================================================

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
                256
            ),

            nn.LayerNorm(
                256
            ),

            nn.GELU(),
        )


        # ====================================================
        # Cell-conditioned pair gate
        # ====================================================

        self.cell_gate = nn.Linear(
            CELL_DIM,
            256
        )


        # ====================================================
        # Regression head
        # ====================================================

        self.regressor = nn.Sequential(

            nn.Linear(
                256 + 256 + 256,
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


    def encode_inputs(self):

        drug_all = self.drug_encoder(
            self.morgan_matrix
        )

        cell_all = self.cell_encoder(
            self.expression_matrix
        )

        return (
            drug_all,
            cell_all
        )


    def forward_from_encoded(
        self,
        drug_all,
        cell_all,
        drug_a_idx,
        drug_b_idx,
        cell_idx,
        return_hidden=False,
    ):

        drug_a = drug_all[
            drug_a_idx
        ]

        drug_b = drug_all[
            drug_b_idx
        ]

        cell = cell_all[
            cell_idx
        ]


        # ====================================================
        # Exact symmetric pair representation
        # ====================================================

        pair_raw = torch.cat(
            [
                drug_a + drug_b,

                torch.abs(
                    drug_a - drug_b
                ),

                drug_a * drug_b,
            ],
            dim=-1
        )


        pair = self.pair_encoder(
            pair_raw
        )


        # ====================================================
        # Cell gate
        # ====================================================

        gate = torch.tanh(
            self.cell_gate(
                cell
            )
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


        fusion = torch.cat(
            [
                pair,
                cell,
                conditioned_pair,
            ],
            dim=-1
        )


        pred = (
            self.regressor(
                fusion
            )
            .squeeze(-1)
        )


        if return_hidden:

            return (
                pred,
                pair,
                gate,
                conditioned_pair,
            )

        return pred


    def forward(
        self,
        drug_a_idx,
        drug_b_idx,
        cell_idx,
        return_hidden=False,
    ):

        (
            drug_all,
            cell_all
        ) = self.encode_inputs()


        return self.forward_from_encoded(
            drug_all,
            cell_all,
            drug_a_idx,
            drug_b_idx,
            cell_idx,
            return_hidden=
                return_hidden,
        )


# ============================================================
# Utilities
# ============================================================

def count_parameters(model):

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
    collect_hidden=False,
):

    model.eval()

    ys = []
    preds = []
    indices = []

    pair_norms = []
    gate_abs_means = []
    conditioned_norms = []


    for (
        drug_a,
        drug_b,
        cell,
        y,
        idx
    ) in loader:

        drug_a = drug_a.to(
            device,
            non_blocking=True
        )

        drug_b = drug_b.to(
            device,
            non_blocking=True
        )

        cell = cell.to(
            device,
            non_blocking=True
        )


        if collect_hidden:

            (
                pred_std,
                pair,
                gate,
                conditioned_pair,
            ) = model(
                drug_a,
                drug_b,
                cell,
                return_hidden=True,
            )


            pair_norms.append(
                torch.linalg.vector_norm(
                    pair,
                    dim=-1
                )
                .cpu()
                .numpy()
            )


            gate_abs_means.append(
                torch.abs(
                    gate
                )
                .mean(
                    dim=-1
                )
                .cpu()
                .numpy()
            )


            conditioned_norms.append(
                torch.linalg.vector_norm(
                    conditioned_pair,
                    dim=-1
                )
                .cpu()
                .numpy()
            )


        else:

            pred_std = model(
                drug_a,
                drug_b,
                cell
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
            y
            .numpy()
            *
            y_std
            +
            y_mean
        )


        ys.append(target)
        preds.append(pred)
        indices.append(
            idx.numpy()
        )


    base = (
        np.concatenate(ys),
        np.concatenate(preds),
        np.concatenate(indices),
    )


    if collect_hidden:

        return (
            *base,

            np.concatenate(
                pair_norms
            ),

            np.concatenate(
                gate_abs_means
            ),

            np.concatenate(
                conditioned_norms
            ),
        )


    return base


# ============================================================
# One fold
# ============================================================

def run_fold(
    fold,
    morgan,
    drug_to_row,
    expression,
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
        "#" * 110
    )

    print(
        f"B0 Morgan + Expression RANDOM FOLD {fold}"
    )

    print(
        "#" * 110
    )


    # ========================================================
    # Load frozen random benchmark
    # ========================================================

    train_df = pd.read_csv(
        BENCHMARK_DIR
        /
        f"fold{fold}_train_v1.csv.gz"
    )

    val_df = pd.read_csv(
        BENCHMARK_DIR
        /
        f"fold{fold}_val_v1.csv.gz"
    )

    test_df = pd.read_csv(
        BENCHMARK_DIR
        /
        f"fold{fold}_test_v1.csv.gz"
    )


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


    # ========================================================
    # Sample-level leakage audit
    #
    # Pair overlap is intentionally allowed in Random split.
    # ========================================================

    train_ids = set(
        train_df[
            "sample_id"
        ].astype(str)
    )

    val_ids = set(
        val_df[
            "sample_id"
        ].astype(str)
    )

    test_ids = set(
        test_df[
            "sample_id"
        ].astype(str)
    )


    if train_ids & val_ids:

        raise RuntimeError(
            f"Fold {fold}: train/val sample leakage."
        )


    if train_ids & test_ids:

        raise RuntimeError(
            f"Fold {fold}: train/test sample leakage."
        )


    if val_ids & test_ids:

        raise RuntimeError(
            f"Fold {fold}: val/test sample leakage."
        )


    train_pairs = set(
        train_df[
            "canonical_pair"
        ].astype(str)
    )

    test_pairs = set(
        test_df[
            "canonical_pair"
        ].astype(str)
    )


    pair_overlap = len(
        train_pairs
        &
        test_pairs
    )


    print(
        "Train-test pair overlap:",
        pair_overlap,
        "(EXPECTED for Random split)"
    )


    # ========================================================
    # Fold-local expression normalization
    #
    # Fit using train-cell rows only.
    # ========================================================

    (
        expression_fold,
        n_zero_var,
        n_train_cells
    ) = g0_utils.normalize_expression_fold(
        expression,
        train_df,
        cell_to_row,
    )


    # ========================================================
    # Train-only target standardization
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
            f"Fold {fold}: invalid target normalization."
        )


    print(
        f"Target train mean/std: "
        f"{y_mean:.6f} / "
        f"{y_std:.6f}"
    )


    # ========================================================
    # Datasets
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


    generator = torch.Generator()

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
        generator=
            generator,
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

    model = B0MorganExpression(
        morgan_matrix=
            morgan,

        expression_matrix=
            expression_fold,
    ).to(
        device
    )


    n_params = count_parameters(
        model
    )


    print(
        "Trainable parameters:",
        n_params
    )


    # Critical architecture identity audit.
    if n_params != EXPECTED_PARAMETERS:

        raise RuntimeError(
            f"B0 architecture mismatch: "
            f"expected {EXPECTED_PARAMETERS}, "
            f"found {n_params}"
        )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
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
    # Train
    # ========================================================

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        total_loss = 0.0
        n_seen = 0


        for (
            drug_a,
            drug_b,
            cell,
            y,
            _
        ) in train_loader:

            drug_a = drug_a.to(
                device,
                non_blocking=True
            )

            drug_b = drug_b.to(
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
                drug_a,
                drug_b,
                cell
            )


            loss = criterion(
                pred,
                y
            )


            if not torch.isfinite(
                loss
            ):

                raise RuntimeError(
                    f"Non-finite loss: "
                    f"fold={fold}, "
                    f"epoch={epoch}"
                )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=
                    GRAD_CLIP
            )


            optimizer.step()


            n_batch = len(y)

            total_loss += (
                float(
                    loss.item()
                )
                *
                n_batch
            )

            n_seen += n_batch


        train_loss = (
            total_loss
            /
            n_seen
        )


        # ====================================================
        # Validation
        # ====================================================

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
            g0_utils.calculate_metrics(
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
            best_val_rmse
            -
            1e-6
        ):

            best_val_rmse = val_rmse
            best_epoch = epoch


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
            epoch % 10 == 0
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


        if bad_epochs >= PATIENCE:

            print(
                f"Early stop: "
                f"fold={fold}, "
                f"epoch={epoch}, "
                f"best_epoch={best_epoch}"
            )

            break


    if best_state is None:

        raise RuntimeError(
            f"Fold {fold}: no checkpoint selected."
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
        pair_norm,
        gate_abs_mean,
        conditioned_norm,
    ) = predict(
        model,
        test_loader,
        device,
        y_mean,
        y_std,
        collect_hidden=True,
    )


    test_metrics = (
        g0_utils.calculate_metrics(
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
    # Exact A/B symmetry audit
    #
    # Encode tables once so the comparison isolates
    # mathematical exchange invariance.
    # ========================================================

    model.eval()


    with torch.no_grad():

        (
            a,
            b,
            c,
            _,
            _
        ) = next(
            iter(
                test_loader
            )
        )


        a = a.to(device)
        b = b.to(device)
        c = c.to(device)


        (
            drug_all,
            cell_all
        ) = model.encode_inputs()


        pred_ab = (
            model.forward_from_encoded(
                drug_all,
                cell_all,
                a,
                b,
                c,
            )
        )


        pred_ba = (
            model.forward_from_encoded(
                drug_all,
                cell_all,
                b,
                a,
                c,
            )
        )


        swap_diff = float(
            torch.max(
                torch.abs(
                    pred_ab
                    -
                    pred_ba
                )
            ).item()
        )


    if swap_diff > 1e-6:

        raise RuntimeError(
            f"Fold {fold}: "
            f"A/B symmetry failure "
            f"{swap_diff}"
        )


    # ========================================================
    # Predictions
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

            "pair_l2_norm":
                pair_norm,

            "gate_abs_mean":
                gate_abs_mean,

            "conditioned_pair_l2_norm":
                conditioned_norm,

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
    # Checkpoint
    # ========================================================

    fold_dir = (
        CHECKPOINT_DIR
        /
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

            "model":
                "B0_MORGAN_EXPRESSION_RANDOM_V1",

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

            "trainable_parameters":
                n_params,

            "expression_zero_variance_features":
                n_zero_var,

            "n_train_cells":
                n_train_cells,
        },

        fold_dir
        /
        "model.pt"
    )


    result = {
        "fold":
            fold,

        "best_epoch":
            best_epoch,

        "best_val_rmse":
            best_val_rmse,

        "rmse":
            test_metrics[
                "rmse"
            ],

        "mae":
            test_metrics[
                "mae"
            ],

        "pearson":
            test_metrics[
                "pearson"
            ],

        "spearman":
            test_metrics[
                "spearman"
            ],

        "mean_pair_norm":
            float(
                np.mean(
                    pair_norm
                )
            ),

        "mean_gate_abs":
            float(
                np.mean(
                    gate_abs_mean
                )
            ),

        "mean_conditioned_pair_norm":
            float(
                np.mean(
                    conditioned_norm
                )
            ),

        "trainable_parameters":
            n_params,

        "train_test_pair_overlap":
            pair_overlap,

        "swap_max_abs_diff":
            swap_diff,

        "n_test_clipped":
            int(
                ordered_test[
                    "was_clipped"
                ].sum()
            ),
    }


    print()
    print(
        f"RESULT RANDOM B0 fold={fold}: "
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
        f"pair_overlap="
        f"{pair_overlap} "
        f"swap="
        f"{swap_diff:.2e}"
    )


    return (
        result,
        pred_df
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
        "=" * 110
    )

    print(
        "B0 Morgan + Expression RANDOM v1"
    )

    print(
        "=" * 110
    )


    print(
        "DEVICE:",
        device
    )


    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )


    # ========================================================
    # Benchmark
    # ========================================================

    benchmark = pd.read_csv(
        BENCHMARK_DIR
        /
        "fold0_all_roles_v1.csv.gz"
    )


    if len(
        benchmark
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "Random benchmark sample count mismatch."
        )


    if benchmark[
        "canonical_pair"
    ].nunique() != EXPECTED_PAIRS:

        raise RuntimeError(
            "Random benchmark pair count mismatch."
        )


    if benchmark[
        "cell_key"
    ].nunique() != EXPECTED_CELLS:

        raise RuntimeError(
            "Random benchmark cell count mismatch."
        )


    # ========================================================
    # Morgan
    # ========================================================

    (
        morgan,
        drug_to_row,
        drug_key_column,
    ) = b0_utils.load_morgan(
        benchmark
    )


    benchmark_drugs = (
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
            "Random benchmark drug count mismatch."
        )


    missing_drugs = sorted(
        benchmark_drugs
        -
        set(
            drug_to_row
        )
    )


    if missing_drugs:

        raise RuntimeError(
            f"Morgan missing drugs: "
            f"{missing_drugs}"
        )


    # ========================================================
    # Expression
    # ========================================================

    (
        expression,
        cell_to_row
    ) = g0_utils.load_expression(
        benchmark
    )


    # ========================================================
    # Architecture identity pre-audit
    # ========================================================

    probe = B0MorganExpression(
        morgan_matrix=morgan,
        expression_matrix=expression,
    )


    probe_params = count_parameters(
        probe
    )


    del probe


    print()
    print(
        "RANDOM B0 CONTRACT"
    )

    print(
        "-" * 110
    )

    print(
        "Benchmark:",
        "fold-local clipped RANDOM v1"
    )

    print(
        "Split:",
        "sample-level Random 5-fold"
    )

    print(
        "Samples:",
        EXPECTED_SAMPLES
    )

    print(
        "Pairs:",
        EXPECTED_PAIRS
    )

    print(
        "Drugs:",
        EXPECTED_DRUGS
    )

    print(
        "Cells:",
        EXPECTED_CELLS
    )

    print(
        "Drug representation:",
        "Morgan radius2 2048"
    )

    print(
        "Cell representation:",
        "Expression 3384"
    )

    print(
        "Trainable parameters:",
        probe_params
    )

    print(
        "Expected original B0 parameters:",
        EXPECTED_PARAMETERS
    )

    print(
        "Loss:",
        "MSE"
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print(
        "Learning rate:",
        LR
    )

    print(
        "Weight decay:",
        WEIGHT_DECAY
    )

    print(
        "Max epochs:",
        MAX_EPOCHS
    )

    print(
        "Patience:",
        PATIENCE
    )

    print(
        "A/B invariance:",
        "required"
    )


    if probe_params != EXPECTED_PARAMETERS:

        raise RuntimeError(
            f"Architecture identity audit FAILED: "
            f"{probe_params} != "
            f"{EXPECTED_PARAMETERS}"
        )


    print()
    print(
        "ARCHITECTURE IDENTITY AUDIT: PASS"
    )


    # ========================================================
    # Five folds
    # ========================================================

    fold_results = []
    oof_predictions = []


    for fold in range(
        N_FOLDS
    ):

        result, pred = run_fold(
            fold,
            morgan,
            drug_to_row,
            expression,
            cell_to_row,
            device,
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
    # OOF audit
    # ========================================================

    if len(
        oof
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"OOF count mismatch: "
            f"{len(oof)}"
        )


    if oof[
        "sample_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate OOF sample IDs."
        )


    pooled = (
        g0_utils.calculate_metrics(
            oof[
                "y_true"
            ],
            oof[
                "y_pred"
            ]
        )
    )


    # ========================================================
    # Clipping diagnostics
    # ========================================================

    clipped_mask = (
        oof[
            "was_clipped"
        ]
        .astype(bool)
        .to_numpy()
    )


    clipped_metrics = (
        g0_utils.calculate_metrics(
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


    nonclipped_metrics = (
        g0_utils.calculate_metrics(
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
    # Summary
    # ========================================================

    summary = {
        "model":
            "B0_MORGAN_EXPRESSION_RANDOM_V1",

        "split":
            "random_sample_5fold",

        "mean_fold_rmse":
            float(
                fold_df[
                    "rmse"
                ].mean()
            ),

        "std_fold_rmse":
            float(
                fold_df[
                    "rmse"
                ].std(
                    ddof=1
                )
            ),

        "pooled_rmse":
            pooled[
                "rmse"
            ],

        "pooled_mae":
            pooled[
                "mae"
            ],

        "pooled_pearson":
            pooled[
                "pearson"
            ],

        "pooled_spearman":
            pooled[
                "spearman"
            ],

        "clipped_rmse":
            clipped_metrics[
                "rmse"
            ],

        "nonclipped_rmse":
            nonclipped_metrics[
                "rmse"
            ],

        "mean_pair_norm":
            float(
                oof[
                    "pair_l2_norm"
                ].mean()
            ),

        "mean_gate_abs":
            float(
                oof[
                    "gate_abs_mean"
                ].mean()
            ),

        "mean_conditioned_pair_norm":
            float(
                oof[
                    "conditioned_pair_l2_norm"
                ].mean()
            ),

        "trainable_parameters":
            EXPECTED_PARAMETERS,

        "max_swap_abs_diff":
            float(
                fold_df[
                    "swap_max_abs_diff"
                ].max()
            ),

        "oof_samples":
            int(
                len(oof)
            ),

        "verdict":
            "RANDOM_B0_FROZEN",
    }


    # ========================================================
    # Save
    # ========================================================

    fold_df.to_csv(
        REPORT_DIR
        /
        "fold_metrics_v1.csv",
        index=False
    )


    oof.to_csv(
        REPORT_DIR
        /
        "oof_predictions_v1.csv.gz",
        index=False,
        compression="gzip"
    )


    with open(
        REPORT_DIR
        /
        "summary_v1.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )


    with open(
        REPORT_DIR
        /
        "verdict_v1.txt",
        "w"
    ) as f:

        f.write(
            "model=B0_MORGAN_EXPRESSION_RANDOM_V1\n"
        )

        f.write(
            "split=random_sample_5fold\n"
        )

        f.write(
            f"mean_fold_rmse="
            f"{summary['mean_fold_rmse']:.9f}\n"
        )

        f.write(
            f"std_fold_rmse="
            f"{summary['std_fold_rmse']:.9f}\n"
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
            f"clipped_rmse="
            f"{clipped_metrics['rmse']:.9f}\n"
        )

        f.write(
            f"nonclipped_rmse="
            f"{nonclipped_metrics['rmse']:.9f}\n"
        )

        f.write(
            f"trainable_parameters="
            f"{EXPECTED_PARAMETERS}\n"
        )

        f.write(
            f"max_swap_abs_diff="
            f"{summary['max_swap_abs_diff']:.12g}\n"
        )

        f.write(
            f"oof_samples="
            f"{len(oof)}\n"
        )

        f.write(
            "verdict=RANDOM_B0_FROZEN\n"
        )


    # ========================================================
    # Console summary
    # ========================================================

    print()
    print(
        "=" * 110
    )

    print(
        "B0 Morgan + Expression RANDOM v1 SUMMARY"
    )

    print(
        "=" * 110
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
                "train_test_pair_overlap",
                "swap_max_abs_diff",
            ]
        ].to_string(
            index=False
        )
    )


    print()
    print(
        "Pooled OOF"
    )

    print(
        "-" * 110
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
        "Diagnostics"
    )

    print(
        "-" * 110
    )

    print(
        f"Clipped RMSE       : "
        f"{clipped_metrics['rmse']:.6f}"
    )

    print(
        f"Non-clipped RMSE   : "
        f"{nonclipped_metrics['rmse']:.6f}"
    )

    print(
        f"Mean pair norm     : "
        f"{summary['mean_pair_norm']:.6f}"
    )

    print(
        f"Mean |cell gate|   : "
        f"{summary['mean_gate_abs']:.6f}"
    )

    print(
        f"Mean conditioned norm: "
        f"{summary['mean_conditioned_pair_norm']:.6f}"
    )

    print(
        f"Parameters         : "
        f"{EXPECTED_PARAMETERS}"
    )

    print(
        f"Max A/B swap diff  : "
        f"{summary['max_swap_abs_diff']:.3e}"
    )

    print(
        f"OOF coverage       : "
        f"{len(oof)}/{EXPECTED_SAMPLES}"
    )


    print()
    print(
        "VERDICT: RANDOM_B0_FROZEN"
    )


if __name__ == "__main__":

    main()
