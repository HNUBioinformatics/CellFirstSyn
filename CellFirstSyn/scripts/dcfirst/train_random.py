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
    ROOT /
    "scripts/shared/train_morgan_cell_reference_pairout.py"
)

G0_SCRIPT = (
    ROOT /
    "scripts/shared/train_graph_cell_reference_pairout.py"
)

BENCHMARK_DIR = (
    ROOT /
    "data/processed/cfgraph/fold_local_clipped_random_v1"
)

B0_REPORT_DIR = (
    ROOT /
    "reports/cfgraph/b0_morgan_expression_random_v1"
)

FULL_REPORT_DIR = (
    ROOT /
    "reports/cfgraph/full_cfgraph_random_v0"
)

REPORT_DIR = (
    ROOT /
    "reports/cfgraph/dcfirst_morgan_expression_random_v1"
)

CHECKPOINT_DIR = (
    ROOT /
    "checkpoints/cfgraph/dcfirst_morgan_expression_random_v1"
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
# Import validated utilities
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


b0 = load_module(
    "cfgraph_b0",
    B0_SCRIPT
)

g0 = load_module(
    "cfgraph_g0",
    G0_SCRIPT
)


# ============================================================
# Frozen training protocol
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

DROPOUT = 0.15
GRAD_CLIP = 5.0

DRUG_DIM = 256
CELL_DIM = 256
PAIR_DIM = 256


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

class DCFirstDataset(Dataset):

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
                    g0.norm_cell(x)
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
            /
            y_std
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
# Model
# ============================================================

class DCFirstMorganExpression(nn.Module):

    """
    Drug-Cell First Interaction model.

    Core principle
    --------------

    Stage 1:
        Drug A + Cell -> Drug A under Cell
        Drug B + Cell -> Drug B under Cell

    The two Drug-Cell conditioners share ALL parameters.

    Stage 2:
        Symmetric interaction between the two
        cell-conditioned drug states.

    A parallel unconditioned Drug-Drug route is preserved
    as a stable coarse structural path.

    Exchange invariance:
        f(A,B,C) == f(B,A,C)
    """

    def __init__(
        self,
        morgan_matrix,
        expression_matrix,
    ):

        super().__init__()


        # ====================================================
        # Frozen feature tables
        # ====================================================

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


        # ====================================================
        # Same base drug encoder as B0
        # ====================================================

        self.drug_encoder = (
            b0.DrugEncoder(
                input_dim=
                    morgan_matrix.shape[1],

                hidden_dim=512,

                output_dim=DRUG_DIM,
            )
        )


        # ====================================================
        # Same expression encoder family as B0/G0
        # ====================================================

        self.cell_encoder = (
            g0.CellEncoder(
                input_dim=
                    expression_matrix.shape[1]
            )
        )


        # ====================================================
        # Shared Drug-Cell conditioner
        #
        # Inputs:
        #   D
        #   C
        #   D*C
        #   |D-C|
        #
        # Outputs:
        #   gamma
        #   beta
        #
        # A and B use the SAME network.
        # ====================================================

        self.dc_conditioner = nn.Sequential(

            nn.Linear(
                DRUG_DIM * 4,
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
                DRUG_DIM * 2
            ),
        )


        # ====================================================
        # Residual normalization after FiLM
        # ====================================================

        self.dc_norm = nn.LayerNorm(
            DRUG_DIM
        )


        # ====================================================
        # Coarse Drug-Drug path
        #
        # [A+B, |A-B|, A*B]
        # ====================================================

        self.coarse_pair_encoder = nn.Sequential(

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


        # ====================================================
        # Cell-conditioned Drug-Drug path
        #
        # [ZA+ZB, |ZA-ZB|, ZA*ZB]
        # ====================================================

        self.conditioned_pair_encoder = nn.Sequential(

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


        # ====================================================
        # Synergy fusion
        #
        # coarse pair
        # conditioned pair
        # cell
        # pair agreement/difference
        #
        # Still fully symmetric in A/B.
        # ====================================================

        fusion_dim = (
            PAIR_DIM
            +
            PAIR_DIM
            +
            CELL_DIM
            +
            PAIR_DIM
            +
            PAIR_DIM
        )


        self.fusion = nn.Sequential(

            nn.Linear(
                fusion_dim,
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
        )


        self.output_head = nn.Linear(
            128,
            1
        )


    # ========================================================
    # Encode fixed input tables
    # ========================================================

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


    # ========================================================
    # Shared Drug-Cell conditioning
    # ========================================================

    def condition_drug(
        self,
        drug,
        cell,
    ):

        dc_input = torch.cat(
            [
                drug,
                cell,
                drug * cell,
                torch.abs(
                    drug - cell
                ),
            ],
            dim=-1
        )


        film = self.dc_conditioner(
            dc_input
        )


        gamma, beta = torch.chunk(
            film,
            chunks=2,
            dim=-1
        )


        # Bounded FiLM modulation.
        #
        # Residual drug information is preserved.
        gamma = torch.tanh(
            gamma
        )

        beta = torch.tanh(
            beta
        )


        conditioned = (
            drug
            *
            (
                1.0
                +
                gamma
            )
            +
            beta
        )


        conditioned = self.dc_norm(
            conditioned
        )


        return (
            conditioned,
            gamma,
            beta
        )


    # ========================================================
    # Forward from encoded representations
    # ========================================================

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
        # 1. Unconditioned coarse D-D representation
        # ====================================================

        coarse_raw = torch.cat(
            [
                drug_a
                +
                drug_b,

                torch.abs(
                    drug_a
                    -
                    drug_b
                ),

                drug_a
                *
                drug_b,
            ],
            dim=-1
        )


        coarse_pair = self.coarse_pair_encoder(
            coarse_raw
        )


        # ====================================================
        # 2. Drug-Cell FIRST
        # ====================================================

        (
            drug_a_c,
            gamma_a,
            beta_a,
        ) = self.condition_drug(
            drug_a,
            cell
        )


        (
            drug_b_c,
            gamma_b,
            beta_b,
        ) = self.condition_drug(
            drug_b,
            cell
        )


        # ====================================================
        # 3. Symmetric interaction AFTER cell conditioning
        # ====================================================

        conditioned_raw = torch.cat(
            [
                drug_a_c
                +
                drug_b_c,

                torch.abs(
                    drug_a_c
                    -
                    drug_b_c
                ),

                drug_a_c
                *
                drug_b_c,
            ],
            dim=-1
        )


        conditioned_pair = (
            self.conditioned_pair_encoder(
                conditioned_raw
            )
        )


        # ====================================================
        # 4. Coarse + Cell-conditioned pair interaction
        # ====================================================

        pair_product = (
            coarse_pair
            *
            conditioned_pair
        )


        pair_difference = torch.abs(
            coarse_pair
            -
            conditioned_pair
        )


        fusion_input = torch.cat(
            [
                coarse_pair,
                conditioned_pair,
                cell,
                pair_product,
                pair_difference,
            ],
            dim=-1
        )


        hidden = self.fusion(
            fusion_input
        )


        pred = (
            self.output_head(
                hidden
            )
            .squeeze(-1)
        )


        if return_hidden:

            mean_gamma = (
                (
                    torch.abs(
                        gamma_a
                    ).mean(
                        dim=-1
                    )
                    +
                    torch.abs(
                        gamma_b
                    ).mean(
                        dim=-1
                    )
                )
                /
                2.0
            )


            mean_beta = (
                (
                    torch.abs(
                        beta_a
                    ).mean(
                        dim=-1
                    )
                    +
                    torch.abs(
                        beta_b
                    ).mean(
                        dim=-1
                    )
                )
                /
                2.0
            )


            return (
                pred,
                coarse_pair,
                conditioned_pair,
                mean_gamma,
                mean_beta,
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

    coarse_norms = []
    conditioned_norms = []

    gamma_abs = []
    beta_abs = []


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
                coarse_pair,
                conditioned_pair,
                mean_gamma,
                mean_beta,
            ) = model(
                drug_a,
                drug_b,
                cell,
                return_hidden=True,
            )


            coarse_norms.append(
                torch.linalg.vector_norm(
                    coarse_pair,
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


            gamma_abs.append(
                mean_gamma
                .cpu()
                .numpy()
            )


            beta_abs.append(
                mean_beta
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


        ys.append(
            target
        )

        preds.append(
            pred
        )

        indices.append(
            idx.numpy()
        )


    base = (
        np.concatenate(
            ys
        ),

        np.concatenate(
            preds
        ),

        np.concatenate(
            indices
        ),
    )


    if collect_hidden:

        return (
            *base,

            np.concatenate(
                coarse_norms
            ),

            np.concatenate(
                conditioned_norms
            ),

            np.concatenate(
                gamma_abs
            ),

            np.concatenate(
                beta_abs
            ),
        )


    return base


# ============================================================
# Run one fold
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
        f"DCFirst Morgan + Expression RANDOM FOLD {fold}"
    )

    print(
        "#" * 110
    )


    # ========================================================
    # Frozen Random benchmark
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
    # Random split leakage audit
    #
    # Pair overlap is allowed.
    # Sample overlap is forbidden.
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
        f"Train-test pair overlap: "
        f"{pair_overlap} "
        f"(EXPECTED for Random split)"
    )


    # ========================================================
    # Fold-local expression preprocessing
    # ========================================================

    (
        expression_fold,
        n_zero_var,
        n_train_cells
    ) = g0.normalize_expression_fold(
        expression,
        train_df,
        cell_to_row,
    )


    # ========================================================
    # Train-only target normalization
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
            f"Fold {fold}: invalid target scaling."
        )


    # ========================================================
    # Dataset / loader
    # ========================================================

    train_set = DCFirstDataset(
        train_df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    )


    val_set = DCFirstDataset(
        val_df,
        drug_to_row,
        cell_to_row,
        y_mean,
        y_std,
    )


    test_set = DCFirstDataset(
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

    model = DCFirstMorganExpression(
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
    # Training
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
                    f"fold={fold}, epoch={epoch}"
                )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=
                    GRAD_CLIP
            )


            optimizer.step()


            batch_n = len(y)

            total_loss += (
                float(
                    loss.item()
                )
                *
                batch_n
            )

            n_seen += (
                batch_n
            )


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
            g0.calculate_metrics(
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

            break


    if best_state is None:

        raise RuntimeError(
            f"Fold {fold}: no checkpoint."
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
        coarse_norm,
        conditioned_norm,
        gamma_abs,
        beta_abs,
    ) = predict(
        model,
        test_loader,
        device,
        y_mean,
        y_std,
        collect_hidden=True,
    )


    metrics = (
        g0.calculate_metrics(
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
    # Exact drug-swap audit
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
            f"Fold {fold}: symmetry failure "
            f"{swap_diff}"
        )


    # ========================================================
    # OOF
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

            "coarse_pair_l2_norm":
                coarse_norm,

            "conditioned_pair_l2_norm":
                conditioned_norm,

            "mean_abs_gamma":
                gamma_abs,

            "mean_abs_beta":
                beta_abs,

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

            "model":
                "DCFIRST_MORGAN_EXPRESSION_RANDOM_V1",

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

        fold_dir /
        "model.pt"
    )


    result = {
        "fold":
            fold,

        "rmse":
            metrics[
                "rmse"
            ],

        "mae":
            metrics[
                "mae"
            ],

        "pearson":
            metrics[
                "pearson"
            ],

        "spearman":
            metrics[
                "spearman"
            ],

        "best_epoch":
            best_epoch,

        "best_val_rmse":
            best_val_rmse,

        "mean_coarse_pair_norm":
            float(
                np.mean(
                    coarse_norm
                )
            ),

        "mean_conditioned_pair_norm":
            float(
                np.mean(
                    conditioned_norm
                )
            ),

        "mean_abs_gamma":
            float(
                np.mean(
                    gamma_abs
                )
            ),

        "mean_abs_beta":
            float(
                np.mean(
                    beta_abs
                )
            ),

        "train_test_pair_overlap":
            pair_overlap,

        "trainable_parameters":
            n_params,

        "swap_max_abs_diff":
            swap_diff,
    }


    print()
    print(
        f"RESULT DCFIRST fold={fold}: "
        f"RMSE={metrics['rmse']:.6f} "
        f"MAE={metrics['mae']:.6f} "
        f"PCC={metrics['pearson']:.6f} "
        f"SCC={metrics['spearman']:.6f} "
        f"epoch={best_epoch} "
        f"|gamma|={np.mean(gamma_abs):.4f} "
        f"|beta|={np.mean(beta_abs):.4f} "
        f"swap={swap_diff:.2e}"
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
        "DCFirst Morgan + Expression RANDOM v1"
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
            "Pair count mismatch."
        )


    # ========================================================
    # Morgan
    # ========================================================

    (
        morgan,
        drug_to_row,
        drug_key_column,
    ) = b0.load_morgan(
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
            "Drug count mismatch."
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
    ) = g0.load_expression(
        benchmark
    )


    # ========================================================
    # Experiment contract
    # ========================================================

    probe = DCFirstMorganExpression(
        morgan,
        expression,
    )


    n_params = count_parameters(
        probe
    )


    del probe


    print()
    print(
        "DCFIRST CONTRACT"
    )

    print(
        "-" * 110
    )

    print(
        "Benchmark:",
        "Random 5-fold clipped v1"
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
        "Interaction order:",
        "Drug-Cell FIRST -> symmetric Drug-Drug"
    )

    print(
        "Coarse pair residual path:",
        True
    )

    print(
        "Graph:",
        False
    )

    print(
        "GDSC2:",
        False
    )

    print(
        "Multi-omics:",
        False
    )

    print(
        "Loss:",
        "MSE"
    )

    print(
        "Trainable parameters:",
        n_params
    )

    print(
        "A/B invariance:",
        "required"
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
            "OOF count mismatch."
        )


    if oof[
        "sample_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate OOF sample IDs."
        )


    pooled = (
        g0.calculate_metrics(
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
        g0.calculate_metrics(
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
        g0.calculate_metrics(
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
    # B0 comparison
    # ========================================================

    b0_oof = pd.read_csv(
        B0_REPORT_DIR /
        "oof_predictions_v1.csv.gz"
    )


    b0_fold = pd.read_csv(
        B0_REPORT_DIR /
        "fold_metrics_v1.csv"
    )


    merged = oof[
        [
            "sample_id",
            "y_true",
            "y_pred",
        ]
    ].merge(
        b0_oof[
            [
                "sample_id",
                "y_true",
                "y_pred",
            ]
        ],

        on="sample_id",
        validate="one_to_one",

        suffixes=(
            "_dcfirst",
            "_b0"
        )
    )


    if len(
        merged
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "B0 alignment failure."
        )


    target_diff = float(
        np.max(
            np.abs(
                merged[
                    "y_true_dcfirst"
                ].to_numpy()
                -
                merged[
                    "y_true_b0"
                ].to_numpy()
            )
        )
    )


    if target_diff > 1e-5:

        raise RuntimeError(
            f"Target mismatch: "
            f"{target_diff}"
        )


    b0_metrics = (
        g0.calculate_metrics(
            merged[
                "y_true_b0"
            ],

            merged[
                "y_pred_b0"
            ]
        )
    )


    b0_fold_map = {
        int(row.fold):
            float(row.rmse)

        for row
        in b0_fold.itertuples(
            index=False
        )
    }


    fold_wins = 0
    comparison_rows = []


    for row in fold_df.itertuples(
        index=False
    ):

        baseline = (
            b0_fold_map[
                int(row.fold)
            ]
        )


        delta = (
            float(row.rmse)
            -
            baseline
        )


        win = (
            delta < 0
        )


        fold_wins += int(
            win
        )


        comparison_rows.append(
            {
                "fold":
                    int(
                        row.fold
                    ),

                "b0_rmse":
                    baseline,

                "dcfirst_rmse":
                    float(
                        row.rmse
                    ),

                "dcfirst_minus_b0":
                    delta,

                "dcfirst_win":
                    win,
            }
        )


    b0_rmse = float(
        b0_metrics[
            "rmse"
        ]
    )


    dc_rmse = float(
        pooled[
            "rmse"
        ]
    )


    delta_b0 = (
        dc_rmse
        -
        b0_rmse
    )


    relative_gain = (
        (
            b0_rmse
            -
            dc_rmse
        )
        /
        b0_rmse
        *
        100.0
    )


    # ========================================================
    # Optional current champion comparison
    # ========================================================

    full_rmse = None
    delta_full = None


    full_oof_file = (
        FULL_REPORT_DIR /
        "oof_predictions_v0.csv.gz"
    )


    if full_oof_file.exists():

        full_oof = pd.read_csv(
            full_oof_file
        )


        mm = oof[
            [
                "sample_id",
                "y_true",
                "y_pred",
            ]
        ].merge(
            full_oof[
                [
                    "sample_id",
                    "y_true",
                    "y_pred",
                ]
            ],

            on="sample_id",
            validate="one_to_one",

            suffixes=(
                "_dc",
                "_full"
            )
        )


        full_metrics = (
            g0.calculate_metrics(
                mm[
                    "y_true_full"
                ],

                mm[
                    "y_pred_full"
                ]
            )
        )


        full_rmse = float(
            full_metrics[
                "rmse"
            ]
        )


        delta_full = (
            dc_rmse
            -
            full_rmse
        )


    # ========================================================
    # Verdict
    # ========================================================

    if (
        dc_rmse < 12.30
        and
        fold_wins >= 4
    ):

        verdict = (
            "DCFIRST_STRONGLY_SUPPORTED"
        )

    elif (
        delta_b0 <= -0.15
        and
        fold_wins >= 4
    ):

        verdict = (
            "DCFIRST_SUPPORTED"
        )

    elif (
        delta_b0 < 0
        and
        fold_wins >= 3
    ):

        verdict = (
            "DCFIRST_DIRECTIONAL_GAIN"
        )

    elif delta_b0 < 0:

        verdict = (
            "DCFIRST_WEAK_GAIN"
        )

    else:

        verdict = (
            "DCFIRST_NOT_SUPPORTED"
        )


    # ========================================================
    # Summary
    # ========================================================

    summary = {
        "model":
            "DCFIRST_MORGAN_EXPRESSION_RANDOM_V1",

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
            dc_rmse,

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

        "b0_rmse":
            b0_rmse,

        "dcfirst_minus_b0":
            delta_b0,

        "relative_gain_vs_b0_percent":
            relative_gain,

        "fold_wins_vs_b0":
            fold_wins,

        "full_cfgraph_rmse":
            full_rmse,

        "dcfirst_minus_full":
            delta_full,

        "clipped_rmse":
            clipped_metrics[
                "rmse"
            ],

        "nonclipped_rmse":
            nonclipped_metrics[
                "rmse"
            ],

        "mean_coarse_pair_norm":
            float(
                oof[
                    "coarse_pair_l2_norm"
                ].mean()
            ),

        "mean_conditioned_pair_norm":
            float(
                oof[
                    "conditioned_pair_l2_norm"
                ].mean()
            ),

        "mean_abs_gamma":
            float(
                oof[
                    "mean_abs_gamma"
                ].mean()
            ),

        "mean_abs_beta":
            float(
                oof[
                    "mean_abs_beta"
                ].mean()
            ),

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

        "verdict":
            verdict,
    }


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
        comparison_rows
    ).to_csv(
        REPORT_DIR /
        "b0_comparison_by_fold_v1.csv",
        index=False
    )


    with open(
        REPORT_DIR /
        "summary_v1.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )


    with open(
        REPORT_DIR /
        "verdict_v1.txt",
        "w"
    ) as f:

        for key, value in summary.items():

            f.write(
                f"{key}={value}\n"
            )


    # ========================================================
    # Console
    # ========================================================

    print()
    print(
        "=" * 110
    )

    print(
        "DCFirst Morgan + Expression RANDOM v1 SUMMARY"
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
                "mean_coarse_pair_norm",
                "mean_conditioned_pair_norm",
                "mean_abs_gamma",
                "mean_abs_beta",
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
        "Drug-Cell conditioning"
    )

    print(
        "-" * 110
    )

    print(
        f"Mean coarse pair norm     : "
        f"{summary['mean_coarse_pair_norm']:.6f}"
    )

    print(
        f"Mean conditioned pair norm: "
        f"{summary['mean_conditioned_pair_norm']:.6f}"
    )

    print(
        f"Mean |gamma|              : "
        f"{summary['mean_abs_gamma']:.6f}"
    )

    print(
        f"Mean |beta|               : "
        f"{summary['mean_abs_beta']:.6f}"
    )


    print()
    print(
        "Benchmark comparison"
    )

    print(
        "-" * 110
    )

    print(
        f"B0 RMSE             : "
        f"{b0_rmse:.6f}"
    )

    print(
        f"DCFirst RMSE        : "
        f"{dc_rmse:.6f}"
    )

    print(
        f"DCFirst - B0        : "
        f"{delta_b0:+.6f}"
    )

    print(
        f"Relative gain       : "
        f"{relative_gain:.3f}%"
    )

    print(
        f"Fold wins vs B0     : "
        f"{fold_wins}/5"
    )


    if full_rmse is not None:

        print(
            f"Full-CFGraph RMSE   : "
            f"{full_rmse:.6f}"
        )

        print(
            f"DCFirst - Full      : "
            f"{delta_full:+.6f}"
        )


    print(
        f"Clipped RMSE        : "
        f"{clipped_metrics['rmse']:.6f}"
    )

    print(
        f"Non-clipped RMSE    : "
        f"{nonclipped_metrics['rmse']:.6f}"
    )

    print(
        f"Max A/B swap diff   : "
        f"{summary['max_swap_abs_diff']:.3e}"
    )


    print()
    print(
        "VERDICT:",
        verdict
    )


if __name__ == "__main__":

    main()
