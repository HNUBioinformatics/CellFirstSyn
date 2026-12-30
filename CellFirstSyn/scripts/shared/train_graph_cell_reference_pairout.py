from pathlib import Path
import os
import json
import math
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from scipy.stats import pearsonr, spearmanr


# ============================================================
# Paths
# ============================================================

ROOT = Path(os.environ.get("CELLFIRSTSYN_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

BENCHMARK_DIR = (
    ROOT /
    "data/processed/cfgraph/fold_local_clipped_v1"
)

GRAPH_DIR = (
    ROOT /
    "data/processed/cfgraph/drug_graph_assets_v1"
)

GRAPH_MANIFEST_FILE = (
    GRAPH_DIR /
    "drug_graph_manifest_v1.csv"
)

GRAPH_SCHEMA_FILE = (
    GRAPH_DIR /
    "graph_schema_v1.json"
)

EXPRESSION_FILE = (
    ROOT /
    "data/processed/mechanism/"
    "cell_expression_39x3384_d2b.npy"
)

CELL_MANIFEST_FILE = (
    ROOT /
    "data/processed/mechanism/"
    "cell_expression_manifest_d2b.csv"
)

B0_REPORT_DIR = (
    ROOT /
    "reports/cfgraph/b0_morgan_expression_v1"
)

REPORT_DIR = (
    ROOT /
    "reports/cfgraph/g0_gine_expression_v1"
)

CHECKPOINT_DIR = (
    ROOT /
    "checkpoints/cfgraph/g0_gine_expression_v1"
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
# Frozen protocol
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

GNN_HIDDEN = 256
GNN_LAYERS = 3

DROPOUT = 0.15
GRAD_CLIP = 5.0


# ============================================================
# Frozen graph feature schema
#
# Atom asset columns:
# 0 atomic_num
# 1 degree
# 2 formal_charge_shifted
# 3 total_h
# 4 hybridization
# 5 aromatic
# 6 in_ring
# 7 chirality
#
# G0 deliberately ignores chirality because it is constant
# over the current 38-drug asset.
#
# Bond asset columns:
# 0 bond_type
# 1 stereo
# 2 conjugated
# 3 in_ring
#
# G0 deliberately ignores stereo because it is constant.
# ============================================================

ATOM_USED_COLUMNS = [
    0,  # atomic number
    1,  # degree
    2,  # formal charge
    3,  # total H
    4,  # hybridization
    5,  # aromatic
    6,  # ring
]

ATOM_CARDINALITIES = [
    119,
    11,
    11,
    9,
    8,
    2,
    2,
]

BOND_USED_COLUMNS = [
    0,  # bond type
    2,  # conjugated
    3,  # ring
]

BOND_CARDINALITIES = [
    5,
    2,
    2,
]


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
# Metrics
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    error = y_true - y_pred

    mse = float(
        np.mean(error ** 2)
    )

    rmse = float(
        np.sqrt(mse)
    )

    mae = float(
        np.mean(
            np.abs(error)
        )
    )

    if (
        np.std(y_true) <= 1e-12
        or
        np.std(y_pred) <= 1e-12
    ):
        pcc = np.nan
        scc = np.nan

    else:
        pcc = float(
            pearsonr(
                y_true,
                y_pred
            ).statistic
        )

        scc = float(
            spearmanr(
                y_true,
                y_pred
            ).statistic
        )

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "pearson": pcc,
        "spearman": scc,
    }


# ============================================================
# Cell-expression alignment
# ============================================================

def norm_cell(x):

    return str(x).strip().upper()


def load_expression(benchmark):

    if not EXPRESSION_FILE.exists():
        raise RuntimeError(
            f"Missing expression matrix: "
            f"{EXPRESSION_FILE}"
        )

    if not CELL_MANIFEST_FILE.exists():
        raise RuntimeError(
            f"Missing cell manifest: "
            f"{CELL_MANIFEST_FILE}"
        )

    expression = np.load(
        EXPRESSION_FILE
    ).astype(
        np.float32
    )

    manifest = pd.read_csv(
        CELL_MANIFEST_FILE
    )

    if expression.shape != (
        EXPECTED_CELLS,
        3384
    ):
        raise RuntimeError(
            f"Unexpected expression shape: "
            f"{expression.shape}"
        )

    required = {
        "expression_row",
        "cell_key",
    }

    if not required.issubset(
        manifest.columns
    ):
        raise RuntimeError(
            "Cell manifest missing required columns."
        )

    if len(manifest) != EXPECTED_CELLS:
        raise RuntimeError(
            "Cell manifest row count mismatch."
        )

    manifest = manifest.copy()

    manifest["expression_row"] = (
        pd.to_numeric(
            manifest["expression_row"],
            errors="raise"
        )
        .astype(int)
    )

    manifest["cell_key"] = (
        manifest["cell_key"]
        .astype(str)
        .map(norm_cell)
    )

    if manifest["expression_row"].duplicated().any():
        raise RuntimeError(
            "Duplicate expression_row."
        )

    if manifest["cell_key"].duplicated().any():
        raise RuntimeError(
            "Duplicate cell_key."
        )

    if set(
        manifest["expression_row"]
    ) != set(range(EXPECTED_CELLS)):
        raise RuntimeError(
            "Expression rows must be exactly 0..38."
        )

    benchmark_cells = sorted(
        norm_cell(x)
        for x in benchmark[
            "cell_key"
        ].unique()
    )

    source_map = {
        row.cell_key:
            int(row.expression_row)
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
        set(source_map)
        -
        set(benchmark_cells)
    )

    if missing or extra:
        raise RuntimeError(
            f"Cell identity mismatch: "
            f"missing={missing}, extra={extra}"
        )

    aligned = np.stack(
        [
            expression[
                source_map[cell]
            ]
            for cell in benchmark_cells
        ],
        axis=0
    ).astype(
        np.float32
    )

    cell_to_row = {
        cell: i
        for i, cell
        in enumerate(
            benchmark_cells
        )
    }

    if not np.isfinite(
        aligned
    ).all():
        raise RuntimeError(
            "Non-finite expression values."
        )

    return (
        aligned,
        cell_to_row
    )


def normalize_expression_fold(
    expression,
    train_df,
    cell_to_row,
):

    train_cells = sorted(
        norm_cell(x)
        for x in train_df[
            "cell_key"
        ].unique()
    )

    train_rows = np.asarray(
        [
            cell_to_row[x]
            for x in train_cells
        ],
        dtype=np.int64
    )

    x_train = expression[
        train_rows
    ]

    mu = x_train.mean(
        axis=0,
        keepdims=True
    )

    sd = x_train.std(
        axis=0,
        ddof=0,
        keepdims=True
    )

    zero_var = (
        sd < 1e-8
    )

    sd_safe = sd.copy()
    sd_safe[zero_var] = 1.0

    normalized = (
        expression - mu
    ) / sd_safe

    normalized = np.nan_to_num(
        normalized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).astype(
        np.float32
    )

    return (
        normalized,
        int(zero_var.sum()),
        len(train_cells)
    )


# ============================================================
# Frozen molecular graph asset loader
#
# All 38 molecular graphs are concatenated into one
# disconnected "mega graph".
#
# This lets the network encode all 38 drugs in one graph
# forward pass. Total size is only 1166 atoms / 2534 edges.
# ============================================================

def load_graph_assets(benchmark):

    if not GRAPH_MANIFEST_FILE.exists():
        raise RuntimeError(
            f"Missing graph manifest: "
            f"{GRAPH_MANIFEST_FILE}"
        )

    if not GRAPH_SCHEMA_FILE.exists():
        raise RuntimeError(
            f"Missing graph schema: "
            f"{GRAPH_SCHEMA_FILE}"
        )

    manifest = pd.read_csv(
        GRAPH_MANIFEST_FILE
    )

    if len(manifest) != EXPECTED_DRUGS:
        raise RuntimeError(
            f"Expected {EXPECTED_DRUGS} graphs, "
            f"found {len(manifest)}"
        )

    if manifest["drug_key"].nunique() != EXPECTED_DRUGS:
        raise RuntimeError(
            "Graph drug identity mismatch."
        )

    manifest = (
        manifest
        .sort_values("graph_id")
        .reset_index(drop=True)
    )

    if manifest["graph_id"].tolist() != list(
        range(EXPECTED_DRUGS)
    ):
        raise RuntimeError(
            "graph_id must be exactly 0..37."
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

    manifest_drugs = (
        manifest["drug_key"]
        .astype(str)
        .tolist()
    )

    if set(benchmark_drugs) != set(manifest_drugs):
        raise RuntimeError(
            "Benchmark/graph drug sets differ."
        )

    drug_to_graph = {
        str(row.drug_key):
            int(row.graph_id)
        for row
        in manifest.itertuples(
            index=False
        )
    }

    node_parts = []
    edge_parts = []
    edge_attr_parts = []
    node_graph_parts = []

    node_offset = 0

    for row in manifest.itertuples(
        index=False
    ):

        graph_file = (
            GRAPH_DIR /
            row.graph_file
        )

        if not graph_file.exists():
            raise RuntimeError(
                f"Missing graph file: "
                f"{graph_file}"
            )

        data = np.load(
            graph_file
        )

        node = (
            data["node_features"][
                :,
                ATOM_USED_COLUMNS
            ]
            .astype(
                np.int64
            )
        )

        edge_index = (
            data["edge_index"]
            .astype(
                np.int64
            )
        )

        edge_attr = (
            data["edge_attr"][
                :,
                BOND_USED_COLUMNS
            ]
            .astype(
                np.int64
            )
        )

        if node.ndim != 2:
            raise RuntimeError(
                f"Invalid node tensor "
                f"for {row.drug_key}"
            )

        if edge_index.shape[0] != 2:
            raise RuntimeError(
                f"Invalid edge_index "
                f"for {row.drug_key}"
            )

        if edge_attr.shape[0] != edge_index.shape[1]:
            raise RuntimeError(
                f"Edge feature count mismatch "
                f"for {row.drug_key}"
            )

        n_nodes = node.shape[0]

        node_parts.append(node)

        node_graph_parts.append(
            np.full(
                n_nodes,
                int(row.graph_id),
                dtype=np.int64
            )
        )

        edge_parts.append(
            edge_index
            +
            node_offset
        )

        edge_attr_parts.append(
            edge_attr
        )

        node_offset += n_nodes

    node_features = np.concatenate(
        node_parts,
        axis=0
    )

    edge_index = np.concatenate(
        edge_parts,
        axis=1
    )

    edge_attr = np.concatenate(
        edge_attr_parts,
        axis=0
    )

    node_graph_id = np.concatenate(
        node_graph_parts,
        axis=0
    )

    if node_features.shape[0] != 1166:
        print(
            "WARNING: expected historical total "
            "1166 atoms, found",
            node_features.shape[0]
        )

    if edge_index.shape[1] != 2534:
        print(
            "WARNING: expected historical total "
            "2534 directed edges, found",
            edge_index.shape[1]
        )

    # Feature range audits.
    for j, cardinality in enumerate(
        ATOM_CARDINALITIES
    ):
        values = node_features[:, j]

        if (
            values.min() < 0
            or
            values.max() >= cardinality
        ):
            raise RuntimeError(
                f"Atom categorical feature "
                f"{j} out of range."
            )

    for j, cardinality in enumerate(
        BOND_CARDINALITIES
    ):
        values = edge_attr[:, j]

        if (
            values.min() < 0
            or
            values.max() >= cardinality
        ):
            raise RuntimeError(
                f"Bond categorical feature "
                f"{j} out of range."
            )

    print()
    print("GRAPH ASSET LOAD PASS")
    print(
        "drugs          :",
        EXPECTED_DRUGS
    )
    print(
        "atoms          :",
        node_features.shape[0]
    )
    print(
        "directed edges :",
        edge_index.shape[1]
    )

    return {
        "node_features":
            node_features,

        "edge_index":
            edge_index,

        "edge_attr":
            edge_attr,

        "node_graph_id":
            node_graph_id,

        "drug_to_graph":
            drug_to_graph,
    }


# ============================================================
# Dataset
# ============================================================

class G0Dataset(Dataset):

    def __init__(
        self,
        df,
        drug_to_graph,
        cell_to_row,
        y_mean,
        y_std,
    ):

        self.drug_a = np.asarray(
            [
                drug_to_graph[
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
                drug_to_graph[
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
                    norm_cell(x)
                ]
                for x in df[
                    "cell_key"
                ]
            ],
            dtype=np.int64
        )

        y = df[
            "clipped_y"
        ].to_numpy(
            dtype=np.float32
        )

        self.y = (
            (
                y - y_mean
            )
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
# Graph modules
# ============================================================

class CategoricalFeatureEncoder(nn.Module):

    def __init__(
        self,
        cardinalities,
        dim,
    ):

        super().__init__()

        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(
                    cardinality,
                    dim
                )
                for cardinality
                in cardinalities
            ]
        )

        self.norm = nn.LayerNorm(
            dim
        )

    def forward(self, x):

        out = None

        for j, embedding in enumerate(
            self.embeddings
        ):

            h = embedding(
                x[:, j]
            )

            out = (
                h
                if out is None
                else
                out + h
            )

        return self.norm(
            out
        )


class GINEMLP(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                dim,
                dim * 2
            ),

            nn.LayerNorm(
                dim * 2
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                dim * 2,
                dim
            ),
        )

    def forward(self, x):
        return self.net(x)


class GINELayer(nn.Module):

    """
    Pure-PyTorch GINE-style message passing:

        m_ji = ReLU(h_j + e_ji)

        agg_i = SUM_j m_ji

        h'_i =
            MLP(
                (1 + eps) * h_i
                +
                agg_i
            )

    We use a learnable eps, followed by residual normalization.

    No torch_geometric / torch_sparse / pyg-lib required.
    """

    def __init__(self, dim):

        super().__init__()

        self.eps = nn.Parameter(
            torch.zeros(1)
        )

        self.mlp = GINEMLP(
            dim
        )

        self.norm = nn.LayerNorm(
            dim
        )

    def forward(
        self,
        h,
        edge_index,
        edge_embedding,
    ):

        src = edge_index[0]
        dst = edge_index[1]

        message = F.relu(
            h[src]
            +
            edge_embedding
        )

        aggregate = torch.zeros_like(
            h
        )

        aggregate.index_add_(
            0,
            dst,
            message
        )

        updated = self.mlp(
            (
                1.0
                +
                self.eps
            )
            *
            h
            +
            aggregate
        )

        # Stable residual GINE block.
        h = self.norm(
            h + updated
        )

        return h


class GINEDrugEncoder(nn.Module):

    def __init__(
        self,
        graph_assets,
    ):

        super().__init__()

        self.register_buffer(
            "node_features",
            torch.tensor(
                graph_assets[
                    "node_features"
                ],
                dtype=torch.long
            )
        )

        self.register_buffer(
            "edge_index",
            torch.tensor(
                graph_assets[
                    "edge_index"
                ],
                dtype=torch.long
            )
        )

        self.register_buffer(
            "edge_attr",
            torch.tensor(
                graph_assets[
                    "edge_attr"
                ],
                dtype=torch.long
            )
        )

        self.register_buffer(
            "node_graph_id",
            torch.tensor(
                graph_assets[
                    "node_graph_id"
                ],
                dtype=torch.long
            )
        )

        self.atom_encoder = (
            CategoricalFeatureEncoder(
                ATOM_CARDINALITIES,
                GNN_HIDDEN,
            )
        )

        self.bond_encoder = (
            CategoricalFeatureEncoder(
                BOND_CARDINALITIES,
                GNN_HIDDEN,
            )
        )

        self.layers = nn.ModuleList(
            [
                GINELayer(
                    GNN_HIDDEN
                )
                for _ in range(
                    GNN_LAYERS
                )
            ]
        )

        # mean + max pooling -> 256
        self.graph_projection = nn.Sequential(

            nn.Linear(
                GNN_HIDDEN * 2,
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

    def graph_pool(self, h):

        n_graphs = EXPECTED_DRUGS

        # ----------------------------------------------------
        # Mean pooling
        # ----------------------------------------------------

        graph_sum = torch.zeros(
            n_graphs,
            h.shape[1],
            device=h.device,
            dtype=h.dtype
        )

        graph_sum.index_add_(
            0,
            self.node_graph_id,
            h
        )

        counts = torch.bincount(
            self.node_graph_id,
            minlength=n_graphs
        ).to(
            dtype=h.dtype
        ).unsqueeze(-1)

        graph_mean = (
            graph_sum
            /
            counts.clamp_min(1.0)
        )

        # ----------------------------------------------------
        # Max pooling
        #
        # Only 38 small graphs / 1166 atoms, so this explicit
        # loop is simple, deterministic, and cheap.
        # ----------------------------------------------------

        graph_max = []

        for graph_id in range(
            n_graphs
        ):

            mask = (
                self.node_graph_id
                ==
                graph_id
            )

            if not torch.any(mask):
                raise RuntimeError(
                    f"Graph {graph_id} "
                    f"has no atoms."
                )

            graph_max.append(
                torch.max(
                    h[mask],
                    dim=0
                ).values
            )

        graph_max = torch.stack(
            graph_max,
            dim=0
        )

        pooled = torch.cat(
            [
                graph_mean,
                graph_max
            ],
            dim=-1
        )

        return self.graph_projection(
            pooled
        )

    def forward(self):

        h = self.atom_encoder(
            self.node_features
        )

        e = self.bond_encoder(
            self.edge_attr
        )

        for layer in self.layers:

            h = layer(
                h,
                self.edge_index,
                e,
            )

        graph_embedding = (
            self.graph_pool(h)
        )

        return graph_embedding


# ============================================================
# Cell encoder
#
# Same architecture as B0.
# ============================================================

class CellEncoder(nn.Module):

    def __init__(self, input_dim):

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

    def forward(self, x):
        return self.net(x)


# ============================================================
# G0 model
#
# Everything downstream of the drug encoder follows B0:
#
# [A+B, |A-B|, A*B]
# -> pair encoder
# -> cell-conditioned modulation
# -> scalar regression
# ============================================================

class G0GINEExpressionModel(nn.Module):

    def __init__(
        self,
        graph_assets,
        expression_matrix,
    ):

        super().__init__()

        self.register_buffer(
            "expression_matrix",
            torch.tensor(
                expression_matrix,
                dtype=torch.float32
            )
        )

        self.drug_encoder = (
            GINEDrugEncoder(
                graph_assets
            )
        )

        self.cell_encoder = (
            CellEncoder(
                input_dim=
                    expression_matrix.shape[1]
            )
        )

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

        self.cell_gate = nn.Sequential(

            nn.Linear(
                CELL_DIM,
                PAIR_DIM
            ),

            nn.Tanh(),
        )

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

    def encode_all_drugs(self):

        return self.drug_encoder()

    def forward(
        self,
        drug_a_idx,
        drug_b_idx,
        cell_idx,
    ):

        # One graph-encoder pass computes embeddings
        # for all 38 drugs.
        drug_embeddings = (
            self.encode_all_drugs()
        )

        h_a = drug_embeddings[
            drug_a_idx
        ]

        h_b = drug_embeddings[
            drug_b_idx
        ]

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

        pred = self.regressor(
            fused
        ).squeeze(-1)

        return pred


# ============================================================
# Utilities
# ============================================================

def count_trainable_parameters(model):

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

    ys = []
    ps = []
    indices = []

    for (
        drug_a,
        drug_b,
        cell,
        y_std_target,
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
            y_std_target
            .numpy()
            *
            y_std
            +
            y_mean
        )

        ys.append(target)
        ps.append(pred)
        indices.append(
            idx.numpy()
        )

    return (
        np.concatenate(ys),
        np.concatenate(ps),
        np.concatenate(indices),
    )


# ============================================================
# Run one fold
# ============================================================

def run_fold(
    fold,
    graph_assets,
    expression,
    cell_to_row,
    device,
):

    fold_seed = (
        SEED + fold
    )

    seed_everything(
        fold_seed
    )

    print()
    print("#" * 100)
    print(
        f"G0 OUTER FOLD {fold}"
    )
    print("#" * 100)

    train_df = pd.read_csv(
        BENCHMARK_DIR /
        f"fold{fold}_train_v1.csv.gz"
    )

    val_df = pd.read_csv(
        BENCHMARK_DIR /
        f"fold{fold}_val_v1.csv.gz"
    )

    test_df = pd.read_csv(
        BENCHMARK_DIR /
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
    # Fold-local expression normalization
    # --------------------------------------------------------

    (
        expression_fold,
        n_zero_var,
        n_train_cells
    ) = normalize_expression_fold(
        expression,
        train_df,
        cell_to_row,
    )

    # --------------------------------------------------------
    # Train-only target standardization
    # --------------------------------------------------------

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
        not math.isfinite(y_mean)
        or
        not math.isfinite(y_std)
        or
        y_std <= 0
    ):
        raise RuntimeError(
            "Invalid target scale."
        )

    drug_to_graph = (
        graph_assets[
            "drug_to_graph"
        ]
    )

    train_set = G0Dataset(
        train_df,
        drug_to_graph,
        cell_to_row,
        y_mean,
        y_std,
    )

    val_set = G0Dataset(
        val_df,
        drug_to_graph,
        cell_to_row,
        y_mean,
        y_std,
    )

    test_set = G0Dataset(
        test_df,
        drug_to_graph,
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
        pin_memory=
            torch.cuda.is_available(),
        generator=generator,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=
            torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=
            torch.cuda.is_available(),
    )

    model = G0GINEExpressionModel(
        graph_assets=
            graph_assets,

        expression_matrix=
            expression_fold,
    ).to(device)

    n_params = (
        count_trainable_parameters(
            model
        )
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

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=
                    GRAD_CLIP
            )

            optimizer.step()

            total_loss += (
                float(loss.item())
                *
                len(y)
            )

            n_seen += len(y)

        train_loss = (
            total_loss
            /
            n_seen
        )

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

        val_metrics = calculate_metrics(
            y_val,
            p_val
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

        if bad_epochs >= PATIENCE:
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
        test_indices
    ) = predict(
        model,
        test_loader,
        device,
        y_mean,
        y_std,
    )

    test_metrics = calculate_metrics(
        y_test,
        p_test
    )

    ordered_test = (
        test_df.iloc[
            test_indices
        ]
        .reset_index(drop=True)
    )

    # ========================================================
    # Exact A/B symmetry audit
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
            iter(test_loader)
        )

        a = a.to(device)
        b = b.to(device)
        c = c.to(device)

        # ----------------------------------------------------
        # Symmetry audit must reuse the SAME graph embeddings.
        #
        # The pure-PyTorch GINE encoder uses GPU index_add_.
        # Running the full graph encoder twice can introduce
        # ~1e-6 numerical differences from floating-point
        # accumulation even though the downstream pair
        # architecture is mathematically exchange-invariant.
        #
        # Therefore encode the 38 drugs exactly once and test
        # A/B exchange only through the pair/cell prediction
        # path.
        # ----------------------------------------------------

        drug_embeddings = model.encode_all_drugs()

        def forward_from_embeddings(
            drug_a_idx,
            drug_b_idx,
            cell_idx,
        ):

            h_a = drug_embeddings[
                drug_a_idx
            ]

            h_b = drug_embeddings[
                drug_b_idx
            ]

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

            pair = model.pair_encoder(
                symmetric
            )

            expression = (
                model.expression_matrix[
                    cell_idx
                ]
            )

            cell = model.cell_encoder(
                expression
            )

            gate = model.cell_gate(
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
                model.regressor(
                    fused
                )
                .squeeze(-1)
            )


        pred_ab = forward_from_embeddings(
            a,
            b,
            c
        )

        pred_ba = forward_from_embeddings(
            b,
            a,
            c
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
            f"A/B symmetry failure: "
            f"{swap_diff}"
        )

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
                "G0 GINE + Expression",

            "gnn_layers":
                GNN_LAYERS,

            "gnn_hidden":
                GNN_HIDDEN,

            "drug_dim":
                DRUG_DIM,

            "graph_assets":
                "drug_graph_assets_v1",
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
            swap_diff,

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
        f"RESULT G0 fold={fold}: "
        f"RMSE={test_metrics['rmse']:.6f} "
        f"MAE={test_metrics['mae']:.6f} "
        f"PCC={test_metrics['pearson']:.6f} "
        f"SCC={test_metrics['spearman']:.6f} "
        f"epoch={best_epoch} "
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

    print("=" * 100)
    print("CFGraph-Syn G0")
    print("=" * 100)

    print(
        "DEVICE:",
        device
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    benchmark = pd.read_csv(
        BENCHMARK_DIR /
        "fold0_all_roles_v1.csv.gz"
    )

    if len(benchmark) != EXPECTED_SAMPLES:
        raise RuntimeError(
            "Benchmark sample count mismatch."
        )

    if benchmark[
        "canonical_pair"
    ].nunique() != EXPECTED_PAIRS:
        raise RuntimeError(
            "Benchmark pair count mismatch."
        )

    graph_assets = load_graph_assets(
        benchmark
    )

    (
        expression,
        cell_to_row
    ) = load_expression(
        benchmark
    )

    print()
    print("G0 CONTRACT")
    print("-" * 100)

    print(
        "benchmark:",
        "CFGraph-Syn fold-local clipped v1"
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
        "drug representation:",
        "3-layer pure-PyTorch GINE-style graph encoder"
    )

    print(
        "Morgan used:",
        False
    )

    print(
        "Graph Transformer used:",
        False
    )

    print(
        "Coarse/Fine used:",
        False
    )

    print(
        "Signed-Magnitude used:",
        False
    )

    print(
        "cell representation:",
        "3384-gene expression"
    )

    print(
        "pair representation:",
        "[A+B, |A-B|, A*B]"
    )

    print(
        "cell conditioning:",
        "same simple modulation as B0"
    )

    print(
        "loss:",
        "MSE"
    )

    print(
        "A/B invariance:",
        "required"
    )

    fold_results = []
    oof_predictions = []

    for fold in range(
        N_FOLDS
    ):

        result, pred = run_fold(
            fold,
            graph_assets,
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
    # OOF audits
    # ========================================================

    if len(oof) != EXPECTED_SAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} "
            f"OOF rows, found {len(oof)}"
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

    pooled = calculate_metrics(
        oof["y_true"],
        oof["y_pred"],
    )

    summary = {
        "model":
            "G0_GINE_EXPRESSION",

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
    # Clipping diagnostic
    # ========================================================

    clipped_mask = (
        oof[
            "was_clipped"
        ]
        .astype(bool)
        .to_numpy()
    )

    clipped_metrics = (
        calculate_metrics(
            oof.loc[
                clipped_mask,
                "y_true"
            ],

            oof.loc[
                clipped_mask,
                "y_pred"
            ]
        )
    )

    nonclipped_metrics = (
        calculate_metrics(
            oof.loc[
                ~clipped_mask,
                "y_true"
            ],

            oof.loc[
                ~clipped_mask,
                "y_pred"
            ]
        )
    )

    # ========================================================
    # Compare directly against frozen B0
    # ========================================================

    comparison = {
        "b0_available": False
    }

    b0_oof_file = (
        B0_REPORT_DIR /
        "oof_predictions_v1.csv.gz"
    )

    b0_fold_file = (
        B0_REPORT_DIR /
        "fold_metrics_v1.csv"
    )

    if (
        b0_oof_file.exists()
        and
        b0_fold_file.exists()
    ):

        b0 = pd.read_csv(
            b0_oof_file
        )

        b0_fold = pd.read_csv(
            b0_fold_file
        )

        merged = oof[
            [
                "sample_id",
                "canonical_pair",
                "y_true",
                "y_pred",
                "outer_fold",
            ]
        ].merge(
            b0[
                [
                    "sample_id",
                    "y_true",
                    "y_pred",
                ]
            ],
            on="sample_id",
            how="inner",
            suffixes=(
                "_g0",
                "_b0"
            ),
            validate="one_to_one"
        )

        if len(merged) != EXPECTED_SAMPLES:
            raise RuntimeError(
                "G0/B0 OOF alignment failed."
            )

        max_target_diff = float(
            np.max(
                np.abs(
                    merged[
                        "y_true_g0"
                    ].to_numpy()
                    -
                    merged[
                        "y_true_b0"
                    ].to_numpy()
                )
            )
        )

        if max_target_diff > 1e-5:
            raise RuntimeError(
                f"G0/B0 target mismatch: "
                f"{max_target_diff}"
            )

        b0_pooled = calculate_metrics(
            merged[
                "y_true_b0"
            ],
            merged[
                "y_pred_b0"
            ],
        )

        g0_pooled_aligned = (
            calculate_metrics(
                merged[
                    "y_true_g0"
                ],
                merged[
                    "y_pred_g0"
                ],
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

        fold_delta_rows = []

        for row in fold_df.itertuples(
            index=False
        ):

            b0_rmse = (
                b0_fold_map[
                    int(row.fold)
                ]
            )

            g0_rmse = float(
                row.rmse
            )

            delta = (
                g0_rmse
                -
                b0_rmse
            )

            if delta < 0:
                fold_wins += 1

            fold_delta_rows.append(
                {
                    "fold":
                        int(row.fold),

                    "b0_rmse":
                        b0_rmse,

                    "g0_rmse":
                        g0_rmse,

                    "g0_minus_b0_rmse":
                        delta,

                    "g0_win":
                        bool(
                            delta < 0
                        ),
                }
            )

        comparison = {
            "b0_available":
                True,

            "b0_pooled_rmse":
                b0_pooled[
                    "rmse"
                ],

            "g0_pooled_rmse":
                g0_pooled_aligned[
                    "rmse"
                ],

            "g0_minus_b0_pooled_rmse":
                (
                    g0_pooled_aligned[
                        "rmse"
                    ]
                    -
                    b0_pooled[
                        "rmse"
                    ]
                ),

            "fold_wins":
                fold_wins,

            "max_target_diff":
                max_target_diff,
        }

        pd.DataFrame(
            fold_delta_rows
        ).to_csv(
            REPORT_DIR /
            "b0_comparison_by_fold_v1.csv",
            index=False
        )

    # ========================================================
    # Save reports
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
        [summary]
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

        "comparison_to_b0":
            comparison,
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
    print("=" * 100)
    print("G0 5-FOLD SUMMARY")
    print("=" * 100)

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
    print("Mean fold metrics")
    print("-" * 100)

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
    print("Pooled OOF metrics")
    print("-" * 100)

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
    print("Clipping diagnostic")
    print("-" * 100)

    print(
        "clipped samples     :",
        int(
            clipped_mask.sum()
        )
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
    print("=" * 100)
    print("G0 vs B0")
    print("=" * 100)

    if comparison[
        "b0_available"
    ]:

        print(
            f"B0 pooled RMSE       : "
            f"{comparison['b0_pooled_rmse']:.6f}"
        )

        print(
            f"G0 pooled RMSE       : "
            f"{comparison['g0_pooled_rmse']:.6f}"
        )

        print(
            f"G0 - B0 RMSE         : "
            f"{comparison['g0_minus_b0_pooled_rmse']:+.6f}"
        )

        print(
            f"G0 fold wins         : "
            f"{comparison['fold_wins']}/5"
        )

    else:

        print(
            "B0 reports not found; "
            "comparison skipped."
        )

    # ========================================================
    # Frozen stage verdict
    # ========================================================

    if comparison[
        "b0_available"
    ]:

        delta = (
            comparison[
                "g0_minus_b0_pooled_rmse"
            ]
        )

        wins = (
            comparison[
                "fold_wins"
            ]
        )

        if (
            delta < 0
            and
            wins >= 3
        ):

            verdict = (
                "G0_SUPPORTED"
            )

        elif (
            comparison[
                "g0_pooled_rmse"
            ]
            <=
            15.0
        ):

            verdict = (
                "G0_COMPETITIVE"
            )

        else:

            verdict = (
                "G0_WEAK_REVIEW_BACKBONE"
            )

    else:

        verdict = (
            "G0_COMPLETE_NO_B0_COMPARISON"
        )

    print()
    print(
        "VERDICT:",
        verdict
    )

    with open(
        REPORT_DIR /
        "verdict_v1.txt",
        "w"
    ) as f:

        f.write(
            "model=G0_GINE_EXPRESSION\n"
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

        if comparison[
            "b0_available"
        ]:

            f.write(
                f"b0_pooled_rmse="
                f"{comparison['b0_pooled_rmse']:.9f}\n"
            )

            f.write(
                f"g0_minus_b0_rmse="
                f"{comparison['g0_minus_b0_pooled_rmse']:.9f}\n"
            )

            f.write(
                f"g0_fold_wins="
                f"{comparison['fold_wins']}/5\n"
            )

        f.write(
            f"verdict="
            f"{verdict}\n"
        )

    print()
    print("WROTE:")

    for p in [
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

        print(p)


if __name__ == "__main__":

    main()
