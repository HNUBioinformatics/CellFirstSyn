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
import torch.nn.functional as F

from torch.utils.data import DataLoader


# ============================================================
# Project paths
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

GRAPH_DIR = (
    ROOT /
    "data/processed/cfgraph/drug_graph_assets_v1"
)

GRAPH_MANIFEST = (
    GRAPH_DIR /
    "drug_graph_manifest_v1.csv"
)

B0_REPORT_DIR = (
    ROOT /
    "reports/cfgraph/b0_morgan_expression_random_v1"
)

G0_REPORT_DIR = (
    ROOT /
    "reports/cfgraph/g0_gine_expression_v1"
)

REPORT_DIR = (
    ROOT /
    "reports/cfgraph/full_cfgraph_random_v0"
)

CHECKPOINT_DIR = (
    ROOT /
    "checkpoints/cfgraph/full_cfgraph_random_v0"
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
# Import frozen B0/G0 implementations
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

DROPOUT = 0.15
GRAD_CLIP = 5.0


# ============================================================
# Model dimensions
# ============================================================

DIM = 256

GINE_LAYERS = 3

GRAPH_TRANSFORMER_LAYERS = 2
GRAPH_TRANSFORMER_HEADS = 4

CROSS_ATTENTION_HEADS = 4

COARSE_PAIR_DIM = 256
FINE_PAIR_DIM = 256

FUSION_HIDDEN = 128

# Distance buckets:
#
# 0..7 = exact graph distance
# 8    = distance >= 8
# 9    = disconnected components
N_DISTANCE_BUCKETS = 10

DISCONNECTED_BUCKET = 9
LONG_DISTANCE_BUCKET = 8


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
# Build padding + shortest-path assets
# ============================================================

def load_graph_extras(
    graph_assets,
):

    manifest = (
        pd.read_csv(
            GRAPH_MANIFEST
        )
        .sort_values(
            "graph_id"
        )
        .reset_index(
            drop=True
        )
    )

    if len(manifest) != EXPECTED_DRUGS:
        raise RuntimeError(
            "Graph manifest count mismatch."
        )

    node_counts = (
        manifest[
            "num_atoms"
        ]
        .astype(int)
        .to_numpy()
    )

    max_atoms = int(
        node_counts.max()
    )

    padded_index = np.full(
        (
            EXPECTED_DRUGS,
            max_atoms
        ),
        -1,
        dtype=np.int64
    )

    valid_mask = np.zeros(
        (
            EXPECTED_DRUGS,
            max_atoms
        ),
        dtype=bool
    )

    distance_bucket = np.full(
        (
            EXPECTED_DRUGS,
            max_atoms,
            max_atoms
        ),
        DISCONNECTED_BUCKET,
        dtype=np.int64
    )

    offset = 0

    for row in manifest.itertuples(
        index=False
    ):

        graph_id = int(
            row.graph_id
        )

        graph_file = (
            GRAPH_DIR /
            row.graph_file
        )

        data = np.load(
            graph_file
        )

        n = int(
            data[
                "node_features"
            ].shape[0]
        )

        if n != int(
            row.num_atoms
        ):
            raise RuntimeError(
                f"Atom-count mismatch for "
                f"{row.drug_key}"
            )

        padded_index[
            graph_id,
            :n
        ] = np.arange(
            offset,
            offset + n,
            dtype=np.int64
        )

        valid_mask[
            graph_id,
            :n
        ] = True

        sp = data[
            "sp_dist"
        ].astype(
            np.int64
        )

        if sp.shape != (
            n,
            n
        ):
            raise RuntimeError(
                f"Shortest-path shape mismatch "
                f"for {row.drug_key}"
            )

        bucket = np.where(
            sp < 0,
            DISCONNECTED_BUCKET,
            np.minimum(
                sp,
                LONG_DISTANCE_BUCKET
            )
        ).astype(
            np.int64
        )

        distance_bucket[
            graph_id,
            :n,
            :n
        ] = bucket

        offset += n

    expected_nodes = int(
        graph_assets[
            "node_features"
        ].shape[0]
    )

    if offset != expected_nodes:
        raise RuntimeError(
            f"Padded graph offset mismatch: "
            f"{offset} vs {expected_nodes}"
        )

    # Check ordering against G0 concatenated graph ids.
    for graph_id in range(
        EXPECTED_DRUGS
    ):

        idx = padded_index[
            graph_id
        ]

        idx = idx[
            idx >= 0
        ]

        actual = (
            graph_assets[
                "node_graph_id"
            ][
                idx
            ]
        )

        if not np.all(
            actual
            ==
            graph_id
        ):
            raise RuntimeError(
                f"Graph padding/order mismatch "
                f"at graph {graph_id}"
            )

    print()
    print(
        "GRAPH EXTRA ASSET PASS"
    )

    print(
        "max atoms:",
        max_atoms
    )

    print(
        "distance buckets:",
        N_DISTANCE_BUCKETS
    )

    return {
        "padded_index":
            padded_index,

        "valid_mask":
            valid_mask,

        "distance_bucket":
            distance_bucket,

        "max_atoms":
            max_atoms,
    }


# ============================================================
# Align Morgan rows exactly to graph_id
# ============================================================

def align_morgan_to_graph(
    benchmark,
    graph_assets,
):

    (
        morgan,
        morgan_map,
        drug_key_column,
    ) = b0.load_morgan(
        benchmark
    )

    graph_map = (
        graph_assets[
            "drug_to_graph"
        ]
    )

    aligned = np.zeros(
        (
            EXPECTED_DRUGS,
            morgan.shape[1]
        ),
        dtype=np.float32
    )

    for drug, graph_id in graph_map.items():

        if drug not in morgan_map:
            raise RuntimeError(
                f"Morgan missing graph drug: "
                f"{drug}"
            )

        aligned[
            int(graph_id)
        ] = morgan[
            morgan_map[
                drug
            ]
        ]

    if not np.isfinite(
        aligned
    ).all():
        raise RuntimeError(
            "Non-finite Morgan matrix."
        )

    print()
    print(
        "MORGAN/GRAPH ALIGNMENT PASS"
    )

    print(
        "Morgan shape:",
        aligned.shape
    )

    print(
        "Drug key source:",
        drug_key_column
    )

    return aligned


# ============================================================
# Graph Transformer
# ============================================================

class GraphTransformerLayer(nn.Module):

    def __init__(
        self,
        dim=DIM,
        num_heads=GRAPH_TRANSFORMER_HEADS,
    ):

        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                "dim must be divisible "
                "by num_heads"
            )

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = (
            dim // num_heads
        )

        self.scale = (
            self.head_dim
            ** -0.5
        )

        self.norm1 = nn.LayerNorm(
            dim
        )

        self.qkv = nn.Linear(
            dim,
            dim * 3
        )

        self.distance_bias = nn.Embedding(
            N_DISTANCE_BUCKETS,
            num_heads
        )

        self.attn_dropout = nn.Dropout(
            DROPOUT
        )

        self.out_proj = nn.Linear(
            dim,
            dim
        )

        self.out_dropout = nn.Dropout(
            DROPOUT
        )

        self.norm2 = nn.LayerNorm(
            dim
        )

        self.ffn = nn.Sequential(

            nn.Linear(
                dim,
                dim * 4
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                dim * 4,
                dim
            ),

            nn.Dropout(
                DROPOUT
            ),
        )


    def forward(
        self,
        x,
        valid_mask,
        distance_bucket,
    ):

        # x:
        # [G, L, D]

        g, l, d = x.shape

        residual = x

        h = self.norm1(
            x
        )

        qkv = self.qkv(
            h
        )

        qkv = qkv.view(
            g,
            l,
            3,
            self.num_heads,
            self.head_dim
        )

        q = qkv[
            :,
            :,
            0
        ].permute(
            0,
            2,
            1,
            3
        )

        k = qkv[
            :,
            :,
            1
        ].permute(
            0,
            2,
            1,
            3
        )

        v = qkv[
            :,
            :,
            2
        ].permute(
            0,
            2,
            1,
            3
        )

        scores = torch.matmul(
            q,
            k.transpose(
                -2,
                -1
            )
        ) * self.scale

        bias = self.distance_bias(
            distance_bucket
        )

        # [G,L,L,H]
        # ->
        # [G,H,L,L]

        bias = bias.permute(
            0,
            3,
            1,
            2
        )

        scores = (
            scores
            +
            bias
        )

        key_valid = valid_mask[
            :,
            None,
            None,
            :
        ]

        scores = scores.masked_fill(
            ~key_valid,
            -1e4
        )

        attention = torch.softmax(
            scores,
            dim=-1
        )

        attention = self.attn_dropout(
            attention
        )

        out = torch.matmul(
            attention,
            v
        )

        out = out.permute(
            0,
            2,
            1,
            3
        ).contiguous()

        out = out.view(
            g,
            l,
            d
        )

        out = self.out_proj(
            out
        )

        out = self.out_dropout(
            out
        )

        x = (
            residual
            +
            out
        )

        x = (
            x
            *
            valid_mask.unsqueeze(-1)
        )

        x = (
            x
            +
            self.ffn(
                self.norm2(
                    x
                )
            )
        )

        x = (
            x
            *
            valid_mask.unsqueeze(-1)
        )

        return x


# ============================================================
# Fine molecular graph encoder
#
# GINE ×3
# +
# Jumping Knowledge aggregation
# +
# Graph Transformer ×2
# ============================================================

class FineGraphEncoder(nn.Module):

    def __init__(
        self,
        graph_assets,
        graph_extras,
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
            "padded_index",
            torch.tensor(
                graph_extras[
                    "padded_index"
                ],
                dtype=torch.long
            )
        )

        self.register_buffer(
            "valid_mask",
            torch.tensor(
                graph_extras[
                    "valid_mask"
                ],
                dtype=torch.bool
            )
        )

        self.register_buffer(
            "distance_bucket",
            torch.tensor(
                graph_extras[
                    "distance_bucket"
                ],
                dtype=torch.long
            )
        )

        self.atom_encoder = (
            g0.CategoricalFeatureEncoder(
                g0.ATOM_CARDINALITIES,
                DIM,
            )
        )

        self.bond_encoder = (
            g0.CategoricalFeatureEncoder(
                g0.BOND_CARDINALITIES,
                DIM,
            )
        )

        self.gine_layers = nn.ModuleList(
            [
                g0.GINELayer(
                    DIM
                )
                for _ in range(
                    GINE_LAYERS
                )
            ]
        )

        # h0 + h1 + h2 + h3
        self.jk_projection = nn.Sequential(

            nn.Linear(
                DIM * (
                    GINE_LAYERS
                    +
                    1
                ),
                DIM
            ),

            nn.LayerNorm(
                DIM
            ),

            nn.GELU(),
        )

        self.graph_transformer = nn.ModuleList(
            [
                GraphTransformerLayer(
                    dim=DIM,
                    num_heads=
                        GRAPH_TRANSFORMER_HEADS
                )
                for _ in range(
                    GRAPH_TRANSFORMER_LAYERS
                )
            ]
        )


    def forward(self):

        h = self.atom_encoder(
            self.node_features
        )

        edge_embedding = (
            self.bond_encoder(
                self.edge_attr
            )
        )

        states = [
            h
        ]

        for layer in self.gine_layers:

            h = layer(
                h,
                self.edge_index,
                edge_embedding,
            )

            states.append(
                h
            )

        h = torch.cat(
            states,
            dim=-1
        )

        h = self.jk_projection(
            h
        )

        # ----------------------------------------------------
        # Flattened nodes -> padded 38-graph tensor
        # ----------------------------------------------------

        index = self.padded_index.clamp_min(
            0
        )

        padded = h[
            index
        ]

        padded = (
            padded
            *
            self.valid_mask.unsqueeze(-1)
        )

        for layer in self.graph_transformer:

            padded = layer(
                padded,
                self.valid_mask,
                self.distance_bucket,
            )

        return (
            padded,
            self.valid_mask
        )


# ============================================================
# Attention pooling
# ============================================================

class MaskedAttentionPool(nn.Module):

    def __init__(
        self,
        dim=DIM,
    ):

        super().__init__()

        self.score = nn.Sequential(

            nn.Linear(
                dim,
                dim
            ),

            nn.Tanh(),

            nn.Linear(
                dim,
                1
            )
        )


    def forward(
        self,
        tokens,
        mask,
    ):

        score = self.score(
            tokens
        ).squeeze(-1)

        score = score.masked_fill(
            ~mask,
            -1e4
        )

        weight = torch.softmax(
            score,
            dim=-1
        )

        pooled = torch.sum(
            tokens
            *
            weight.unsqueeze(-1),
            dim=1
        )

        return pooled


# ============================================================
# Full CFGraph v0
# ============================================================

class FullCFGraphV0(nn.Module):

    def __init__(
        self,
        morgan_matrix,
        expression_matrix,
        graph_assets,
        graph_extras,
    ):

        super().__init__()

        # ----------------------------------------------------
        # Frozen input matrices
        # ----------------------------------------------------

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
        # COARSE BRANCH
        #
        # Morgan retains the strong B0-like global prior.
        # ====================================================

        self.coarse_drug_encoder = (
            b0.DrugEncoder(
                input_dim=
                    morgan_matrix.shape[1],
                hidden_dim=512,
                output_dim=DIM,
            )
        )

        self.coarse_pair_encoder = nn.Sequential(

            nn.Linear(
                DIM * 3,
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
                COARSE_PAIR_DIM
            ),

            nn.LayerNorm(
                COARSE_PAIR_DIM
            ),

            nn.GELU(),
        )


        # ====================================================
        # CELL ENCODER
        #
        # Same shape as B0/G0.
        # ====================================================

        self.cell_encoder = (
            g0.CellEncoder(
                input_dim=
                    expression_matrix.shape[1]
            )
        )

        self.coarse_cell_gate = nn.Sequential(

            nn.Linear(
                DIM,
                COARSE_PAIR_DIM
            ),

            nn.Tanh(),
        )


        # ====================================================
        # FINE GRAPH BRANCH
        # ====================================================

        self.fine_graph_encoder = (
            FineGraphEncoder(
                graph_assets,
                graph_extras,
            )
        )


        # ----------------------------------------------------
        # Cell-conditioned FiLM
        #
        # Zero initialization = identity modulation initially.
        # ----------------------------------------------------

        self.cell_gamma = nn.Linear(
            DIM,
            DIM
        )

        self.cell_beta = nn.Linear(
            DIM,
            DIM
        )

        nn.init.zeros_(
            self.cell_gamma.weight
        )

        nn.init.zeros_(
            self.cell_gamma.bias
        )

        nn.init.zeros_(
            self.cell_beta.weight
        )

        nn.init.zeros_(
            self.cell_beta.bias
        )


        # ----------------------------------------------------
        # Shared bidirectional cross-graph attention
        # ----------------------------------------------------

        self.cross_attention = (
            nn.MultiheadAttention(
                embed_dim=DIM,
                num_heads=
                    CROSS_ATTENTION_HEADS,
                dropout=DROPOUT,
                batch_first=True,
            )
        )

        self.cross_norm = nn.LayerNorm(
            DIM
        )

        self.fine_pool = (
            MaskedAttentionPool(
                DIM
            )
        )

        self.fine_pair_encoder = nn.Sequential(

            nn.Linear(
                DIM * 3,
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
                FINE_PAIR_DIM
            ),

            nn.LayerNorm(
                FINE_PAIR_DIM
            ),

            nn.GELU(),
        )


        # ====================================================
        # COARSE TRUNK
        #
        # This intentionally mirrors the B0 regression trunk:
        #
        # [pair, cell, conditioned_pair]
        # 768 -> 512 -> 256 -> 128
        # ====================================================

        self.coarse_trunk = nn.Sequential(

            nn.Linear(
                COARSE_PAIR_DIM
                +
                DIM
                +
                COARSE_PAIR_DIM,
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
                FUSION_HIDDEN
            ),

            nn.LayerNorm(
                FUSION_HIDDEN
            ),

            nn.GELU(),
        )


        # ====================================================
        # FINE TRUNK
        # ====================================================

        self.fine_trunk = nn.Sequential(

            nn.Linear(
                FINE_PAIR_DIM
                +
                DIM,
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
                FUSION_HIDDEN
            ),

            nn.LayerNorm(
                FUSION_HIDDEN
            ),

            nn.GELU(),
        )


        # ====================================================
        # Cell-conditioned coarse/fine gated residual fusion
        #
        # Gate starts near 0.047:
        #
        # sigmoid(-3) ≈ 0.047
        #
        # Therefore training begins close to the stable
        # coarse/Morgan pathway and lets fine graph evidence
        # enter only when useful.
        # ====================================================

        self.fusion_gate = nn.Linear(
            FUSION_HIDDEN
            +
            FUSION_HIDDEN
            +
            DIM,
            FUSION_HIDDEN
        )

        nn.init.zeros_(
            self.fusion_gate.weight
        )

        nn.init.constant_(
            self.fusion_gate.bias,
            -3.0
        )


        # ====================================================
        # Scalar regression head
        #
        # Signed-Magnitude is intentionally NOT used in v0.
        # ====================================================

        self.output_head = nn.Linear(
            FUSION_HIDDEN,
            1
        )


    # ========================================================
    # Encode all 38 drugs once
    # ========================================================

    def encode_drug_views(self):

        coarse = (
            self.coarse_drug_encoder(
                self.morgan_matrix
            )
        )

        (
            fine_tokens,
            fine_mask
        ) = self.fine_graph_encoder()

        return (
            coarse,
            fine_tokens,
            fine_mask
        )


    # ========================================================
    # Prediction using precomputed drug representations
    # ========================================================

    def forward_from_encoded(
        self,
        coarse_all,
        fine_all,
        fine_mask_all,
        drug_a_idx,
        drug_b_idx,
        cell_idx,
        return_gate=False,
    ):

        # ----------------------------------------------------
        # Cell representation
        # ----------------------------------------------------

        expression = (
            self.expression_matrix[
                cell_idx
            ]
        )

        cell = self.cell_encoder(
            expression
        )


        # ====================================================
        # COARSE
        # ====================================================

        coarse_a = coarse_all[
            drug_a_idx
        ]

        coarse_b = coarse_all[
            drug_b_idx
        ]

        coarse_pair = torch.cat(
            [
                coarse_a
                +
                coarse_b,

                torch.abs(
                    coarse_a
                    -
                    coarse_b
                ),

                coarse_a
                *
                coarse_b,
            ],
            dim=-1
        )

        coarse_pair = (
            self.coarse_pair_encoder(
                coarse_pair
            )
        )

        coarse_gate = (
            self.coarse_cell_gate(
                cell
            )
        )

        conditioned_coarse = (
            coarse_pair
            *
            (
                1.0
                +
                coarse_gate
            )
        )

        coarse_input = torch.cat(
            [
                coarse_pair,
                cell,
                conditioned_coarse,
            ],
            dim=-1
        )

        coarse_hidden = (
            self.coarse_trunk(
                coarse_input
            )
        )


        # ====================================================
        # FINE
        # ====================================================

        fine_a = fine_all[
            drug_a_idx
        ]

        fine_b = fine_all[
            drug_b_idx
        ]

        mask_a = fine_mask_all[
            drug_a_idx
        ]

        mask_b = fine_mask_all[
            drug_b_idx
        ]


        # ----------------------------------------------------
        # Cell-conditioned FiLM
        # ----------------------------------------------------

        gamma = (
            0.5
            *
            torch.tanh(
                self.cell_gamma(
                    cell
                )
            )
        )

        beta = (
            0.1
            *
            torch.tanh(
                self.cell_beta(
                    cell
                )
            )
        )

        mod_a = (
            fine_a
            *
            (
                1.0
                +
                gamma.unsqueeze(1)
            )
            +
            beta.unsqueeze(1)
        )

        mod_b = (
            fine_b
            *
            (
                1.0
                +
                gamma.unsqueeze(1)
            )
            +
            beta.unsqueeze(1)
        )

        mod_a = (
            mod_a
            *
            mask_a.unsqueeze(-1)
        )

        mod_b = (
            mod_b
            *
            mask_b.unsqueeze(-1)
        )


        # ----------------------------------------------------
        # A <- B
        # ----------------------------------------------------

        cross_a, _ = (
            self.cross_attention(
                query=mod_a,
                key=mod_b,
                value=fine_b,
                key_padding_mask=
                    ~mask_b,
                need_weights=False,
            )
        )


        # ----------------------------------------------------
        # B <- A
        #
        # SAME attention module = shared parameters.
        # ----------------------------------------------------

        cross_b, _ = (
            self.cross_attention(
                query=mod_b,
                key=mod_a,
                value=fine_a,
                key_padding_mask=
                    ~mask_a,
                need_weights=False,
            )
        )

        enhanced_a = (
            self.cross_norm(
                fine_a
                +
                cross_a
            )
            *
            mask_a.unsqueeze(-1)
        )

        enhanced_b = (
            self.cross_norm(
                fine_b
                +
                cross_b
            )
            *
            mask_b.unsqueeze(-1)
        )


        # ----------------------------------------------------
        # Shared attention pooling
        # ----------------------------------------------------

        fine_vec_a = (
            self.fine_pool(
                enhanced_a,
                mask_a
            )
        )

        fine_vec_b = (
            self.fine_pool(
                enhanced_b,
                mask_b
            )
        )


        # ----------------------------------------------------
        # Exact A/B symmetric fine-pair feature
        # ----------------------------------------------------

        fine_pair = torch.cat(
            [
                fine_vec_a
                +
                fine_vec_b,

                torch.abs(
                    fine_vec_a
                    -
                    fine_vec_b
                ),

                fine_vec_a
                *
                fine_vec_b,
            ],
            dim=-1
        )

        fine_pair = (
            self.fine_pair_encoder(
                fine_pair
            )
        )

        fine_hidden = (
            self.fine_trunk(
                torch.cat(
                    [
                        fine_pair,
                        cell
                    ],
                    dim=-1
                )
            )
        )


        # ====================================================
        # Coarse-Fine residual fusion
        # ====================================================

        fusion_gate = torch.sigmoid(
            self.fusion_gate(
                torch.cat(
                    [
                        coarse_hidden,
                        fine_hidden,
                        cell
                    ],
                    dim=-1
                )
            )
        )

        fused = (
            coarse_hidden
            +
            fusion_gate
            *
            fine_hidden
        )

        pred = (
            self.output_head(
                fused
            )
            .squeeze(-1)
        )

        if return_gate:

            return (
                pred,
                fusion_gate
            )

        return pred


    def forward(
        self,
        drug_a_idx,
        drug_b_idx,
        cell_idx,
        return_gate=False,
    ):

        (
            coarse_all,
            fine_all,
            fine_mask_all
        ) = self.encode_drug_views()

        return self.forward_from_encoded(
            coarse_all,
            fine_all,
            fine_mask_all,
            drug_a_idx,
            drug_b_idx,
            cell_idx,
            return_gate=
                return_gate,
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
    collect_gate=False,
):

    model.eval()

    ys = []
    ps = []
    indices = []
    gates = []

    for (
        drug_a,
        drug_b,
        cell,
        y_target,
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

        if collect_gate:

            (
                pred_std,
                gate
            ) = model(
                drug_a,
                drug_b,
                cell,
                return_gate=True,
            )

            gates.append(
                gate
                .detach()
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
            y_target
            .numpy()
            *
            y_std
            +
            y_mean
        )

        ys.append(
            target
        )

        ps.append(
            pred
        )

        indices.append(
            idx.numpy()
        )

    result = (
        np.concatenate(
            ys
        ),
        np.concatenate(
            ps
        ),
        np.concatenate(
            indices
        ),
    )

    if collect_gate:

        gate = np.concatenate(
            gates,
            axis=0
        )

        return (
            *result,
            gate
        )

    return result


# ============================================================
# One fold
# ============================================================

def run_fold(
    fold,
    morgan,
    expression,
    graph_assets,
    graph_extras,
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
    print(
        "#" * 110
    )

    print(
        f"FULL-CFGraph-v0 OUTER FOLD {fold}"
    )

    print(
        "#" * 110
    )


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


    # --------------------------------------------------------
    # Random split leakage audit
    #
    # IMPORTANT:
    # Pair overlap is EXPECTED in this benchmark.
    # Only exact sample overlap is forbidden.
    # ========================================================

    train_ids = set(
        train_df["sample_id"].astype(str)
    )

    val_ids = set(
        val_df["sample_id"].astype(str)
    )

    test_ids = set(
        test_df["sample_id"].astype(str)
    )

    if train_ids & val_ids:
        raise RuntimeError(
            f"Fold {fold}: train/val SAMPLE leakage."
        )

    if train_ids & test_ids:
        raise RuntimeError(
            f"Fold {fold}: train/test SAMPLE leakage."
        )

    if val_ids & test_ids:
        raise RuntimeError(
            f"Fold {fold}: val/test SAMPLE leakage."
        )

    # Pair overlap is recorded, NOT treated as leakage.
    train_pairs = set(
        train_df["canonical_pair"].astype(str)
    )

    val_pairs = set(
        val_df["canonical_pair"].astype(str)
    )

    test_pairs = set(
        test_df["canonical_pair"].astype(str)
    )

    train_test_pair_overlap = len(
        train_pairs & test_pairs
    )

    train_val_pair_overlap = len(
        train_pairs & val_pairs
    )

    val_test_pair_overlap = len(
        val_pairs & test_pairs
    )

    print(
        f"Random split pair overlap: "
        f"train-test={train_test_pair_overlap}, "
        f"train-val={train_val_pair_overlap}, "
        f"val-test={val_test_pair_overlap}"
    )


    # Fold-local expression preprocessing
    # --------------------------------------------------------

    (
        expression_fold,
        n_zero_var,
        n_train_cells
    ) = g0.normalize_expression_fold(
        expression,
        train_df,
        cell_to_row,
    )


    # --------------------------------------------------------
    # Train-only clipped-target scaling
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
            "Invalid target scaling."
        )


    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    drug_to_graph = (
        graph_assets[
            "drug_to_graph"
        ]
    )

    train_set = g0.G0Dataset(
        train_df,
        drug_to_graph,
        cell_to_row,
        y_mean,
        y_std,
    )

    val_set = g0.G0Dataset(
        val_df,
        drug_to_graph,
        cell_to_row,
        y_mean,
        y_std,
    )

    test_set = g0.G0Dataset(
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

    model = FullCFGraphV0(
        morgan_matrix=
            morgan,

        expression_matrix=
            expression_fold,

        graph_assets=
            graph_assets,

        graph_extras=
            graph_extras,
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


    # --------------------------------------------------------
    # Initial gate audit
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        (
            a0,
            b0_idx,
            c0,
            _,
            _
        ) = next(
            iter(
                train_loader
            )
        )

        a0 = a0.to(
            device
        )

        b0_idx = b0_idx.to(
            device
        )

        c0 = c0.to(
            device
        )

        (
            _,
            gate0
        ) = model(
            a0,
            b0_idx,
            c0,
            return_gate=True,
        )

        initial_gate_mean = float(
            gate0.mean().item()
        )

    print(
        f"Initial fine gate mean: "
        f"{initial_gate_mean:.6f}"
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
                    f"Non-finite loss "
                    f"fold={fold} "
                    f"epoch={epoch}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=
                    GRAD_CLIP
            )

            optimizer.step()

            total_loss += (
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
            total_loss
            /
            n_seen
        )


        # ----------------------------------------------------
        # Validation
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
            f"No checkpoint fold={fold}"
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
        test_gate
    ) = predict(
        model,
        test_loader,
        device,
        y_mean,
        y_std,
        collect_gate=True,
    )

    test_metrics = (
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
    # Exact A/B exchange audit
    #
    # Encode drug representations ONCE.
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

        a = a.to(
            device
        )

        b = b.to(
            device
        )

        c = c.to(
            device
        )

        (
            coarse_all,
            fine_all,
            fine_mask_all
        ) = model.encode_drug_views()

        pred_ab = (
            model.forward_from_encoded(
                coarse_all,
                fine_all,
                fine_mask_all,
                a,
                b,
                c,
            )
        )

        pred_ba = (
            model.forward_from_encoded(
                coarse_all,
                fine_all,
                fine_mask_all,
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
            f"A/B symmetry failure: "
            f"{swap_diff}"
        )


    # ========================================================
    # Save OOF predictions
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

            "fine_gate_mean":
                test_gate.mean(
                    axis=1
                ),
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

            "initial_fine_gate_mean":
                initial_gate_mean,

            "test_fine_gate_mean":
                float(
                    test_gate.mean()
                ),

            "test_fine_gate_std":
                float(
                    test_gate.std()
                ),

            "model":
                "FULL_CFGRAPH_RANDOM_V0",

            "benchmark":
                "CFGraph-Syn fold-local clipped v1",

            "signed_magnitude":
                False,
        },

        fold_dir /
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

        "trainable_parameters":
            n_params,

        "swap_max_abs_diff":
            swap_diff,

        "initial_fine_gate_mean":
            initial_gate_mean,

        "test_fine_gate_mean":
            float(
                test_gate.mean()
            ),

        "test_fine_gate_std":
            float(
                test_gate.std()
            ),

        "n_test_clipped":
            int(
                ordered_test[
                    "was_clipped"
                ].sum()
            ),
    }


    print()
    print(
        f"RESULT FULL fold={fold}: "
        f"RMSE="
        f"{test_metrics['rmse']:.6f} "
        f"MAE="
        f"{test_metrics['mae']:.6f} "
        f"PCC="
        f"{test_metrics['pearson']:.6f} "
        f"SCC="
        f"{test_metrics['spearman']:.6f} "
        f"gate="
        f"{test_gate.mean():.4f} "
        f"epoch="
        f"{best_epoch} "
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
        "FULL-CFGraph-v0"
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
            torch.cuda.get_device_name(
                0
            )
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
            "Benchmark count mismatch."
        )


    # ========================================================
    # Assets
    # ========================================================

    graph_assets = (
        g0.load_graph_assets(
            benchmark
        )
    )

    graph_extras = (
        load_graph_extras(
            graph_assets
        )
    )

    morgan = (
        align_morgan_to_graph(
            benchmark,
            graph_assets,
        )
    )

    (
        expression,
        cell_to_row
    ) = g0.load_expression(
        benchmark
    )


    print()
    print(
        "FULL MODEL CONTRACT"
    )

    print(
        "-" * 110
    )

    print(
        "Coarse:",
        "Morgan fingerprint encoder"
    )

    print(
        "Fine local:",
        "GINE x3 + JK"
    )

    print(
        "Fine global:",
        "Graph Transformer x2 + shortest-path bias"
    )

    print(
        "Fine interaction:",
        "cell-conditioned bidirectional cross-graph attention"
    )

    print(
        "Fusion:",
        "cell-aware gated coarse + fine residual"
    )

    print(
        "Output:",
        "scalar regression"
    )

    print(
        "Signed-Magnitude:",
        False
    )

    print(
        "A/B invariance:",
        True
    )

    print(
        "Baseline target:",
        "B0 pooled RMSE = 14.506720"
    )


    # ========================================================
    # 5-fold
    # ========================================================

    fold_results = []
    oof_predictions = []

    for fold in range(
        N_FOLDS
    ):

        result, pred = run_fold(
            fold,
            morgan,
            expression,
            graph_assets,
            graph_extras,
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
    # Tail/clipping diagnostic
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
            "outer_fold",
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
            "_full",
            "_b0"
        )
    )

    if len(
        merged
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "B0/FULL alignment failure."
        )

    max_target_diff = float(
        np.max(
            np.abs(
                merged[
                    "y_true_full"
                ]
                -
                merged[
                    "y_true_b0"
                ]
            )
        )
    )

    if max_target_diff > 1e-5:

        raise RuntimeError(
            f"B0/FULL target mismatch: "
            f"{max_target_diff}"
        )

    b0_pooled = (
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

    fold_comparison = []

    wins = 0

    for row in fold_df.itertuples(
        index=False
    ):

        b_rmse = (
            b0_fold_map[
                int(row.fold)
            ]
        )

        delta = (
            float(row.rmse)
            -
            b_rmse
        )

        if delta < 0:
            wins += 1

        fold_comparison.append(
            {
                "fold":
                    int(row.fold),

                "b0_rmse":
                    b_rmse,

                "full_rmse":
                    float(
                        row.rmse
                    ),

                "full_minus_b0_rmse":
                    delta,

                "full_win":
                    bool(
                        delta < 0
                    ),
            }
        )


    # ========================================================
    # Save
    # ========================================================

    fold_df.to_csv(
        REPORT_DIR /
        "fold_metrics_v0.csv",
        index=False
    )

    oof.to_csv(
        REPORT_DIR /
        "oof_predictions_v0.csv.gz",
        index=False,
        compression="gzip"
    )

    pd.DataFrame(
        fold_comparison
    ).to_csv(
        REPORT_DIR /
        "b0_comparison_by_fold_v0.csv",
        index=False
    )


    # ========================================================
    # Verdict
    # ========================================================

    delta = (
        pooled[
            "rmse"
        ]
        -
        b0_pooled[
            "rmse"
        ]
    )

    if (
        pooled[
            "rmse"
        ]
        <
        14.2
        and
        wins >= 3
    ):

        verdict = (
            "FULL_CFGRAPH_STRONGLY_SUPPORTED"
        )

    elif (
        delta < 0
        and
        wins >= 3
    ):

        verdict = (
            "FULL_CFGRAPH_SUPPORTED"
        )

    elif (
        delta < 0
    ):

        verdict = (
            "FULL_CFGRAPH_WEAK_GAIN_REVIEW"
        )

    else:

        verdict = (
            "FULL_CFGRAPH_NO_IMPROVEMENT"
        )


    summary = {
        "model":
            "FULL_CFGRAPH_RANDOM_V0",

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

        "b0_pooled_rmse":
            b0_pooled[
                "rmse"
            ],

        "full_minus_b0_rmse":
            delta,

        "fold_wins":
            wins,

        "mean_fine_gate":
            float(
                oof[
                    "fine_gate_mean"
                ].mean()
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

    with open(
        REPORT_DIR /
        "summary_v0.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    with open(
        REPORT_DIR /
        "verdict_v0.txt",
        "w"
    ) as f:

        f.write(
            "model=FULL_CFGRAPH_RANDOM_V0\n"
        )

        f.write(
            f"mean_fold_rmse="
            f"{summary['mean_fold_rmse']:.9f}\n"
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
            f"b0_pooled_rmse="
            f"{b0_pooled['rmse']:.9f}\n"
        )

        f.write(
            f"full_minus_b0_rmse="
            f"{delta:.9f}\n"
        )

        f.write(
            f"full_fold_wins="
            f"{wins}/5\n"
        )

        f.write(
            f"mean_fine_gate="
            f"{summary['mean_fine_gate']:.9f}\n"
        )

        f.write(
            f"max_swap_abs_diff="
            f"{summary['max_swap_abs_diff']:.12g}\n"
        )

        f.write(
            f"verdict="
            f"{verdict}\n"
        )


    # ========================================================
    # Console
    # ========================================================

    print()
    print(
        "=" * 110
    )

    print(
        "FULL-CFGraph-v0 5-FOLD SUMMARY"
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
                "test_fine_gate_mean",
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
        "FULL vs B0"
    )

    print(
        "-" * 110
    )

    print(
        f"B0 pooled RMSE       : "
        f"{b0_pooled['rmse']:.6f}"
    )

    print(
        f"FULL pooled RMSE     : "
        f"{pooled['rmse']:.6f}"
    )

    print(
        f"FULL - B0 RMSE       : "
        f"{delta:+.6f}"
    )

    print(
        f"FULL fold wins       : "
        f"{wins}/5"
    )

    print(
        f"Mean fine gate       : "
        f"{summary['mean_fine_gate']:.6f}"
    )

    print(
        f"Clipped RMSE         : "
        f"{clipped_metrics['rmse']:.6f}"
    )

    print(
        f"Non-clipped RMSE     : "
        f"{nonclipped_metrics['rmse']:.6f}"
    )

    print(
        f"Max A/B swap diff    : "
        f"{summary['max_swap_abs_diff']:.3e}"
    )

    print()
    print(
        "VERDICT:",
        verdict
    )


if __name__ == "__main__":

    main()
