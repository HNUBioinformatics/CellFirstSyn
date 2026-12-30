# CellFirstSyn

The source code and documentation are in the [CellFirstSyn directory](CellFirstSyn/README.md).
[README.md](https://github.com/user-attachments/files/37000159/README.md)
# CellFirstSyn: Drug synergy prediction with cell-first modulation and atom-level cross-attention

CellFirstSyn predicts a continuous drug-synergy score for a drug pair in a cell line. It combines two independently trained branches:

- **DCFirst:** cell-conditioned modulation of each drug before symmetric pair construction, alongside an unconditioned pair path.
- **Full-CFGraph:** a Morgan-fingerprint coarse path and a cell-guided molecular-graph path with bidirectional cross-drug attention and coarse–fine gated fusion.

Predictions from the two branches are returned to the evaluation score scale and combined with fixed equal weights. The O'Neil code retains the original branch training implementation with portable project-root configuration. The NCI model source files are byte-identical to the supplied NCI archive.

## Scope

This release contains the O'Neil Random and PairOut branch training scripts, the NCI-ALMANAC training entry point, the internal B0/G0 encoder dependencies, and fixed-fusion evaluation code. External published-method baselines, ablation experiments, figure generation, processed data, frozen split assignments, and checkpoints are not published. Local data and frozen split CSVs are excluded from Git pending redistribution review. The supplied frozen NCI outer test folds match the archived OOF assignments. NCI inner train/validation roles were reconstructed with the original algorithm and have not been verified against historical inner roles; see [NCI audit](docs/NCI_AUDIT.md).

## Repository layout

```text
README.md
requirements.txt
CITATION.cff
train_nci.py
scripts/
  cfgraph/                      # frozen NCI model and encoder source
  check_data.py
  smoke_test.py
  dcfirst/
    train_random.py
    train_pairout.py
  full_cfgraph/
    train_random.py
    train_pairout.py
  shared/
    train_morgan_cell_reference_random.py
    train_morgan_cell_reference_pairout.py
    train_graph_cell_reference_pairout.py
  evaluation/
    evaluate_fusion.py
    audit_nci.py
    audit_oneil.py
  preprocessing/
    prepare_nci.py
    freeze_nci_splits.py
    build_random_folds.py
    build_pairout_folds.py
splits/
  NCI_ALMANAC/                 # public README; frozen CSVs remain private
docs/
  NCI_AUDIT.md
  RELEASE_CHECK.md
```

`dcfirst` and `full_cfgraph` are the two model branches. The three `shared` scripts supply data alignment and encoder definitions used by the original O'Neil branch scripts; they also train internal reference models needed by the existing reporting code. The NCI `scripts/cfgraph/` files include B0/G0 encoder definitions required by the final branches; `train_nci.py` trains only DCFirst and Full-CFGraph. These are not external published-method baselines. `evaluation` combines or audits predictions. The historical O'Neil `data/processed/cfgraph/` and `reports/cfgraph/` paths are retained because the original experiment assets and output readers use those paths.

## Environment

The recorded Linux server environment uses Python 3.10.22, PyTorch 2.5.1+cu124, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, RDKit 2026.03.6, CUDA 12.4, and an NVIDIA A40 GPU. Install the matching CUDA 12.4 PyTorch wheel for the Linux GPU server before `pip install -r requirements.txt`. SciPy and NetworkX server versions were not supplied and remain unpinned. Windows local checks in this release are not a substitute for a server forward-pass check.

Run from the repository root, or set `CELLFIRSTSYN_ROOT` to that root. On a Linux server:

```bash
export CELLFIRSTSYN_ROOT="$(pwd)"
```

The original scripts write to `reports/` and `checkpoints/`; these directories are ignored by Git.

## Required data and exact locations

Place the prepared **O'Neil** files inside the repository root as follows. `CELLFIRSTSYN_ROOT` may point to a different root with the same layout.

```text
CellFirstSyn/
  scripts/
  data/
    frozen/
      oneil_fold_local_preprocessing_v1/
        drug_morgan_radius2_2048.npy
        drug_structure_index_v1.csv.gz
    processed/
      mechanism/
        cell_expression_39x3384_d2b.npy
        cell_expression_manifest_d2b.csv
      cfgraph/
        drug_graph_assets_v1/
          drug_graph_manifest_v1.csv
          graph_schema_v1.json
          drug_00.npz ... drug_37.npz
        fold_local_clipped_v1/           # PairOut
          fold0_train_v1.csv.gz
          fold0_val_v1.csv.gz
          fold0_test_v1.csv.gz
          fold0_all_roles_v1.csv.gz
          ... the corresponding fold1–fold4 files
        fold_local_clipped_random_v1/    # Random
          fold0_train_v1.csv.gz
          fold0_val_v1.csv.gz
          fold0_test_v1.csv.gz
          fold0_all_roles_v1.csv.gz
          ... the corresponding fold1–fold4 files
```

The two split directories are distinct: PairOut goes in `fold_local_clipped_v1`, and Random goes in `fold_local_clipped_random_v1`. Keep the graph files named as listed in `drug_graph_manifest_v1.csv`. Run `python scripts/check_data.py` before training to list missing paths. The `data/` directory is ignored by Git, so adding local files there does not upload them to GitHub. Data preparation and redistribution permissions must be handled separately; another processed benchmark is not an equivalent substitute.

Run `python scripts/evaluation/audit_oneil.py` to check the frozen fold roles, OOF coverage, finite raw/evaluation labels, and PairOut pair grouping.

Local frozen split assignments are also Git-ignored pending confirmation that derived indices may be redistributed. Restore them at the documented paths before running formal NCI training.

The O'Neil frozen benchmark contains 22,737 samples, 38 drugs, 583 unordered pairs, and 39 cell lines. It uses continuous Loewe scores, 2048-bit Morgan features, and 3384 expression features. The evaluation uses fold-local clipped `y_true`; `raw_y` retains the original score. The source record in this release does not establish a specific DrugComb version or download URL. Do not infer either from the filename.

The original server's 39-row `cell_expression_manifest_d2b.csv` has been restored locally without changing its row order. It contains `expression_row`, `source_cell`, and `cell_key`; the 39 cell keys match the formal benchmark. `python scripts/check_data.py` confirms all 84 paths and the expression mapping. The local `data/` directory remains excluded from the public Git staging area pending redistribution review.

## NCI-ALMANAC local data and training entry

The supplied NCI archive contains the processed ALMANAC-COSMIC inputs and prepared arrays. They are kept locally in the Git-ignored `data/NCI_ALMANAC/` directory pending confirmation of redistribution rights:

```text
data/NCI_ALMANAC/
  input_data/
    drug_synergy.csv
    drug_smiles.csv
    cell line_gene_expression.csv
  prepared/
    samples.csv.gz
    assets.npz
    drug_index.csv
    cell_index.csv
    data_report.json
  audit_oof/                    # local archived predictions for read-only verification
```

The prepared dataset has 74,139 unordered drug-pair–cell samples, 87 drugs, 1,663 unordered pairs, and 55 cell lines. The model uses 2048-dimensional Morgan fingerprints, 651-dimensional COSMIC expression features, and graph assets. The target is ComboScore. The archived raw inputs match the SHA-256 hashes in `data_report.json`. `scripts/preprocessing/prepare_nci.py` is included for provenance, but the formal experiments use the supplied prepared files; do not regenerate them for reproduction. Obtain the processed NCI inputs from the authors after access rights are confirmed; they are not available in this public release.

`train_nci.py` resolves its default prepared path and run output from the repository root, independent of the current working directory. It preserves the archived `make_splits()` logic and seed 2024, but loads frozen split-role files for formal runs. The outer test assignments in these files match the archived OOF; inner roles were reconstructed. The role files preserve the reconstructed training and validation index order. It trains the two final branches only:

```bash
python train_nci.py --protocol random --seed 2024
python train_nci.py --protocol pairout --seed 2024
```

These commands start full training; they were **not** run during release preparation. Reconstructed inner roles must not be described as independently verified historical train/validation indices. The code returns branch predictions to the original ComboScore scale before applying fixed 0.5:0.5 fusion. New outputs use the name `cellfirstsyn_oof.csv.gz`; the archived OOF filename `ivr_5050_oof.csv.gz` is retained only in the private audit inputs.

For a read-only check of local data, reconstructed splits, and archived predictions, run:

```bash
python scripts/evaluation/audit_nci.py
```

The audit requires the local prepared data and archived OOF files under `data/NCI_ALMANAC/audit_oof/`. Those files are not published in this repository. The audit does not import PyTorch or train a model.

## Running the original O'Neil scripts

After preparing the exact input assets, execute the required shared encoder scripts and then the branch scripts. For example, PairOut uses:

```bash
python scripts/shared/train_morgan_cell_reference_pairout.py
python scripts/shared/train_graph_cell_reference_pairout.py
python scripts/dcfirst/train_pairout.py
python scripts/full_cfgraph/train_pairout.py
python scripts/evaluation/evaluate_fusion.py --dcfirst reports/cfgraph/dcfirst_morgan_expression_pairout_v1/oof_predictions_v1.csv.gz --full-cfgraph reports/cfgraph/full_cfgraph_v0/oof_predictions_v0.csv.gz --output reports/cfgraph/cellfirstsyn_pairout_oof.csv
```

The Random protocol uses `scripts/shared/train_morgan_cell_reference_random.py`, `scripts/dcfirst/train_random.py`, and `scripts/full_cfgraph/train_random.py`. These are compute-intensive training scripts. The fusion evaluator accepts one protocol at a time and requires matching `sample_id`, `y_true`, and `y_pred` columns in both branch files. It reports pooled out-of-fold metrics; it does not calculate five-fold means, confidence intervals, or the manuscript's bootstrap statistics.

## Minimal runtime check

On the Linux GPU server, after placing the exact frozen data at the paths above, run:

```bash
python scripts/smoke_test.py --dataset all --batch-size 8 --device cuda
```

This checks both branches on one real eight-sample batch for each dataset and protocol, including forward pass, swap symmetry in evaluation mode, loss, backward pass, one optimizer step, and evaluation-scale equal-weight fusion. It initializes temporary models and does not run a full epoch or write formal checkpoints. The author reports that all eight branch checks and all four fusion checks passed on the formal Linux GPU server. The Windows audit environment has no PyTorch; no full five-fold retraining was performed for this release.

## Reproducibility boundary

The model definitions and fixed equal-weight fusion logic are preserved. No data or model weights are published by this repository. Reproducing reported metrics requires the exact processed inputs and evaluation protocol described in the manuscript. Frozen NCI outer folds are verified against archived OOF. The reported Linux GPU smoke test establishes a minimal real-data execution check, not reproduction of all manuscript metrics. Historical NCI inner roles remain unverified.
