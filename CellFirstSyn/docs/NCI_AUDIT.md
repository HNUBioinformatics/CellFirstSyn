# NCI release audit

The supplied `CellFirstSyn_NCI_frozen_splits-20261229070446.zip` contains Random and PairOut outer-fold assignments for all 74,139 prepared samples. Its environment record states that both protocols' test folds match the original server OOF exactly. We independently compared every supplied sample-to-fold assignment with the archived OOF in the local, Git-ignored `data/NCI_ALMANAC/audit_oof/`: both protocols matched for all 74,139 samples.

The prepared data contain 87 drugs, 1,663 unordered drug pairs, 55 cell lines, `(87, 2048)` Morgan features, and `(55, 651)` expression features. The target is ComboScore. The three newly supplied source CSVs have SHA-256 values identical to the existing local copies and `prepared/data_report.json`; they were not copied a second time. Redistribution permission for the collaborator-supplied processed data remains unconfirmed; `data/` is Git-ignored.

## Frozen roles

`splits/NCI_ALMANAC/nci_{random,pairout}_outer_fold_assignments.csv` contains the OOF-verified outer test fold for each sample. `nci_{random,pairout}_cv_roles.csv.gz` contains five-fold train, validation, and test roles plus `role_order`. The test roles come directly from the frozen outer assignments. Train and validation roles were **reconstructed**, using the original 2024 seed and inner `train_test_split` or `GroupShuffleSplit` as appropriate. The Random train/validation index order matches the original local split function. The historical train/validation index files were not supplied, so equality with the original inner roles has **not** been independently established.

The reconstruction checked complete sample coverage, no role overlap, and no unordered-pair overlap among PairOut train, validation, and test roles. `train_nci.py` retains the original `make_splits()` function but uses the frozen role files for formal runs.

## Environment boundary

The recorded server used Python 3.10.22, PyTorch 2.5.1+cu124, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, RDKit 2026.03.6, and CUDA 12.4. Local reconstruction used scikit-learn 1.7.2 with Windows Python 3.13, NumPy 2.5.3, and pandas 3.0.6. Under this local environment, the original `make_splits()` rebuilt Random outer folds exactly but **did not** rebuild the supplied PairOut outer fold. Frozen outer assignments therefore remain the authoritative source for formal test folds. The cause of the local `GroupKFold` difference is not established.

Syntax and data checks passed locally. PyTorch was not present in the Windows audit environment. The author reports that both NCI protocols and branches passed the real-data Linux GPU smoke test, including forward/backward and one optimizer step; the server transcript was not supplied to this local audit. No full five-fold training or data regeneration was performed.
