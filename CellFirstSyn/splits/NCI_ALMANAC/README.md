The two `nci_*_outer_fold_assignments.csv` files are the official frozen outer
test folds supplied by the author. All 74,139 sample-to-fold assignments in
each protocol match archived OOF test assignments.

The two `nci_*_cv_roles.csv.gz` files combine those frozen test folds with
train/validation roles deterministically reconstructed using the original
inner split algorithm, seed 2024, and scikit-learn 1.7.2. Historical inner
roles were not supplied and have not been independently verified.
`role_order` preserves the reconstructed order within each role, including
the Random train/validation order that can affect minibatch sequencing.

For provenance and the local environment caveat, see `docs/NCI_AUDIT.md`.
