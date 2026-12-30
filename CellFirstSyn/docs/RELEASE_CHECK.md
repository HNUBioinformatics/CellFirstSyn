# Release verification status

Completed locally:

- O'Neil required-path and semantic checks pass: 84 of 84 files present. The original server's 39-row `cell_expression_manifest_d2b.csv` was copied byte-for-byte, preserving its row order. It has `expression_row` values 0–38 and 39 unique `cell_key` values matching the formal samples. The local 39×3384 expression array was not changed.
- O'Neil Morgan array: 38 × 2048; 38 unique row indices. Drug names match the graph manifest and all 22,737 formal samples. Canonical SMILES match for all 38 indexed drugs.
- O'Neil frozen fold audit: Random and PairOut each cover 22,737 OOF samples, 583 unordered pairs, and 39 cells; train/validation/test sample IDs are disjoint, PairOut pair groups are disjoint, and raw/evaluation labels are finite.
- NCI prepared data: 74,139 samples, 87 drugs, 1,663 unordered pairs, 55 cell lines, 2048 Morgan features, and 651 expression features.
- NCI Random and PairOut frozen outer test assignments: all 74,139 sample IDs match the archived OOF in each protocol. The archived fused predictions match 0.5 DCFirst + 0.5 Full-CFGraph to numerical precision.
- NCI five-fold role files: complete train/validation/test coverage, no role overlap, and no unordered-pair leakage for PairOut.
- NCI source CSVs supplied in this round match the existing local files and the three provided SHA-256 values exactly; no duplicates were copied.
- NCI role files now include `role_order`. Random train/validation orders match the original local `make_splits()` output, not only its index sets.
- Python syntax: 22 release files parsed successfully. No server or Windows user absolute paths found in publishable Python/Markdown files.

Author-reported formal Linux GPU smoke test:

- O'Neil Random and PairOut, and NCI Random and PairOut: DCFirst and Full-CFGraph passed on one real eight-sample batch per protocol (eight branch checks).
- Each branch passed forward propagation, evaluation-mode A/B swap equality, loss, backward propagation, and one optimizer update. All four protocol checks passed evaluation-scale 0.5:0.5 fusion.
- These results were reported by the author after running `scripts/smoke_test.py` on the formal Linux GPU server. The server transcript was not attached to this local audit; this section records the author's report, not an independently rerun server check.

Not verified locally:

- The smoke test was not run in the Windows audit environment, which has no PyTorch. Full five-fold retraining and regeneration of manuscript metrics were not performed.
- Equality of reconstructed NCI inner train/validation roles to the historical run. Historical inner-role files were not supplied.
- NCI processed-data redistribution permission. The local `data/` directory remains Git-ignored.

No formal five-fold training or recomputation of manuscript results was performed.
