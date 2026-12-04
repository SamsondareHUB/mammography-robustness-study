# Robustness statistical analysis

The statistical extensions reuse `mammography_robustness.evaluation` for within-model analyses and implement the paired between-model breast-level AUC comparison. They do not train models, corrupt images or perform inference.

## Inputs

Use the verified combined test predictions, matching metadata, and separately regenerated clean test predictions and metadata. For within-model analysis, also supply the regenerated clean validation predictions and metadata at the same evaluation level. Keep the historical clean exports separate. Before running, verify the private inference manifest and its hashes, the frozen protocol, the checkpoint identities and the maximum-view breast aggregation. This command checks the supplied tables, condition coverage and clean score equality; it cannot establish the provenance of the inputs or confirm that the original inference protocol was followed.

The required matrix comprises MobileNetV3-Small and ResNet-18 with seeds 42, 43 and 44, each with `clean/none` and `noise`, `blur`, `contrast` and `resolution` at `low`, `medium` and `high` severity. All model/seed/condition combinations must contain the same labeled units. The code accepts synthetic cohorts for testing; confirm the expected cohort counts against the approved study manifest separately.

## Commands

Run from the repository root in an environment with NumPy and pandas. Replace the illustrative private paths with the verified exports. The output directory must not already exist.

```bash
python -m mammography_robustness.robustness_statistics paired \
    --test /private/combined_test/test_breast_predictions.csv \
    --test-metadata /private/combined_test/test_breast_metadata.csv \
    --clean-test /private/regenerated_clean/test_breast_predictions.csv \
    --clean-test-metadata /private/regenerated_clean/test_breast_metadata.csv \
    --out-dir /private/paired_analysis

python -m mammography_robustness.robustness_statistics within \
    --test /private/combined_test/test_breast_predictions.csv \
    --test-metadata /private/combined_test/test_breast_metadata.csv \
    --clean-test /private/regenerated_clean/test_breast_predictions.csv \
    --clean-test-metadata /private/regenerated_clean/test_breast_metadata.csv \
    --validation /private/regenerated_clean/val_breast_predictions.csv \
    --validation-metadata /private/regenerated_clean/val_breast_metadata.csv \
    --out-dir /private/within_breast
```

For secondary image-level analysis, use the corresponding image files in `within` mode and a separate output directory. Within-model thresholds are recalculated using clean validation Youden's J and held fixed across test conditions. Compare the thresholds in the manifest with the saved inference-run thresholds. No threshold is used for the paired AUC comparison.

## Statistical definitions

Absolute AUC change is degraded minus clean AUC for the same model and training seed. Relative change divides that difference by the corresponding clean AUC; zero or undefined clean AUC produces an undefined relative change. Report mean and sample SD across the three training seeds, calculating relative changes separately before averaging. Relative summaries are undefined if any of the three seed-level values is undefined. The existing evaluator supplies within-model paired patient-level intervals, with 2,000 replicates and base seed 0; its per-run derived random streams remain unchanged.

The primary between-model contrast is the mean across seeds of:

`(ResNet-18 degraded AUC - ResNet-18 clean AUC) - (MobileNetV3-Small degraded AUC - MobileNetV3-Small clean AUC)`.

Positive values favor ResNet-18 on absolute AUC retention and negative values favor MobileNetV3-Small on that measure. Calculate AUC separately for each checkpoint before averaging. Raw degraded AUC differences are contextual and are exported separately.

For the between-model bootstrap, sort unique patient identifiers lexicographically, initialize a separate NumPy PCG64 stream with seed 0, and draw the full number of patients with replacement in each of 2,000 replicates. All breasts of a selected patient enter with that patient's multiplicity. Reuse the same draws for both architectures, all seeds and all conditions. AUC uses Mann-Whitney pair counts with half credit for ties. Exclude single-class draws jointly from all contrasts; report valid and excluded replicate counts. The 95% intervals are percentile intervals with linear interpolation. A direction is consistent only if all three seed-level contrasts have the same nonzero sign (zero tolerance 1e-12).

## Outputs and interpretation

Paired mode writes `paired_auc_degradation_summary.csv`, `paired_auc_degradation_by_seed.csv` and `raw_degraded_auc_difference_context.csv`. Within mode writes the per-run and across-seed metrics tables, with relative AUC columns. Both modes save package versions, settings and file hashes in the output directory. Paired mode also saves the draw indices, validity mask and private patient index. Retain the frozen protocol, inference manifest, analysis Git revision and saved thresholds with these records.

Treat individual intervals as nominal and descriptive, not multiplicity-adjusted tests. Interpret the severity-response patterns and seed consistency, rather than asserting overall architectural robustness from an isolated interval. These synthetic model-input perturbations do not establish clinical readiness or real scanner-quality robustness.

Keep all analysis outputs private pending the team's release decision. In particular, never commit the patient index, prediction CSVs, bootstrap arrays, trained checkpoints or restricted images.

## Tests

```bash
python -m unittest discover -s tests -p test_robustness_statistics.py -v
```

The tests use generated predictions and compare the weighted clustered bootstrap with explicit patient resampling. No private data are required.
