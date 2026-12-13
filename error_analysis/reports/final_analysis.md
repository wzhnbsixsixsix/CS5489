# CS5489 Error Analysis — Current Findings

## Scope and evidence

This report reuses the saved 750-image `val_split.csv` evaluation, cached native-resolution predictions and the experiment record in `docs/V4.md`. It does not rerun inference or use the one-time 500-image holdout for tuning. The score is the per-image mean of `0.7 * IoU + 0.3 * Recall`; empty-mask handling is documented in `error_analysis/src/metrics.py`.

## Best verified pipeline

The latest recorded model is **V4 Phase**, not DetecAI: `Phase` CNN with 40 native-resolution input channels, trained from the Detail checkpoint for 6,000 updates with 8-pixel alignment. Inference uses 192-pixel tile interiors and a 16-pixel halo, skips tiles without JPEG-grid evidence, suppresses predictions outside the 8-pixel evidence neighborhood, recovers supported saturated regions, then applies an inclusive probability cut of 105/255. TTA is disabled. The Phase checkpoint SHA-256 is `ec72736a66e85c2b304770f19b0c4bf54bfdf2849549f51a732aaf3e12adfc70`; the frozen configuration is in `artifacts/native/v4_config.json`.

Input evidence includes exact JPEG RGB-colour compatibility, clipped saturation, local multi-range RGB differences, zero-chroma-gradient indicators, and rounded chroma-difference features. The architecture and postprocessing make this source-pipeline cue an explicit dependency. This observation is evidence of a shortcut risk, not proof that the model's remaining errors or leaderboard gap are caused by it.

## Recorded results

| Evaluation | Images | mIoU | mRecall | Score |
|---|---:|---:|---:|---:|
| V4 Phase validation | 750 | 0.989359 | 0.995047 | 0.991065 |
| V4 Phase one-time local holdout | 500 | 0.989673 | 0.994743 | 0.991194 |

The V4 Phase row has no Kaggle score, and `docs/V4.md` explicitly says no leaderboard result is available for V4. The model-history notes mention a historical native-series Kaggle score `0.96386`, but do not attribute it to V4. Therefore a V4 local-to-Kaggle score gap cannot currently be calculated. Kaggle test labels are unavailable, so no Kaggle per-image IoU, recall, error type, or supervised distribution-gap comparison can be calculated.

The existing input-feature table shows a lower mean JPEG-evidence density in the 500 unlabelled public images (`0.07297`) than in train (`0.08423`), validation (`0.08212`) and local holdout (`0.08365`). This is a confirmed input-only distribution difference, but its effect on V4 predictions is unknown.

A dHash screen found 24 pairs at Hamming distance `<=2`, including 14 cross-split candidates. Five cross-split pairs had exact dHash matches; decoded images were not pixel-identical, but four train/public pairs had 256px RGB correlations around `0.989–0.999` (native mean absolute pixel differences `0.108–2.659`), while one train/holdout pair had correlation `0.961` (MAE `9.523`). These are strong near-duplicate candidates requiring review, not confirmed same-source images. ID-disjoint splitting alone does not rule out source-image overlap.

## Validation error concentration

The saved validation score loss is `1 - score`. The bottom 100 of 750 validation images have mean score `0.972373` and account for approximately `41.23%` of aggregate score loss.

The primary error classes are mutually exclusive under the ordered rules in `classify_error_rules`:

| Primary category | Count | Share of images | Score-loss contribution | Share of total loss |
|---|---:|---:|---:|---:|
| Boundary Error | 720 | 96.00% | 0.008014 | 89.69% |
| Saturation Error | 18 | 2.40% | 0.000650 | 7.28% |
| Hole Error | 7 | 0.93% | 0.000170 | 1.90% |
| Under-segmentation | 1 | 0.13% | 0.000077 | 0.86% |
| Other Error | 4 | 0.53% | 0.000024 | 0.27% |

Boundary Error is a broad residual/near-boundary category, not evidence that all errors are caused by poor contour modeling. The best-supported immediate optimization target is therefore a controlled boundary/postprocessing study, followed by saturation recovery; evaluate both on validation only and keep the held-out split untouched.

## Model evolution evidence

The recorded validation series in `reports/model_comparison.csv` progresses from ResNet-34 U-Net at `0.2162` (threshold 0.50) and `0.3716` (threshold 0.05), through native-resolution GridNet V1 (`0.9775`), ColourNet V2 (`0.9873`), V3 Context (`0.9873`), V4 Detail (`0.9905`) to V4 Phase (`0.9911`). These are recorded model results, but not every individual architectural change has a matched ablation. The V1→V2, V2→V3, Detail→Phase score differences are observed comparisons; attributing those gains to a single feature remains a hypothesis.

## Generalization assessment

- Confirmed: training/validation/local-holdout IDs are disjoint according to project split records; the 500-image holdout was evaluated once after freezing the V4 configuration.
- Confirmed: the model explicitly uses JPEG-compatible colour evidence and evidence-neighborhood postprocessing.
- Confirmed: public inputs have lower mean JPEG evidence density than the three labeled splits; dHash identified cross-split near-duplicate candidates, including a train/holdout pair.
- Suspected, not confirmed: a dataset-specific processing shortcut could affect generalization. There is no comparable V4 Kaggle score to quantify that effect.
- Suspected, not confirmed: some dHash-matched images may share a source or near-identical content across splits; visual/source provenance review is required before calling this leakage.
- Unavailable: Kaggle ground truth, so no Kaggle per-image IoU, recall, error type, or supervised distribution-gap comparison can be calculated.
- Not yet established: whether near-duplicate candidates or evidence-density shift affect the model. There is no V4 leaderboard score for gap analysis.

## Next experiments (validation only)

1. Manually/source-verify the 9 cross-split dHash candidates, then quantify any confirmed source grouping without changing the frozen holdout score.
2. Compare frozen postprocessing variants one at a time: `near(8)` neighborhood, saturation fill, and threshold. Preserve identical validation probabilities and report per-image deltas.
3. Test JPEG recompression and pixel shifts with synchronized labels on a deterministic, area-stratified validation subset; regard score drops as sensitivity evidence, not causal proof.
4. Measure performance by ground-truth area and boundary complexity, including the worst cases, to determine whether gains are concentrated in a small set or broadly distributed.
5. Run paired inference-time channel ablations only where the deployed preprocessing allows it; zeroing trained inputs is diagnostic and does not replace retraining-based ablation.

No experiment should be described as proving a route to 0.99 Kaggle performance.
