# E-baselines-v0 · D-01

## 1. Summary

Adding the image lowers AUROC beyond age in this internal evaluation.
The paired B3 minus B0 AUROC difference is -0.090 [-0.162, -0.030].
B0 age-only AUROC is 0.940 [0.901, 0.972]; B2 image-only is 0.489 [0.382, 0.598].
The analysis uses 196 images after all 43 exact-duplicate-group files were excluded.
Batch style remains strongly visible after common preprocessing and in ResNet features.
Training B3 on JPEG and testing jpg gives AUROC 0.559 [0.415, 0.715], versus age-only 0.942 [0.899, 0.977].
Image prediction of age-adjusted T residual has MAE difference 0.004 [-0.013, 0.020] versus the training mean.
All estimates are internal out-of-fold results; no separate locked test set or external validation exists.

## 2. Data

The clean [index summary](index_summary.json) and [class-by-batch counts](class_batch_counts.csv) are exact release counts,
not sampling estimates. DEC-12 removes every path in `audit/D-01/exact_duplicates.csv`.

| Class | JPEG | jpg | Total |
|---|---|---|---|
| normal | 11 | 16 | 27 |
| osteopenia | 37 | 90 | 127 |
| osteoporosis | 7 | 35 | 42 |

The [fold manifest](fold_manifest.json) fixes 3 repeats of five class-by-batch stratified SHA-group folds,
seeds 42/43/44, in commit `1443f98409189ba3605e469eb63180c369313714`. No separate locked test set was created.
The full mapping of unusual fracture-history values is in [fracture_mapping.csv](fracture_mapping.csv);
the two implausible ages were retained. The [cleaning log](cleaning_log.md) records each rule.

## 3. Preprocessing and batch check

All images were converted to grayscale, black-padded to square, resized bilinearly to 224×224 and scaled to [0,1].
Network input repeats the channel three times and applies ImageNet normalization. The [preflight](preflight_summary.json)
found 71 RGB exceptions in the raw release, 62 retained after exclusions;
their maximum channel difference was 4/255.
The team approved retaining them. [Processed manifest](processed_manifest.csv), [sample sheet](processed_contact_sheet.png).

ResNet-50 V2 average-pool features were extracted once on CPU using torchvision 0.29.2+cpu and
the SHA-verified ImageNet weights in [feature provenance](feature_summary.json).
The 5-fold batch probes show that common resizing did not remove preparation-batch cues:

| Batch probe | AUROC (95% CI) |
|---|---|
| processed_stats_logistic | 0.996 [0.987, 1.000] |
| processed_stats_forest | 0.996 [0.990, 0.999] |
| cnn_features_pca32_logistic | 0.997 [0.991, 1.000] |

The probes use JPEG versus jpg as the batch outcome. Their [OOF predictions](batch_predictions.csv) and
[confidence intervals](batch_probe.csv) are saved. Batch identifiability alone does not establish disease-label leakage.

## 4. Results

### Binary: normal versus low BMD

Every model uses the 15 frozen outer folds. Logistic C is tuned by inner 3-fold CV over the preregistered grid;
random-forest settings are fixed in [baseline_v0.json](../configs/baseline_v0.json). The threshold is chosen from
inner OOF predictions inside each outer training fold to attain at least 90% observed low-BMD sensitivity.
The table shows means over three repeats with image-level 2,000-resample bootstrap 95% intervals.

| Model | AUROC (95% CI) | Balanced accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| B0_age | 0.940 [0.901, 0.972] | 0.844 [0.765, 0.917] | 0.874 [0.821, 0.921] | 0.815 [0.667, 0.957] |
| B1_clinical_logistic | 0.904 [0.841, 0.960] | 0.870 [0.798, 0.932] | 0.888 [0.841, 0.929] | 0.852 [0.718, 0.967] |
| B1_clinical_forest | 0.896 [0.804, 0.964] | 0.835 [0.753, 0.908] | 0.892 [0.848, 0.932] | 0.778 [0.615, 0.922] |
| B2_image | 0.489 [0.382, 0.598] | 0.484 [0.446, 0.533] | 0.882 [0.847, 0.915] | 0.086 [0.016, 0.180] |
| B3_image_age | 0.850 [0.769, 0.920] | 0.742 [0.664, 0.821] | 0.880 [0.837, 0.920] | 0.605 [0.455, 0.754] |
| B4_image_clinical | 0.810 [0.724, 0.883] | 0.727 [0.647, 0.805] | 0.899 [0.862, 0.934] | 0.556 [0.397, 0.705] |
| B1_all_non_no_logistic | 0.900 [0.832, 0.959] | 0.869 [0.797, 0.931] | 0.886 [0.837, 0.928] | 0.852 [0.718, 0.967] |
| B1_all_non_no_forest | 0.893 [0.801, 0.962] | 0.827 [0.745, 0.902] | 0.890 [0.844, 0.931] | 0.765 [0.606, 0.912] |
| B1_no_fracture_logistic | 0.902 [0.834, 0.962] | 0.862 [0.792, 0.925] | 0.897 [0.853, 0.937] | 0.827 [0.692, 0.944] |
| B1_no_fracture_forest | 0.887 [0.790, 0.962] | 0.852 [0.771, 0.923] | 0.901 [0.855, 0.942] | 0.802 [0.646, 0.941] |

The two fracture sensitivity variants are shown for both B1 learners. [Per-fold thresholds and C values](binary_fold_details.csv),
[OOF predictions](binary_predictions.csv), [all binary metrics](binary_metrics.csv).

| Paired comparison | AUROC difference (95% CI) |
|---|---|
| B3_image_age minus B0_age | -0.090 [-0.162, -0.030] |
| B4_image_clinical minus B1_clinical_logistic | -0.095 [-0.181, -0.018] |
| B1_all_non_no_logistic minus B1_clinical_logistic | -0.004 [-0.011, 0.002] |
| B1_no_fracture_logistic minus B1_clinical_logistic | -0.002 [-0.015, 0.009] |
| B1_all_non_no_forest minus B1_clinical_forest | -0.003 [-0.007, 0.002] |
| B1_no_fracture_forest minus B1_clinical_forest | -0.009 [-0.031, 0.013] |

Paired intervals use the same sampled image IDs across the compared models and all repeats.
The primary image-added tests are B3−B0 and B4−B1 logistic; the other rows test fracture coding.
Fracture sensitivity: B1_all_non_no_logistic minus B1_clinical_logistic: -0.004 [-0.011, 0.002] (no clear AUROC change). B1_no_fracture_logistic minus B1_clinical_logistic: -0.002 [-0.015, 0.009] (no clear AUROC change). B1_all_non_no_forest minus B1_clinical_forest: -0.003 [-0.007, 0.002] (no clear AUROC change). B1_no_fracture_forest minus B1_clinical_forest: -0.009 [-0.031, 0.013] (no clear AUROC change).

### Beyond-age regression

R1 predicts Z-score from image features. R2 fits T-score against age within each training fold, then predicts
the remaining T-score residual from images. R3 compares age-only with image-plus-age T-score prediction.
Ridge alpha is tuned by inner 3-fold CV; the R2 age model is refitted inside each inner training split.
Training-mean baselines are included. Spearman is undefined for a constant-mean predictor.

| Model | Spearman (95% CI) | MAE (95% CI) |
|---|---|---|
| R1_z_image | 0.190 [0.062, 0.314] | 0.538 [0.490, 0.591] |
| Z_training_mean | undefined | 0.545 [0.493, 0.599] |
| R2_t_residual_image | 0.110 [-0.019, 0.232] | 0.360 [0.319, 0.404] |
| T_residual_training_mean | undefined | 0.356 [0.315, 0.399] |
| R3_t_age | 0.712 [0.609, 0.793] | 0.356 [0.315, 0.399] |
| R3_t_image_age | 0.724 [0.630, 0.801] | 0.355 [0.313, 0.400] |
| T_training_mean | undefined | 0.548 [0.492, 0.604] |

| Paired comparison | Metric | Difference (95% CI) |
|---|---|---|
| R1_z_image minus Z_training_mean | MAE | -0.006 [-0.035, 0.023] |
| R2_t_residual_image minus T_residual_training_mean | MAE | 0.004 [-0.013, 0.020] |
| R3_t_image_age minus R3_t_age | Spearman | 0.012 [-0.015, 0.043] |
| R3_t_image_age minus R3_t_age | MAE | -0.001 [-0.018, 0.016] |
| R3_t_age minus T_training_mean | MAE | -0.192 [-0.247, -0.132] |

[Regression predictions](regression_predictions.csv), [selected alphas](regression_fold_details.csv),
[all regression metrics](regression_metrics.csv).

### Cross-batch and within-batch sensitivity

Cross-batch models train on one entire batch and test on the other; C is tuned within the training batch only.
Within-batch rows are subgroup AUROCs from the frozen mixed-batch OOF predictions, so their training folds contain
both batches. N/OP/OS means normal/osteopenia/osteoporosis test-image counts.

| Analysis | Model | Train | Test | Test N / OP / OS | AUROC (95% CI) |
|---|---|---|---|---|---|
| cross_batch | B0_age | jpg | JPEG | 11/37/7 | 0.946 [0.869, 0.994] |
| cross_batch | B2_image | jpg | JPEG | 11/37/7 | 0.616 [0.438, 0.780] |
| cross_batch | B3_image_age | jpg | JPEG | 11/37/7 | 0.965 [0.902, 1.000] |
| cross_batch | B0_age | JPEG | jpg | 16/90/35 | 0.942 [0.899, 0.977] |
| cross_batch | B2_image | JPEG | jpg | 16/90/35 | 0.405 [0.254, 0.562] |
| cross_batch | B3_image_age | JPEG | jpg | 16/90/35 | 0.559 [0.415, 0.715] |
| within_batch_OOF | B0_age | mixed outer-train | JPEG | 11/37/7 | 0.945 [0.866, 0.993] |
| within_batch_OOF | B2_image | mixed outer-train | JPEG | 11/37/7 | 0.481 [0.306, 0.664] |
| within_batch_OOF | B3_image_age | mixed outer-train | JPEG | 11/37/7 | 0.923 [0.839, 0.983] |
| within_batch_OOF | B0_age | mixed outer-train | jpg | 16/90/35 | 0.941 [0.898, 0.977] |
| within_batch_OOF | B2_image | mixed outer-train | jpg | 16/90/35 | 0.463 [0.335, 0.595] |
| within_batch_OOF | B3_image_age | mixed outer-train | jpg | 16/90/35 | 0.802 [0.690, 0.899] |

[Batch sensitivity predictions](batch_sensitivity_predictions.csv) and [full result rows](batch_sensitivity.csv).

## 5. Plots

![ROC curves for B0, B2 and B3](roc_baselines.png)

Curves use each image's mean OOF probability across the three repeats; the table reports mean AUROC over repeats.

![True versus predicted Z-score](z_predicted_vs_true.png)

## 6. Limitations

The dataset is small and imbalanced (27 normal images); the class groups have sharply different age distributions.
Although exact duplicate groups were removed, unverified near duplicates may remain. The two processing batches
are highly distinguishable, and a learned image feature can therefore encode source style. QUS acquisition site,
device and protocol remain unknown. T-score-derived labels on knee radiographs do not establish a clinical diagnosis.
No independent site, temporal cohort or locked external test was evaluated. Bootstrap intervals reflect image sampling
conditional on these fixed folds and labels; they do not measure external generalization.

## 7. Open questions

Can the team obtain an independent cohort with age and batch balance, QUS device/site metadata, and acquisition dates?
Can a clinician validate the target definition and the unresolved near-duplicate review list before clinical claims?
What licence terms govern redistribution of the images and derived features?

Run context: Git `67e1d3a5dc7883956c346072b8e423c6a5575e29`; split commit `1443f98409189ba3605e469eb63180c369313714`;
configuration SHA-256 `0eb0ca87dde47c24f3771ba1f7f56ec6cab10d8e844c954e873decc6832e67c4`; Python 3.14.0, NumPy 2.5.5,
pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1,
openpyxl 3.1.5, Pillow 13.0.0, PyTorch 2.15.0+cpu,
torchvision 0.29.2+cpu.

Reproduce from the repository root in the configured Python environment with the frozen raw release and verified
ResNet weights available: `python scripts/baselines/run_all.py`. The command verifies the committed fold hash; it does
not regenerate or retune the folds. Patient-level predictions, processed arrays and plot PNGs are generated locally
and excluded from Git.
