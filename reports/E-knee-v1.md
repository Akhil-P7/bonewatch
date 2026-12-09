# Knee v1

## v0 sanity controls

Maximum absolute feature differences in five seeded rows: {"OS18": 0.0, "OP10": 0.0, "N18": 0.0, "OS45": 0.0, "OP150": 0.0}
- Age from image (Spearman): 0.283 [95% CI 0.152, 0.409]
- Sex from image (AUROC): 0.766 [95% CI 0.696, 0.829]
- Shuffled training labels (AUROC): 0.508 [95% CI 0.396, 0.618]
- Age-only low BMD (AUROC): 0.939 [95% CI 0.902, 0.971]

First frozen repeat, image-level percentile bootstrap. Age-only AUROC is a disease reference. Sex and age controls have different targets.

No bug found in these checks.

## Held-out results

Mean over three pooled repeats, paired image-level percentile bootstrap 95% intervals.

| Model | AUROC | Balanced accuracy | Sensitivity | Specificity | AUROC difference vs A0 |
|---|---|---|---|---|---|
| A0 | 0.938 [0.902, 0.970] | 0.834 [0.759, 0.900] | 0.890 [0.844, 0.929] | 0.778 [0.631, 0.906] | 0.000 [0.000, 0.000] |
| K1 | 0.517 [0.441, 0.594] | 0.523 [0.480, 0.572] | 0.909 [0.884, 0.936] | 0.136 [0.053, 0.229] | -0.422 [-0.504, -0.337] |
| K2 | 0.529 [0.440, 0.616] | 0.502 [0.466, 0.544] | 0.917 [0.889, 0.943] | 0.086 [0.022, 0.167] | -0.409 [-0.504, -0.316] |
| K3-224 | 0.931 [0.889, 0.966] | 0.850 [0.769, 0.917] | 0.897 [0.852, 0.938] | 0.802 [0.646, 0.933] | -0.008 [-0.016, -0.001] |
| K3-448 | 0.926 [0.886, 0.962] | 0.810 [0.722, 0.885] | 0.903 [0.859, 0.942] | 0.716 [0.544, 0.861] | -0.013 [-0.023, -0.004] |

## Early stopping

- K1: early stopping selected epochs 1-4 across all 15 outer folds (epoch 1: 8, epoch 2: 4, epoch 3: 2, epoch 4: 1).
- K2: early stopping selected epochs 1-4 across all 15 outer folds (epoch 1: 8, epoch 2: 4, epoch 3: 1, epoch 4: 2).

## Stopping rule

Stop D-01 image development. Keep the knee model as a demonstrator until OAI.

## Limits and reuse

27 normal records, batch-identifiable images, uncertain QUS acquisition site and internal evaluation only. The D-10 loader needs its own field mapping, dataset config, manifest and frozen folds. The training loop, backbone factory, evaluation and flags accept the shared schema.

## Model card correction

The model card was amended after the Colab run to document two false alarms among three normal training examples. Corrected card SHA-256: 7094947e2130b46dde9e8b4842f92c0c6cdcce3e700687bb8eb2077d02e7f64d.
