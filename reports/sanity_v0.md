# v0 sanity controls

Maximum absolute feature differences in five seeded rows: {"OS18": 0.0, "OP10": 0.0, "N18": 0.0, "OS45": 0.0, "OP150": 0.0}
- Age from image (Spearman): 0.283 [95% CI 0.152, 0.409]
- Sex from image (AUROC): 0.766 [95% CI 0.696, 0.829]
- Shuffled training labels (AUROC): 0.508 [95% CI 0.396, 0.618]
- Age-only low BMD (AUROC): 0.939 [95% CI 0.902, 0.971]

First frozen repeat, image-level percentile bootstrap. Age-only AUROC is a disease reference. Sex and age controls have different targets.

No bug found in these checks.
