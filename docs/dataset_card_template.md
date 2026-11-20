# Dataset card: D-xx <name>

Copy to `data/cards/D-xx.md` and fill in as the audit progresses. Refer to workbook rows (Dataset_Audit AU-xx).

## Summary
One paragraph: what it is, why we use it, intended use in BoneWatch.

## Source and licence
URL, DOI, version, date downloaded, licence, citation text. Local mirror location and checksum.

## Collection
Where and when collected, device, population (age, sex mix), inclusion criteria.

## Labels
Who or what produced the label, with which instrument, at which body site, which classes and thresholds.
State plainly if the label site differs from the image site.

## Contents
Number of images / rows, classes and counts, image size range, file layout, patient IDs (yes/no).

## Audit results
Duplicates and near-duplicates (threshold used, clusters), label conflicts, shortcut cues (text, markers, borders),
numeric fields present. Link Dataset_Audit rows.

## Splits
File `data/splits/D-xx_<tag>.csv`, grouping used, seed, test-set hash from the `.json` manifest.

## Known issues and limitations
What could mislead a model or a reader.

## Use in the papers
Which claims (C-xx) rely on this dataset.
