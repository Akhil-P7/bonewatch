# D-01 clean-index rules

Source: data/raw/Osteoporosis_Knee_X-ray/patient details.xlsx, Sheet2; audit/D-01/manifest.csv and exact_duplicates.csv. Raw files are read-only.

- DEC-12: remove all 43 image paths in exact_duplicates.csv from the index; keep no exact SHA duplicates.
- Labels: normal=0; osteopenia and osteoporosis=1. Keep three-class label, T-score and Z-score as targets only.
- Batch: case-sensitive filename suffix JPEG or jpg.
- Yes/no workbook columns: trim, lowercase, map yes=1 and no=0; reject other tokens.
- Fracture history: apply the team's mapping in fracture_mapping.csv. Preserve fracture_raw; make ambiguous entries missing in fracture_any, set fracture_unknown=1, and preserve fracture_site. Models impute fracture_any=0 inside each training fold; fracture_unknown records ambiguity. The sensitivity variants code every non-no entry as 1 and remove fracture fields.
- BMI: recompute weight_kg/height_m^2 and flag absolute disagreement >0.1 BMI units. The supplied workbook BMI matches exactly.
- Age: retain and flag values <18 or >100; OS29=17 and OS27=107 are not corrected.
- Menopause age: numeric where present; missing_or_na=1 otherwise and not_applicable=1 for missing male entries. Unreported female values remain missing.
- Pregnancy count: numeric where present, with a missing indicator.
- Free-text occupation, eating habits and medical history: lowercase and collapse whitespace; do not infer clinical meaning from abbreviations or typos.
- Constant Site and Alcoholic fields remain in the index for provenance but are excluded from modeling. IDs, filenames, batch, Diagnosis, T-score, Z-score and derivatives are never predictors.

Build commit: 67e1d3a5dc7883956c346072b8e423c6a5575e29. Python 3.14.0; openpyxl 3.1.5.
