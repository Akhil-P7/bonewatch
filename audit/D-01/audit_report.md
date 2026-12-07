# D-01 dataset audit · AU-01 to AU-09

## 1. Summary

The frozen release has 239 knee radiograph JPEGs and 240 workbook participant records; N37 has no image.
All image filenames link to workbook IDs and recorded diagnoses agree with folder labels and T-score rules.
Eight byte-identical cross-label pairs remain unresolved; no images or labels were excluded or changed.
The 63 `.JPEG` files and 176 `.jpg` files have distinctly different dimensions and processing, yet both contain all classes.
Age alone predicts normal versus low BMD with mean 5-fold AUROC 0.946; this is a major cohort confound.
The licensed-use conflict and QUS acquisition site/device still require human clarification.

## 2. Dataset identity

Wani & Arora, Knee X-ray Osteoporosis Database, local V2, DOI 10.17632/fxjm8fb6mw.2.
The [source record](source.md) and bundled `data/raw/README.txt` disagree on use terms.
The [manifest](manifest.csv) freezes 241 files; [raw integrity](integrity.json) found 0 differences.

## 3. Audit results

| Audit ID | Check | Result | Evidence file | Status |
|---|---|---|---|---|
| AU-01 | Source and licence | Mendeley V2 lists CC BY 4.0. Bundled README restricts use to noncommercial research. | [source.md](source.md) | Needs human |
| AU-02 | Label provenance | Workbook formula: T <= -2.5 osteoporosis; -2.5 < T <= -1 osteopenia; T > -1 normal. QUS site, operator and model NOT FOUND. | [label_provenance.md](label_provenance.md) | Needs human |
| AU-03 | Image and measurement sites | All 9 sampled images appear frontal knee radiographs. QUS acquisition site: NOT FOUND. Cannot establish a knee/heel mismatch. | [site_review.csv](site_review.csv) | Needs human |
| AU-04 | Class counts | Normal/osteopenia/osteoporosis: 36/154/49 image files; 37/154/49 workbook IDs. Image imbalance 4.28:1; metadata imbalance 4.16:1. Matched folder/diagnosis disagreements: 0. | [class_counts.csv](class_counts.csv) | Problem found |
| AU-05 | Participant identifiers | 239 images link to 239 full recorded IDs. Workbook-only ID: N37. Class prefixes encode labels. Unique people cannot be established from these IDs alone. | [participant_summary.json](participant_summary.json) | Done |
| AU-06 | Exact and near-duplicates | 21 byte-identical groups; 8 exact pairs span labels. Combined screen flagged 5,251 pairs, 2,641 across labels. Embedding matches: 28. | [duplicate_summary.json](duplicate_summary.json) | Problem found |
| AU-07 | Image quality and shortcuts | Image-statistics AUROC: logistic 0.425, forest 0.557; age-only 0.946. Batch predicted from statistics at AUROC 1.000; 63 .JPEG all 1024x1024 RGB vs 176 larger .jpg. | [shortcut_probe.txt](shortcut_probe.txt) | Problem found |
| AU-08 | T-scores and tabular fields | 240 records, 0 missing T-scores, 0 mismatches to workbook rule and 0 to prompt cutoffs. Workbook-only ID N37. Age differs markedly by class. | [metadata_summary.json](metadata_summary.json) | Done |
| AU-09 | Image type | All 239 files decode as 8-bit JPEG; 0 DICOM. Resolution 1024–2660 wide x 1024–2660 high. 90 sampled images appear frontal knee radiographs; laterality varies. | [image_type_summary.json](image_type_summary.json) | Done |

### AU-07: Image quality, age and the extension batches

[Per-image measurements](image_stats.csv) and [class summaries](image_stats_by_class.csv) include dimensions, aspect ratio,
JPEG mode, bit depth, bytes, grayscale mean/SD and near-black border fraction. The border is the outer 5% of each image,
with near-black defined as intensity <= 16/255. The [30-per-class contact sheets](contact_sheet_index.csv) and
[visual notes](visual_review.md) show variable framing, markers, burned-in text and borders across all classes.
No class-exclusive visual artifact was established by this sample.

The [5-fold shortcut probe](shortcut_probe.txt) used stratified SHA-grouped folds (seed 42; exact duplicate pixels stay in
one fold). The logistic and random-forest image-statistics mean AUROCs are
0.425 and 0.557; neither exceeds the prompt's 0.65 flag.
The separate **age-only** logistic probe yields 0.946 AUROC.
Class median ages in the [demographic table](demographics_by_class.csv) are 35, 50 and 65 years, respectively.
This does not prove an image model uses age, but older appearance and age-correlated disease can confound evaluation.

The [batch comparison](image_stats_by_extension.csv) shows all 63 `.JPEG` files are 1024x1024 RGB;
the 176 `.jpg` files are larger (width 1994–2660) and include grayscale images.
Image statistics predict the extension batch with mean AUROC 1.000
for both probe models. The [batch class counts](batch_class_counts.csv) are `.JPEG` 12/44/7 and `.jpg` 24/110/42
(normal/osteopenia/osteoporosis). Extension alone is a weak/unstable normal-vs-low-BMD signal
(logistic mean AUROC 0.396).
The [workbook entry cross-tab](batch_provenance.csv) is exact: all `.JPEG` images map to literal diagnosis cells and all
`.jpg` images to formula cells. This supports distinct processing/workbook-entry batches, **not** collection dates:
no EXIF acquisition date was found. A model can identify batch style, even if these coarse statistics did not predict
diagnosis above 0.65 in the pooled release. Check performance within each batch and on a genuinely independent source
before interpreting clinical performance.

### AU-08 and AU-09 detail

The [profile](metadata_profile.csv) covers all 28 workbook columns with missing counts, type and range or category
frequencies. All 240 participants have numeric T-scores; [row-level checks](tscore_label_check.csv) show 0 recorded
diagnosis mismatches under either the workbook formula or the supplied cutoff convention. No score is exactly -1.0;
four are exactly -2.5. The workbook and supplied convention differ at -1.0. The [linkage check](metadata_summary.json)
finds N37 as the sole workbook-only ID, with no duplicate ID or multiple images per ID. Age and sex by class appear in
[demographics_by_class.csv](demographics_by_class.csv).

[Image-type counts](image_type_summary.json): all 239 files decode as JPEG, 134 RGB and 105 grayscale, at 8 bits per
channel. No DICOM files or acquisition dates are present. The bundled README calls them knee X-rays; the 90-file visual
sample is consistent with frontal radiographs. Side markers vary and laterality cannot be assigned to every file.
Original acquisition format and QUS measurement location remain NOT FOUND.

## 4. Findings that need a Decision_Log entry

- **AU-04:** The missing image for N37 changes the denominator: 36/154/49 image files versus 37/154/49 workbook rows.
- **AU-06:** 8 byte-identical pairs in 7 groups have conflicting labels.
  Resolve them before final label selection or evaluation; do not silently remove them.
- **AU-07:** Age-only AUROC 0.946 and the perfectly separable extension batches
  require age and batch sensitivity analyses. The extension groups also align exactly with literal versus formula
  diagnosis entry. Different acquisition dates are an unverified hypothesis.

## 5. Options for DEC-01, DEC-02 and DEC-03

- **DEC-02 label scheme:** Three recorded classes and numeric T-scores exist for all matched images, so three-class,
  binary normal-vs-low-BMD and T-score regression targets are technically constructible. The 36-image normal class,
  exact cross-label duplicates, unknown QUS measurement site and unverified literal-diagnosis rule limit each choice.
- **DEC-03 split:** Participant IDs map one-to-one to images but do not protect against identical images under different
  IDs. Group by exact SHA at minimum, then review near-duplicate candidates before choosing broader clusters.
  An [illustrative 20% group-safe split](illustrative_split.csv) has 7/31/10
  test images (normal/osteopenia/osteoporosis), 48 total and 0 cross-split exact SHA groups.
  It is a simulation, not a locked test set. At AUROC 0.80, Hanley–McNeil SE is
  0.076; the approximate 95% interval is
  0.651–0.949,
  assuming independent correctly labeled cases ([calculation](split_precision.json)).
- **DEC-01 operating threshold:** A binary classifier would need an application-specific probability threshold,
  chosen on development data. T-score regression could use numeric cutoffs, but the -1.0 boundary and QUS protocol
  need confirmation. The audit does not select a threshold.

## 6. Open questions for the team

Can the depositor reconcile identical images with conflicting diagnoses and provide N37's image? Which licence terms
govern redistribution? What QUS device, site, operator and protocol generated the T-scores? Were the two extension
batches collected at different times or merely exported differently? Are acquisition dates and source DICOMs available?

## 7. Limitations

The shortcut probes use simple image summaries, not learned pixels; their fold AUROCs are descriptive on a small,
imbalanced, internally duplicated release. The batch separability is obvious from dimensions and does not by itself
establish label leakage. Contact-sheet review does not determine every image's view or laterality. The broad near-duplicate
screen produces candidate pairs, not verified patient matches. No label source was chosen and no image excluded.
