# LUMOS D-10 audit

## 1. Summary

Age alone gave AUROC 0.595 [0.550, 0.637] versus 0.94 in D-01. Age, sex and BMI together gave 0.734 [0.697, 0.770].

Station was recognizable from image statistics (0.985 [0.976, 0.993]). Class mix varied weakly by station in an image-level test. No cross-patient duplicates after visual review of all candidates (0 exact, 2 near-candidates rejected).

1616 images retained for audit. 1590 standard views from 801 patients are training-eligible. The released label region remains unresolved.

Reviewers assessed text on 90/90 and hardware on 89/90 sampled images.

## 2. Dataset identity

LUMOS, Shi et al., ACM MM 2025. Source and licence details are in [source.md](source.md). This audit covers the eight X-ray archives and clinical workbook. The CT collection is outside scope.

The clinical cohort contains 289 normal, 291 osteopenia and 223 osteoporosis patients. The corresponding imaged counts are 288, 290 and 223. The workbook records 648 female patients and 507 people aged 60–79. See [demographics by class](demographics_by_class.csv).

## 3. Audit results

| Audit ID | Check | Result | Evidence | Status |
|---|---|---|---|---|
| AU-37 | Source and licence | Public first Zenodo release, CC BY-NC 4.0. Exact download date unavailable. | [source.md](source.md) | Done |
| AU-38 | Label provenance | 803/803 released classes agree with t_value. Anatomical region unresolved. | [label_region_comparison.csv](label_region_comparison.csv) | Needs human |
| AU-39 | Body site | LSPINE on 1612/1616 headers. Visual lumbar findings: {'pending': 111, 'yes': 1}. | [visual_review.csv](visual_review.csv) | Needs human |
| AU-40 | Counts and linkage | 1616 X-rays / 801 imaged patients; 803 workbook rows. Source reports 1620 X-rays. Folders 442 and 600 have no images. | [linkage_report.csv](linkage_report.csv) | Problem found |
| AU-41 | Patient identifiers | Release patient ID joins folders and clinical rows. No identical clinical profiles under different IDs. | [identical_clinical_rows.csv](identical_clinical_rows.csv) | Done |
| AU-42 | Duplicates | No cross-patient duplicates after visual review of all candidates (0 exact, 2 near-candidates rejected). | [duplicate_summary.json](duplicate_summary.json) | Done |
| AU-43 | Image quality and shortcuts | Station AUROC 0.985 [0.976, 0.993]. All-image station/class p=0.0465. Text reviewed on 90/90 images. | [shortcut_probes.csv](shortcut_probes.csv) | Problem found |
| AU-44 | Clinical fields | All 803 profiled. Released T vs age -0.184 [-0.252, -0.112]. | [correlations.csv](correlations.csv) | Done |
| AU-45 | Image type | 1500 CR / 116 DX. Coded appearance: {'pending': 112}. | [image_type.json](image_type.json) | Needs human |

## 4. Findings for the decision log

No cross-patient duplicates after visual review of all candidates (0 exact, 2 near-candidates rejected). Both strict candidates were rejected by the project owner on the local page. Three exact pairs occur within patients. No duplicate cluster IDs were assigned. [Reviewer decisions](visual_review_decisions.csv).

Patient 312 images 3 and 4 are dynamic lateral views (flexion/extension), the only two images with header view NOT FOUND. Keep both in the manifest. The training rule drops those two, then retains the lowest numeric suffix for each standard patient/view regardless of label. It marks 24 additional repeated standard views. The cap also applies to patients whose two available images share a projection. [Per-patient coverage](adjudicated_views_per_patient.csv).

The clinical features allowlist comprises age, gender, ethnicity, height, weight and BMI. All DXA measurements remain unavailable to models as inputs. Use Osteoporosis for class, t_value for continuous T, and Z_L1-L4 as an explicitly regional secondary outcome. [Label evidence](label_provenance.md).

Privacy decisions 1 and 2 authorize aggregate presence counting. AccessionNumber, OperatorsName and temporal fields were discarded after counting. Only coded site/station identifiers enter the audit. Anonymization markers and release folder IDs were compared locally. Temporal values, names and device serials were never exported. The header scan covered all 1616 images. Raw DICOMs and visual review materials stay local. [Tag counts](privacy_counts.csv) and [resolutions](privacy_stop.csv).

## 5. Options and precision

Binary normal vs low BMD has 288 negative and 513 positive imaged patients. At assumed AUROC 0.80 the Hanley–McNeil approximate 95% interval is [0.770, 0.830] when each patient contributes one prediction. It omits variation from model fitting. A three-class outcome preserves osteopenia. Regression on released t_value retains severity. A secondary beyond-age analysis can use Z_L1-L4 with age as the comparator. The Z and released T regions can differ.

An AP-only analysis has 798 patients; lateral-only has 792. 789 have both, 9 only AP and 3 only lateral. Separate projection models or a patient-level combination are possible. For a future preregistration, use five patient-grouped folds over three repeats stratified jointly by class and majority station_code, then check per-fold projection coverage. No final splits were created.

Patient-grouped probes used five seed-42 folds and 2000 patient-cluster bootstrap resamples. AUROC (95% CI): age 0.595 [0.550, 0.637], sex 0.602 [0.559, 0.643], BMI 0.616 [0.576, 0.658], combined 0.734 [0.697, 0.770], image statistics 0.571 [0.533, 0.608]. The latter falls below 0.65. Manufacturer and model were each recognizable at AUROC 1.000. One site makes site prediction unestimable.

Station/class p=0.0465 on all images and p=0.3815 using the majority station per patient (alphabetic code breaks ties; all 801 patients have a single station). Manufacturer/class p=0.750, model/class p=0.584, adjudicated view/class p=0.995. Several acquisition characteristics and text categories were tested without multiplicity adjustment. The nominal image-level p=0.0465 is exploratory and counts correlated observations. [Patient sensitivity](station_by_patient.csv), [size and view](class_by_view_and_size.csv).

Released T vs age Spearman -0.184 [-0.252, -0.112] versus −0.74 in D-01. L1–L4 Z vs age 0.259 [0.195, 0.321] versus −0.24 for D-01 Z. T vs BMI 0.286 [0.220, 0.350]. The six regional comparisons use complete pairs and report their denominators. See [correlations](correlations.csv), [within-sex BMD/T concordance](dxa_consistency.csv) and [regional agreement](regional_agreement.csv).

### Visual observations and field of view
Akhil Pandey coded the offline review. Frequencies below use only yes/no responses within the seeded 30-per-class sample. Supplemental checkpoint images contribute only to the privacy list. Unanswered responses and uncertain judgments stay outside the denominators.
| Finding | Normal | Osteopenia | Osteoporosis | Exploratory p |
|---|---:|---:|---:|---:|
| burned_in_text | 16/30 (53.3%) | 14/30 (46.7%) | 15/30 (50.0%) | 0.932 |
| name | 1/30 (3.3%) | 0/30 (0.0%) | 0/30 (0.0%) | 1.000 |
| date | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | No variation |
| number | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | No variation |
| marker | 15/30 (50.0%) | 14/30 (46.7%) | 15/30 (50.0%) | 0.966 |
| other | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | No variation |
| implant_or_hardware | 7/30 (23.3%) | 2/30 (6.7%) | 4/29 (13.8%) | 0.185 |

Possible identifying text (release image IDs only): lumos_x_332_2, lumos_x_312_3, lumos_x_312_4.

The 90-image sample has limited power. Text types use all images reviewed for text as the denominator. Tests use Monte Carlo Fisher tests with 49,999 draws and no multiplicity adjustment.

The detector flagged 2/1,616 images (normal 0, osteopenia 2, osteoporosis 0). Both are patient 013, one AP and one lateral, at station_A. The owner confirmed the AP example on the local page. Its paired lateral is inferred from geometry. The rule requires CR/DX, height ≥550 mm and height/width ≥1.5. The flagged fields are approximately 761 mm high; all remaining fields are at most 434 mm. Repeated edge marks and horizontal brightness changes are recorded as supportive, nonspecific cues. A ruler was recorded for the known example. Image-level Fisher p=0.341; patient-level p=1.000. One positive patient precludes estimating a patient-held-out image-type recognition AUROC.

The local comparison sheet contains both detections and 20 seed-42 non-detections. This is a geometry screen with one visually confirmed positive; sensitivity to cropped or unusually scaled whole-spine acquisitions is unknown. Future options are to exclude the flagged acquisitions, to crop and validate a lumbar region, or to retain them and balance image_type where feasible. The two positives belong to one patient and cannot be distributed over five patient-disjoint test folds. No acquisition-type exclusion or cropping was applied.

Across sex/region groups, BMD and regional T are strongly rank-correlated yet have discordant pairs. [Pair counts and correlations](dxa_consistency.csv). Regional T vs age and Z vs age for all six definitions, plus released T vs age and BMI, are in [correlations.csv](correlations.csv). No released scalar Z exists. Thresholding L1–L4 T disagrees with 46/802 observed released classes; the six-region minimum disagrees with 131/802.

## 6. Open questions

Can the authors identify the scalar T/BMD region, DXA reference population, meaning/units of s_, and intended views for the two empty patient folders? Patient 442 is workbook row 443 (osteopenia, age 53, female); patient 600 is row 601 (normal, age 69, female). Two expected views each would account for the four missing files arithmetically. Both remain in clinical analyses. The individual X-ray/DXA interval is NOT FOUND. The authors state a maximum of six months.

## 7. Limitations and verification

The 2419 macOS sidecars stay in the source manifest and are excluded from every image count. The clinical profile includes plausibility checks; exact acquisition timing of nonidentical repeat images cannot be determined.

The derivative contains 1616 16-bit lossless PNGs, 1.783 GB including its manifest. The 20-image estimate was 1.899 GB. Free space at report generation was 10.79 GB. Full stored intensity range, rescale, polarity correction and area interpolation were applied without display windowing. [Size and disk guard](derivative_size.json).

Local contact sheets are in local_only/, including processed_orientation.png. The class-frequency table gives reviewed denominators and leaves unobserved frequencies blank. No masking was applied. Header stripping does not remove burned-in text. [Class-specific text frequencies](burned_in_by_class.csv) and [per-image observations](visual_review.csv).
