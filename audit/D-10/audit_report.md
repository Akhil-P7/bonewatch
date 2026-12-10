# D-10 interim audit



## DICOM privacy review



Institution-level field approved by project owner. Report presence counts; represent institution and station by anonymous codes. Discard original values.

Privacy decision 2: AccessionNumber, OperatorsName and all acquisition/study/series/content dates and study time are discarded after aggregate presence counting. No temporal comparison for repeat acquisitions. No image or header uploaded. Local review outputs stay in local_only/.

Scanned all 1616 eligible image headers after sidecar filtering. See privacy_counts.csv. Counts refer to images with at least one nonblank component. Multiple values within an image count once.

Person-level checks compare case-insensitive anonymization markers after separator normalization (anon, anonymous, anonymized, anonymised, unknown, NA, none, removed, redacted, deidentified), the release folder ID, and for patient name/ID fields the numeric folder ID. An all-zero birth date is a placeholder. Birth date is person-level. Other dates and study time are presence-only. No reverse mapping or original identifying attribute values are saved.

Temporal fields present: StudyDate, SeriesDate, AcquisitionDate, ContentDate, StudyTime.

Header privacy gate passed.

## Checkpoint 2

Matched 801 patients to 1616 archived X-rays. Header modalities: {'CR': 1500, 'DX': 116}. LSPINE is recorded on 1612 images. Header view counts: {'AP': 814, 'lateral': 800, 'NOT FOUND': 2}. Visual site/view review is pending in local_only/checkpoint2.html.

Decoded-pixel SHA-256 found 3 identical pairs, including 0 across patients. Among 1,304,083 cross-patient pairs, 2 met both 64-bit Hamming thresholds (at most six for each). See exact_pixel_pairs.csv and near_candidates.csv. Perceptual candidates require local visual confirmation. No patient or image was excluded.

Hashes use 256 px grayscale renderings, rescale slope sign and MONOCHROME1 polarity, with 1st/99th percentile clipping. Exact comparisons require matching shape, sample type and SHA-256 of decoded little-endian pixel bytes. Pair ranking uses total distance, then the larger distance, pHash and manifest order.

See extra_image_summary.csv for all eight patients with three or four images. Repeated views with differing pixels do not establish whether a repeat exposure or a second export took place. Acquisition timing is unavailable under privacy decision 2.

Header-based batch counts: 1 coded site(s), 4 coded stations. Image-level contingency tables are in class_by_scanner.csv. Paired views from a patient are correlated; these descriptive chi-square tests do not establish patient-level independence or model reliance. Task 7 probes and burned-in text frequency by class follow the review checkpoint. No masking applied.
