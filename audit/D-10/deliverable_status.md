# D-10 deliverables at resume and closeout

The resume point was commit `10e790f`. The working tree already contained additional results, and the offline Task 7 selections were present. C: had 10.79 GB free at inspection. “Partial” describes the available evidence or coverage. Unanswered review fields remain unreviewed.

| Deliverable | At resume | Closeout evidence |
|---|---|---|
| manifest.csv, tree.txt, readme_notes.md, environment.txt, archive_counts.csv, checkpoint1.json | Complete baseline inventory; manifest partial for adjudicated type | 2,419 sidecars and 1,616 DICOMs; release IDs match header and derivative manifests. |
| md5_results.csv | Complete at checkpoint 1 | All ten raw files rehashed successfully at closeout. |
| source.md, workbook_schema.json, label_check.csv, label_boundaries.csv, label_region_comparison.csv, label_provenance.md, area_check.csv | Complete | Released classes agree with t_value on 803/803 rows. The scalar anatomical region and definition of s_ remain open. |
| counts.csv, views_per_patient.csv, linkage_report.csv, images_per_patient.csv, missing_images.csv, patient_ids.txt, identical_clinical_rows.csv, open_questions.md | Complete | 803 clinical IDs; 801 with images. Header-only and adjudicated view counts have separate files. |
| closest30.csv, exact_pixel_pairs.csv, near_candidates.csv, hamming_distribution.csv, extra_image_pairs.csv, extra_image_summary.csv | Complete | Two strict cross-patient candidates. Source-level view columns preserve the original header classification. |
| duplicate_summary.json, duplicate_pairs.csv, pair_review.csv, visual_review_decisions.csv | Complete for duplicate decisions; review attribution partial | Both near-candidates rejected. Decisions and Task 7 reviewer recorded. |
| header_summary.json, site_sample.csv, site_visual_review.csv, privacy_counts.csv, privacy_stop.csv | Complete for headers; partial for appearance | 1,616 headers screened. Partial body-site judgments are retained and distinguished from header evidence. |
| dicom_metadata.csv, class_by_scanner.csv, class_by_view_and_size.csv, pixel_signatures.csv | Complete for original header checks; image_type missing | 1,616 distinct image IDs with technical data. Majority-station test in station_by_patient.csv. |
| visual_review.csv, burned_in_by_class.csv, local_only/task7.html, class and checkpoint contact sheets | Review selections existed; summaries partial | All coded selections ingested. Burned-in text reviewed on 90/90 sampled images; hardware yes/no on 89/90. Additional appearances remain partial by design. |
| visual_findings_by_class.csv, possible_identifying_text.csv | Missing | Per-field denominators, percentages and tests; possible identifying text listed by release ID only. |
| image_type_evidence.csv, image_type_counts.csv, image_type_tests.csv, image_type_sheet_index.csv, local_only/full_spine_comparison.png | Missing | 1,616 geometry screens. Both detections and 20 comparison negatives included. Only one positive confirmed visually. |
| shortcut_probes.txt, shortcut_probes.csv, out-of-fold predictions | Partial | Includes acquisition type. 1,590 eligible views, 801 patient groups. Lossless predictions in probe_predictions.csv.gz. Rare-type and single-site AUROCs unestimable. |
| clinical_profile.csv, demographics_by_class.csv, correlations.csv, dxa_consistency.csv, regional_agreement.csv, local_only/demographics.png | Complete | Checked 52 columns and independently recomputed all 14 Spearman point estimates against the workbook. |
| image_type.json | Missing | CR/DX header evidence for every image. Conventional appearance field was unreviewed. |
| processed_manifest.csv (both copies), derivative_size.json, data/processed/D-10_1024/ | Complete after verification | All 1,616 PNG SHA-256 values verified; PNG regeneration skipped. |
| local_only/processed_orientation.png | Missing | Twelve derivative previews covering both projections in all three classes. Original-versus-processed polarity tested in both photometric modes. |
| adjudicated_views_per_patient.csv, precision.json, audit_report.md, workbook_rows.csv, registry_update.csv | Missing or partial (checkpoint report) | AU-37 through AU-45 each have evidence and status. Registry export leaves verdict open. |
| src/data/lumos_loader.py, src/data/schema.md, tests/test_lumos_loader.py, tests/test_d10_privacy.py | Partial | Full-resolution and processed loaders, allowed features, training cap, image type, polarity, and local-only boundary tested. |
| scripts/audit_D10/run_all.py, audit tag | Partial driver; final tag missing | Default driver now runs through synthesis and raw integrity verification. Optional checkpoint arguments remain available. |
