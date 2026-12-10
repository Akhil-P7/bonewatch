# BoneWatch image records

Each image belongs to a single dataset and release patient ID. The common keys are `image_id`, `patient_id`, `dataset`, `body_site`, `view`, `label_bin` (0 normal, 1 low BMD), `age`, `sex` and `bmi`. The D-01 adapter uses its own audited image path and participant mapping. D-10 evaluation groups all views by release patient ID.

`LumosRecords(proc_dir, meta_dir, audit_dir, zip_dir=None, training_only=False)` returns one record on indexing. `record(image_id, original=True)` decodes one full-resolution DICOM in memory. The default image is a two-dimensional float32 array with long side 1024, bone bright, scaled to [0, 1] by the stored bit range. No display window is applied. Pixel spacing is (row mm, column mm), adjusted for the realized resize, or None when unavailable. The PNG contains no DICOM header.

All 1,616 images are accessible for audit. For training, dynamic lateral images are ineligible. Among the standard images of each patient and view, the lowest numeric image suffix wins regardless of label. `view_variant` and `drop_for_training` retain that decision. `data.knee.load_records` returns a lazy path index and defaults to training-eligible rows for D-10.

D-10 records also carry a coded manufacturer, three-class integer `label3` (0 normal, 1 osteopenia, 2 osteoporosis), `t_score` from released t_value, and `bmd` from released bmd. `dxa_region` is "NOT FOUND" for the released scalars. `z_score` is the regional Z_L1-L4 value, with missing values represented by NaN. Its `z_region` is "L1-L4 (regional; may differ from the region behind t_value for some patients)". The regional Z score is a secondary outcome.

Use the `features` mapping for tabular model inputs. It projects exactly age, gender, ethnicity, height, weight and BMI. The remaining clinical measurements, labels, source/geometry keys and identifiers stay outside that mapping. For all 803 clinical records, including patients without images, use the release workbook and the same feature projection.

D-10 image records have image_available=True. The linkage table keeps the two clinical-only patients with image_available=False. The image_type field is standard_lumbar or full_spine from the audited acquisition geometry. This field is supplied as audit metadata.
