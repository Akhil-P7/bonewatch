# LUMOS README notes

Source: data/raw/LUMOS/README.md (checksum in md5_results.csv).

- Dataset Overview reports 803 patients, 1,620 lumbar radiographs in AP or lateral views and 280 CT scans. The
authors describe the DICOMs as anonymized. The inventory counts files; de-identification and view assignment
await inspection.
- The clinical workbook contains demographics, body measurements, DXA quantities and class labels. The README
defines class 0 (normal) for T >= -1.0, class 1 (osteopenia) strictly between -2.5 and -1.0, and class 2
(osteoporosis) for T <= -2.5. The DXA region used for the class is NOT FOUND in that rule.
- Repository Structure describes numbered patient folders containing numbered image files, with CT series
separate. Case on disk is preserved in manifest.csv.
- Repository Structure gives a filename correction: lumos_x_741_670_dcm.zip represents the 741-770 range. The
original filename is preserved. archive_counts.csv records the first and last observed folders.
- License names CC BY-NC 4.0. Citation requests credit to Shi et al., ACM MM 2025, DOI
10.1145/3746027.3758282.
