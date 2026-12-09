# LUMOS readiness before audit

Local inspection on 2026-12-10. Only directory metadata was read.

- C: has 2,866,290,688 bytes free (2.87 GB). Budget: approximately 2 GB for processed images plus 3 GB free. Shortfall: 2.13 GB.
- pydicom: missing from the project virtual environment.

## Files

| Relative to data/raw/LUMOS | Size (bytes) |
|---|---:|
| lumos_clinical_data.xlsx | 292,055 |
| README.md | 2,418 |
| zips/lumos_x_001_280_dcm.zip | 4,293,024,074 |
| zips/lumos_x_281_540_dcm.zip | 3,804,682,295 |
| zips/lumos_x_541_670_dcm.zip | 1,862,933,204 |
| zips/lumos_x_671_740_dcm.zip | 996,748,178 |
| zips/lumos_x_741_670_dcm.zip | 417,374,507 |
| zips/lumos_x_771_780_dcm.zip | 141,144,126 |
| zips/lumos_x_781_790_dcm.zip | 152,152,405 |
| zips/lumos_x_791_803_dcm.zip | 181,910,118 |

The range in the supplied filename lumos_x_741_670_dcm.zip runs backwards. Confirm its coverage during the audit.
