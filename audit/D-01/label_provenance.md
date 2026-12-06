# AU-02 · Label provenance

`data/raw/README.txt:12` attributes the score to quantitative ultrasound and the diagnosis to the T-score. The Mendeley V2 Description agrees (see source.md). The bundle includes one README and a workbook; no acquisition paper or separate protocol appears in manifest.csv.

QUS operator, manufacturer/model, anatomical measurement site and acquisition protocol: **NOT FOUND** (README.txt:1–29; Mendeley Description; workbook headers in metadata_headers.csv). The contributor names do not establish who made the measurements.

Worksheet `Osteoporosis_Knee_X-ray/patient details.xlsx`, Sheet2, W=T-score Value, AB=Diagnosis. 177 formula cells (first AB65, last AB241); 63 literal diagnoses. Formula patterns after normalizing row references:

- 177 cells: `=IF(W[row]<=-2.5,"osteoporosis",IF(AND(W[row]>-2.5,W[row]<=-1),"osteopenia", "normal"))`

For the observed formula, osteoporosis is T ≤ −2.5, osteopenia is −2.5 < T ≤ −1, and normal is T > −1. The rule used to enter the literal diagnoses is **NOT FOUND**. The formula describes the workbook implementation.
