# AU-38 · Label provenance

Source: data/raw/LUMOS/lumos_clinical_data.xlsx, sheet meta; threshold definitions in data/raw/LUMOS/README.md.
Osteoporosis is the supplied classification label. Applying the README thresholds to t_value gives its class
on every clinical row. At exactly -1.0 the README assigns normal; at -2.5 it assigns osteoporosis. The D-01
workbook applies a different convention at -1.0. See label_boundaries.csv for observed boundaries.

The six regional measurements, regional minimum and regional mean are distinct hypotheses.
label_region_comparison.csv reports missing values separately, exact numeric disagreements (absolute tolerance
1e-8), four-decimal precision comparisons, and categorical disagreements. label_check.csv retains all
patients. No tested regional rule exactly reproduces the class. The anatomical region defining the scalar
ground truth is NOT FOUND. Decision from project owner: use Osteoporosis for classification and t_value as the
continuous T target. Leave the anatomical region unresolved. No regional substitution.

Inference: the released t_value can be reconstructed to four-decimal precision from the scalar bmd using (bmd
- 1.114) / 0.120. Numerical agreement does not identify the DXA reference population or prove how the source
software computed it. DXA manufacturer and reference population: NOT FOUND in the local release documentation.

Exact definition and units of the s_ prefix: NOT FOUND in the README. The ACM full text could not be
retrieved. The authors' project page lists area among the regional variables without explicitly mapping it to
s_. The ratio comparison in area_check.csv is indirect evidence only. Treat all such measurements as
DXA-derived and unavailable as predictors.
