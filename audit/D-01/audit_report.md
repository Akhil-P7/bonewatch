# D-01 audit · Checkpoint 2

## Summary

The 239 images have 217 unique SHA-256 digests.
8 byte-identical pairs carry different diagnoses across
7 groups.
All images match workbook IDs. Matching IDs and labels can still describe identical pixels.
The [priority review list](exact_cross_label_pairs.csv) identifies every exact conflict.

## Dataset identity

Wani & Arora, Knee X-ray Osteoporosis Database, V2, DOI 10.17632/fxjm8fb6mw.2.
The [source record](source.md) and bundled README give conflicting usage terms.
The [frozen manifest](manifest.csv) covers all 241 files.
[Final integrity check](integrity.json) found 0 differences.

## Audit results

| Audit ID | Check | Result | Evidence file | Status |
|---|---|---|---|---|
| AU-01 | Source and licence | Mendeley V2 lists CC BY 4.0. Bundled README restricts use to noncommercial research. | [source.md](source.md) | Needs human |
| AU-02 | Label provenance | QUS T-scores. Sheet2!AB65:AB241 classifies T ≤ −2.5 as osteoporosis, −2.5 < T ≤ −1 as osteopenia, T > −1 as normal. Operator and device model: NOT FOUND. | [label_provenance.md](label_provenance.md) | Needs human |
| AU-03 | Image and measurement sites | All 9 sampled images appear frontal knee radiographs. QUS acquisition site: NOT FOUND. Cannot establish a knee/heel mismatch. | [site_review.csv](site_review.csv) | Needs human |
| AU-04 | Class counts | Normal/osteopenia/osteoporosis: 36/154/49 image files; 37/154/49 workbook IDs. Image imbalance 4.28:1; metadata imbalance 4.16:1. Matched folder/diagnosis disagreements: 0. | [class_counts.csv](class_counts.csv) | Problem found |
| AU-05 | Participant identifiers | 239 images link to 239 full recorded IDs. Workbook-only ID: N37. Class prefixes encode labels. Unique people cannot be established from these IDs alone. | [participant_summary.json](participant_summary.json) | Done |
| AU-06 | Exact and near-duplicates | 21 byte-identical groups; 8 exact pairs span labels. Combined screen flagged 5,251 pairs, 2,641 across labels. Embedding matches: 28. | [duplicate_summary.json](duplicate_summary.json) | Problem found |

[Class-count comparison](class_counts.csv) · [Participant linkage](participant_map.csv) · [Body-site
evidence](site_metadata.txt) · [Nine sampled radiographs](site_sample.png).
The team's first published comparison matches the workbook counts. The second matches neither source.

## Findings for the decision log

- AU-04: N37 has a metadata row and no corresponding image in the verified release. Preserve the separate
  metadata and image denominators.
- AU-06: 43 image files belong to 21 exact groups. Of
  23 exact pairs, 8 have conflicting labels. A class-prefixed ID
  split alone can place identical files on both sides of an evaluation.
- AU-01: obtain clarification of the two usage statements before deciding what may be redistributed.

## Evidence for DEC-01, DEC-02 and DEC-03

Numeric QUS scores, recorded classes and image linkage exist. The original measurement protocol and rules for
literal diagnoses remain unverified. The team can use the later numeric audit to compare candidate label schemes
and operating thresholds.
For split design, exact SHA groups are a minimum grouping constraint. Compare grouping by recorded ID plus
verified image matches after reviewing candidates. No disposition or split has been selected.

## Open questions

Can the depositor reconcile identical images under different diagnoses, supply the image for N37, and
confirm the QUS site, operator, device model, and use terms?
Record review outcomes for candidate pairs before accepting any additional grouping links.

## Limitations and review material

All 28,441 unordered pairs were compared. A pair enters the candidate set if its SHA-256
matches, either 64-bit hash is within 8 bits across original and mirrored orientations,
or cosine similarity reaches 0.95 on ImageNet ResNet-50 average-pool features.
Embedding check: Completed on CPU; see embedding_environment.json. 28 pairs reached the cosine threshold;
2 were additional to the hash and exact-match criteria.
5,080 candidates met only the dHash threshold, 56 only pHash, and 113 both.
All 5,251 candidate pairs have different recorded IDs. The graph has
9 components including singletons, 3
with multiple images, and 141 images in the largest.
**Inference:** eight bits is a broad review threshold on this release. Transitive chains and similar framing can
create large components. Prioritize exact matches and agreement between methods for review.
Visual review covers a sample and does not establish patient identity.

[Hamming distribution](hamming_distances.png) · [Candidate pairs](near_dup_pairs.csv) · [Candidate
clusters](near_dup_clusters.csv) · [Top 50 pair index](review_top50.csv).
PNG sheets and the large candidate CSV are generated locally with `python scripts/audit/run_all.py` in the
project environment. For the CPU embedding pass, install the torch and torchvision versions listed in
embedding_environment.json and place its digest-verified official weight file in
`audit/D-01/.runtime/resnet50-11ad3fa6.pth`. Local-only images, weights and the large candidate list stay out of Git.

![Exact conflicts](exact_conflicts_01_08.png)

![Review pairs 1–10](pairs_01_10.png)

![Review pairs 11–20](pairs_11_20.png)

![Review pairs 21–30](pairs_21_30.png)

![Review pairs 31–40](pairs_31_40.png)

![Review pairs 41–50](pairs_41_50.png)
