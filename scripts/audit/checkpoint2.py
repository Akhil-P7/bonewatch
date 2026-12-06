"""Recheck the raw files and assemble the six authorized workbook rows and review report."""

import csv
import json

from task00_inventory import OUT, file_digest
from task04_class_counts import write_csv


def read_rows(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_raw(raw):
    rows = read_rows("manifest.csv")
    expected = {r["relative_path"]: (int(r["size_bytes"]), r["sha256"]) for r in rows}
    actual = {p.relative_to(raw).as_posix(): (p.stat().st_size, file_digest(p)) for p in raw.rglob("*") if p.is_file()}
    mismatches = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    result = dict(
        files_rehashed=len(actual),
        frozen_manifest_rows=len(rows),
        sha256_of_manifest=file_digest(OUT / "manifest.csv"),
        differences=mismatches,
    )
    (OUT / "integrity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if mismatches:
        raise ValueError("Raw-file integrity check failed; see integrity.json")


def publish_checkpoint():
    def evidence(name):
        return json.loads((OUT / name).read_text(encoding="utf-8"))

    d = evidence("duplicate_summary.json")
    if d["resnet50"].startswith("Completed"):
        versions = evidence("embedding_environment.json")
        env_path = OUT / "environment.txt"
        heading = "\n[ResNet-50 CPU worker]\n"
        base = env_path.read_text(encoding="utf-8").split(heading)[0]
        details = "\n".join(f"{name}=={versions[name]}" for name in ("torch", "torchvision", "pillow", "numpy"))
        env_path.write_text(base + heading + details + "\n", encoding="utf-8")
    c = evidence("class_count_summary.json")
    p = evidence("participant_summary.json")
    integrity = evidence("integrity.json")
    classes = read_rows("class_counts.csv")
    counts = "/".join(r["folder_images"] for r in classes)
    meta = "/".join(r["metadata_rows"] for r in classes)
    missing = ", ".join(p["ids_without_image"])
    review = read_rows("site_review.csv")
    checks = [
        (
            "Source and licence",
            "Mendeley V2 lists CC BY 4.0. Bundled README restricts use to noncommercial research.",
            "source.md",
            "Needs human",
        ),
        (
            "Label provenance",
            "QUS T-scores. Sheet2!AB65:AB241 classifies T ≤ −2.5 as osteoporosis, "
            "−2.5 < T ≤ −1 as osteopenia, T > −1 as normal. Operator and device model: NOT FOUND.",
            "label_provenance.md",
            "Needs human",
        ),
        (
            "Image and measurement sites",
            f"All {len(review)} sampled images appear frontal knee radiographs. "
            "QUS acquisition site: NOT FOUND. Cannot establish a knee/heel mismatch.",
            "site_review.csv",
            "Needs human",
        ),
        (
            "Class counts",
            f"Normal/osteopenia/osteoporosis: {counts} image files; {meta} workbook IDs. "
            f"Image imbalance {c['folder_image_imbalance']:.2f}:1; "
            f"metadata imbalance {c['metadata_row_imbalance']:.2f}:1. "
            f"Matched folder/diagnosis disagreements: {c['folder_vs_recorded_diagnosis_disagreements']}.",
            "class_counts.csv",
            "Problem found",
        ),
        (
            "Participant identifiers",
            f"{p['images_matched_to_exactly_one_row']} images link to "
            f"{p['distinct_linked_ids']} full recorded IDs. Workbook-only ID: {missing}. "
            "Class prefixes encode labels. Unique people cannot be established from these IDs alone.",
            "participant_summary.json",
            "Done",
        ),
        (
            "Exact and near-duplicates",
            f"{d['exact_groups']} byte-identical groups; {d['exact_cross_label_pairs']} "
            f"exact pairs span labels. Combined screen flagged {d['candidate_pairs']:,} pairs, "
            f"{d['cross_label_pairs']:,} across labels. Embedding matches: {d['embedding_matches']}.",
            "duplicate_summary.json",
            "Problem found",
        ),
    ]
    columns = (
        "Audit ID",
        "Dataset",
        "Check #",
        "Check",
        "Result",
        "Evidence (file / notebook link)",
        "Status",
        "Owner",
        "Date",
    )
    write_csv(
        "workbook_rows.csv",
        columns,
        [
            dict(
                zip(
                    columns,
                    (f"AU-{i:02}", "D-01", i, name, result, "audit/D-01/" + path, status, "", "2026-12-06"),
                    strict=True,
                )
            )
            for i, (name, result, path, status) in enumerate(checks, 1)
        ],
    )
    registry = {
        "Size (as reported)": f"{d['images']} images; {p['record_count']} participant records",
        "Patient IDs?": "Yes, class-prefixed workbook IDs; identical images appear under different IDs",
        "Licence / access": "Public download; CC BY 4.0 on page; research-only restriction in README; clarify",
        "Local path / version / hash": f"data/raw/; V2; manifest SHA-256 {integrity['sha256_of_manifest']}",
        "Audit status": "Checkpoint 2: AU-01–AU-06 reviewed",
        "Notes": "See audit/D-01/audit_report.md",
    }
    write_csv("registry_update.csv", tuple(registry), [registry])
    table = "\n".join(f"| AU-{i:02} | {a} | {b} | [{f}]({f}) | {s} |" for i, (a, b, f, s) in enumerate(checks, 1))
    gallery = "\n\n".join(
        f"![Review pairs {start}–{start + 9}](pairs_{start:02}_{start + 9:02}.png)" for start in range(1, 51, 10)
    )
    (OUT / "audit_report.md").write_text(
        f"""# D-01 audit · Checkpoint 2

## Summary

The {d["images"]} images have {d["unique_image_digests"]} unique SHA-256 digests.
{d["exact_cross_label_pairs"]} byte-identical pairs carry different diagnoses across
{d["exact_cross_label_groups"]} groups.
All images match workbook IDs. Matching IDs and labels can still describe identical pixels.
The [priority review list](exact_cross_label_pairs.csv) identifies every exact conflict.

## Dataset identity

Wani & Arora, Knee X-ray Osteoporosis Database, V2, DOI 10.17632/fxjm8fb6mw.2.
The [source record](source.md) and bundled README give conflicting usage terms.
The [frozen manifest](manifest.csv) covers all {integrity["files_rehashed"]} files.
[Final integrity check](integrity.json) found {len(integrity["differences"])} differences.

## Audit results

| Audit ID | Check | Result | Evidence file | Status |
|---|---|---|---|---|
{table}

[Class-count comparison](class_counts.csv) · [Participant linkage](participant_map.csv) · [Body-site
evidence](site_metadata.txt) · [Nine sampled radiographs](site_sample.png).
The team's first published comparison matches the workbook counts. The second matches neither source.

## Findings for the decision log

- AU-04: {missing} has a metadata row and no corresponding image in the verified release. Preserve the separate
  metadata and image denominators.
- AU-06: {d["images_in_exact_groups"]} image files belong to {d["exact_groups"]} exact groups. Of
  {d["exact_pairs"]} exact pairs, {d["exact_cross_label_pairs"]} have conflicting labels. A class-prefixed ID
  split alone can place identical files on both sides of an evaluation.
- AU-01: obtain clarification of the two usage statements before deciding what may be redistributed.

## Evidence for DEC-01, DEC-02 and DEC-03

Numeric QUS scores, recorded classes and image linkage exist. The original measurement protocol and rules for
literal diagnoses remain unverified. The team can use the later numeric audit to compare candidate label schemes
and operating thresholds.
For split design, exact SHA groups are a minimum grouping constraint. Compare grouping by recorded ID plus
verified image matches after reviewing candidates. No disposition or split has been selected.

## Open questions

Can the depositor reconcile identical images under different diagnoses, supply the image for {missing}, and
confirm the QUS site, operator, device model, and use terms?
Record review outcomes for candidate pairs before accepting any additional grouping links.

## Limitations and review material

All {d["all_unordered_pairs"]:,} unordered pairs were compared. A pair enters the candidate set if its SHA-256
matches, either 64-bit hash is within {d["threshold_bits"]} bits across original and mirrored orientations,
or cosine similarity reaches 0.95 on ImageNet ResNet-50 average-pool features.
Embedding check: {d["resnet50"]} {d["embedding_matches"]} pairs reached the cosine threshold;
{d["additional_from_embeddings"]} were additional to the hash and exact-match criteria.
{d["dhash_only"]:,} candidates met only the dHash threshold, {d["phash_only"]} only pHash, and {d["both_hashes"]} both.
All {d["different_recorded_id_pairs"]:,} candidate pairs have different recorded IDs. The graph has
{d["components_including_singletons"]} components including singletons, {d["components_with_multiple_images"]}
with multiple images, and {d["largest_component"]} images in the largest.
**Inference:** eight bits is a broad review threshold on this release. Transitive chains and similar framing can
create large components. Prioritize exact matches and agreement between methods for review.
Visual review covers a sample and does not establish patient identity.

[Hamming distribution](hamming_distances.png) · [Candidate pairs](near_dup_pairs.csv) · [Candidate
clusters](near_dup_clusters.csv) · [Top 50 pair index](review_top50.csv).
PNG sheets and the large candidate CSV are generated locally with `python scripts/audit/run_all.py` in the
project environment. For the CPU embedding pass, install the torch and torchvision versions listed in
embedding_environment.json and place its digest-verified official weight file in
`audit/D-01/.runtime/resnet50-11ad3fa6.pth`. Local-only images, weights and the large candidate list stay out of Git.

![Exact conflicts](exact_conflicts_01_{d["exact_cross_label_pairs"]:02}.png)

{gallery}
""",
        encoding="utf-8",
    )
