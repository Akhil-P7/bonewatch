"""Export D-01 image-to-participant linkage and both directions of its coverage (AU-05)."""

import json
from collections import Counter

from task04_class_counts import OUT, arguments, read_release, write_csv


def run(raw):
    book, records, images, _, missing = read_release(raw)
    write_csv("participant_map.csv", tuple(images[0]), images)
    counts = Counter(r["participant_id"] for r in images if r["match_status"] == "matched")
    id_rows = Counter(r["participant_id"] for r in records if r["participant_id"])
    image_keys = Counter(r["filename_id"] for r in images)
    metadata_only = [r for r in records if r["participant_id"] and r["participant_id"] not in image_keys]
    write_csv("metadata_only_ids.csv", ("participant_id", "worksheet_row", "metadata_label"), metadata_only)
    frequencies = Counter(counts[key] for key in id_rows)
    summary = {
        "sources": [
            "manifest.csv (exact filename stem)",
            book + " (Patient Id and Diagnosis)",
            "data/raw/README.txt lines 14-28 (class-specific naming convention)",
        ],
        "join": "Exact, case-sensitive match of full filename stem to Patient Id. Retains N, OP and OS prefixes.",
        "image_count": len(images),
        "record_count": len(records),
        "unique_workbook_ids": len(id_rows),
        "images_matched_to_exactly_one_row": sum(counts.values()),
        "distinct_linked_ids": len(counts),
        "image_match_status": dict(Counter(r["match_status"] for r in images)),
        "missing_metadata_id_rows": missing,
        "repeated_metadata_ids": {k: n for k, n in id_rows.items() if n > 1},
        "repeated_image_stems": {k: n for k, n in image_keys.items() if n > 1},
        "ids_without_image": [r["participant_id"] for r in metadata_only],
        "distribution": "Keys are counts of matched images, values are counts of distinct workbook IDs.",
        "images_per_metadata_id": dict(sorted(frequencies.items())),
        "inference": "These release IDs link records. They cannot establish that distinct IDs "
        "identify different people, including across label classes. The class-bearing filename and ID are "
        "potential sources of leakage if used as predictors.",
    }
    (OUT / "participant_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(arguments().raw_dir), indent=2))
