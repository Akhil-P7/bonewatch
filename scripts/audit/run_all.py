"""Run the frozen D-01 audit through AU-09 and synthesis; support prior checkpoints."""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def main():
    from checkpoint2 import publish_checkpoint, verify_raw
    from task00_inventory import REPO, freeze
    from task01_source import run as source
    from task02_provenance import run as provenance
    from task03_site import run as site
    from task04_class_counts import run as counts
    from task05_participants import run as participants
    from task06_duplicates import run as duplicates
    from task07_image_quality import run as image_quality
    from task08_metadata import run as metadata
    from task09_image_type import run as image_type
    from task10_synthesis import run as synthesis

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data/raw")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--through", type=int, choices=(0, 6, 9), default=9)
    args = parser.parse_args()
    raw = args.raw_dir.resolve(strict=True)
    freeze(raw, args.archive)
    if args.through == 0:
        return
    for task in (source, provenance, site, counts, participants, duplicates):
        task(raw)
    verify_raw(raw)
    publish_checkpoint()
    if args.through == 6:
        print("Checkpoint 2 complete. Open audit/D-01/audit_report.md for the review sheets.")
        return
    metadata(raw)
    image_quality(raw)
    image_type(raw)
    verify_raw(raw)
    synthesis()
    print("AU-01 through AU-09 complete. Open audit/D-01/audit_report.md.")


if __name__ == "__main__":
    main()
