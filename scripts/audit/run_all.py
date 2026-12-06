"""Run the frozen D-01 audit through checkpoint 2. Use --through 0 for checkpoint 1."""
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

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data/raw")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--through", type=int, choices=(0, 6), default=6)
    args = parser.parse_args()
    raw = args.raw_dir.resolve(strict=True)
    freeze(raw, args.archive)
    if args.through == 0:
        return
    for task in (source, provenance, site, counts, participants, duplicates):
        task(raw)
    verify_raw(raw)
    publish_checkpoint()
    print("Checkpoint 2 complete. Open audit/D-01/audit_report.md for the review sheets.")


if __name__ == "__main__":
    main()
