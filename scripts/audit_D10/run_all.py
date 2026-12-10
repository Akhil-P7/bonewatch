"""Reproduce the D-10 audit through the requested human review checkpoint."""

import argparse

from checkpoint2 import run as sheets
from header_evidence import run as header_tables
from review_decisions import import_review
from task00_inventory import run as inventory
from task01_source import run as source
from task02_labels import run as labels
from task03_site import run as inspect_headers
from task04_linkage import run as link
from task05_patients import run as patients
from task06_duplicates import run as duplicates

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    inventory()
    if args.checkpoint == 2:
        source()
        labels()
        link()
        patients()
        inspect_headers()
        header_tables()
        duplicates()
        sheets()
        import_review()
        print("Checkpoint 2 reached. Review the local sheets before proceeding.")
