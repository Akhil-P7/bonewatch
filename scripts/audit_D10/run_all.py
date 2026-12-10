"""Reproduce the D-10 audit including offline coded review and verified derivative reuse."""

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
    parser.add_argument("--checkpoint", type=int, choices=(1, 2), default=None)
    args = parser.parse_args()
    inventory()
    if args.checkpoint != 1:
        source()
        labels()
        link()
        patients()
        inspect_headers()
        header_tables()
        duplicates()
        sheets()
        import_review()
        if args.checkpoint == 2:
            print("Checkpoint 2 reached.")
        else:
            from adjudication import run as apply_decisions
            from common import verify_md5
            from task07_acquisition import run as acquisition
            from task07_probes import run as probes
            from task07_visual import processed_sheet
            from task07_visual import run as review
            from task08_clinical import run as clinical
            from task09_modality import run as modality
            from task09b_processed import run as derivative
            from task10_report import run as report

            apply_decisions()
            acquisition()
            review()
            probes()
            clinical()
            modality()
            derivative()
            processed_sheet()
            report()
            verify_md5()
