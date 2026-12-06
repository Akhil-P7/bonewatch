"""Assemble the checked release identity and the two licence statements."""

from task04_class_counts import OUT, arguments

PAGE = "https://data.mendeley.com/datasets/fxjm8fb6mw/2"


def run(raw):
    readme = (raw / "README.txt").read_text(encoding="cp1252").splitlines()
    if "research purposes only" not in readme[0]:
        raise ValueError("README licence wording changed; review the evidence.")
    (OUT / "source.md").write_text(
        "# AU-01 · Source and licence\n\n"
        f"[Mendeley release record]({PAGE}), inspected 6 December 2026. "
        "Record heading: V2, 27 August 2021, DOI 10.17632/fxjm8fb6mw.2. "
        "Contributors: Insha Majeed Wani and Sakshi Arora. Licence section: **CC BY 4.0**. "
        "The description identifies knee X-rays and quantitative ultrasound (QUS) scores per participant.\n\n"
        "The local release matches the V2 archive (see [file comparisons](archive_provenance.txt)). "
        "Local source `data/raw/README.txt:1` says “research purposes only, not for any commercial purpose”. "
        "Status: **Needs human**. Record both statements and seek clarification from the depositor "
        "before deciding reuse or redistribution terms.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    run(arguments().raw_dir)
