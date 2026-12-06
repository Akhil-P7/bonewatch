"""Freeze the D-01 raw-file manifest and report its directory and metadata layout."""
import argparse
import csv
import hashlib
import io
import platform
from collections import Counter
from importlib import metadata
from pathlib import Path

from archive_provenance import write_archive_provenance
from metadata_headers import write_metadata_headers

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "audit" / "D-01"
DOI = "10.17632/fxjm8fb6mw.2"


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_bytes(header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def inventory(raw):
    entries = sorted(raw.rglob("*"), key=lambda p: p.relative_to(raw).as_posix())
    files = [p for p in entries if p.is_file()]
    if not files:
        raise SystemExit(f"No files in {raw}")
    rows = [(p.relative_to(raw).as_posix(), p.stat().st_size, file_digest(p)) for p in files]
    manifest = csv_bytes(("relative_path", "size_bytes", "sha256"), rows)
    dest = OUT / "manifest.csv"
    if dest.exists():
        if dest.read_bytes() != manifest:
            raise SystemExit("Raw files differ from the frozen manifest. Review before continuing.")
    else:
        with dest.open("xb") as stream:
            stream.write(manifest)

    lines = [f"{raw.name}/"]
    for path in entries:
        depth = len(path.relative_to(raw).parts)
        if depth <= 3:
            lines.append("  " * depth + path.name + ("/" if path.is_dir() else ""))
    (OUT / "tree.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = Counter(p.suffix.lower() or "(none)" for p in files)
    sizes = Counter()
    for p, (_, size, _) in zip(files, rows, strict=True):
        sizes[p.suffix.lower() or "(none)"] += size
    (OUT / "extension_counts.csv").write_bytes(csv_bytes(
        ("extension", "file_count", "size_bytes"),
        [(ext, counts[ext], sizes[ext]) for ext in sorted(counts)] +
        [("TOTAL", len(files), sum(sizes.values()))],
    ))
    folder_counts = Counter(p.parent.relative_to(raw).as_posix() for p in files)
    (OUT / "folder_counts.csv").write_bytes(csv_bytes(
        ("relative_directory", "direct_file_count"), sorted(folder_counts.items())
    ))
    return files, hashlib.sha256(manifest).hexdigest()


def freeze(raw, source_archive):
    if OUT.is_relative_to(raw) or raw.is_relative_to(OUT):
        raise SystemExit("Raw and output directories must be disjoint.")
    OUT.mkdir(parents=True, exist_ok=True)
    files, fingerprint = inventory(raw)
    write_metadata_headers(raw, files, OUT)
    archive = source_archive or (Path.home() / "Downloads" / "fxjm8fb6mw-2.zip")
    if source_archive and not archive.is_file():
        raise SystemExit(f"Archive does not exist: {archive}")
    if archive.is_file():
        matches_v2 = write_archive_provenance(archive, raw, OUT)
    else:
        matches_v2 = False
        (OUT / "archive_provenance.txt").write_text("Source archive: NOT FOUND\n", encoding="utf-8")
    version = "V2 (Inference; see archive_provenance.txt)" if matches_v2 else "unknown (unverified)"
    provenance = (OUT / "archive_provenance.txt").read_text(encoding="utf-8").splitlines()
    inferred_date = next((line for line in provenance if line.startswith("Download date inference:")), "")
    (OUT / "dataset_version.txt").write_text(
        f"Dataset: D-01, Knee X-ray Osteoporosis Database\nRequested DOI: {DOI}\n"
        f"Local release: {version}\nDownload receipt date: NOT FOUND\n"
        f"{inferred_date if matches_v2 and inferred_date else 'Download date inference: NOT FOUND'}\n"
        f"Raw directory: {raw.name}\nSHA-256 of manifest.csv: {fingerprint}\n",
        encoding="utf-8",
    )
    distributions = sorted({
        f"{dist.metadata['Name']}=={dist.version}" for dist in metadata.distributions()
        if dist.metadata['Name']
    }, key=str.casefold)
    (OUT / "environment.txt").write_text(
        f"Python: {platform.python_version()}\nPlatform: {platform.platform()}\n"
        "Audit seed: 42 (inventory is deterministic)\n" + "\n".join(distributions) + "\n",
        encoding="utf-8",
    )
    print(f"Checkpoint 1: {len(files)} files. Manifest SHA-256: {fingerprint}")
    print((OUT / "tree.txt").read_text(encoding="utf-8"))
    print((OUT / "metadata_headers.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data/raw")
    parser.add_argument("--archive", type=Path)
    options = parser.parse_args()
    freeze(options.raw_dir.resolve(strict=True), options.archive)
