"""Verify the frozen raw inventory against the original D-01 distribution."""

import csv
import hashlib
import io
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile


def _sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _download_trace(archive):
    """Keep identifiers and dates only. Never copy signed URLs into evidence."""
    lines = []
    inferred = "NOT FOUND"
    if os.name == "nt":
        try:
            trace = Path(str(archive) + ":Zone.Identifier").read_bytes().decode(
                "utf-8-sig", errors="replace"
            ).strip("\x00\r\n")
        except OSError:
            trace = ""
        fields = dict(line.split("=", 1) for line in trace.splitlines() if "=" in line)
        source = urlsplit(fields.get("HostUrl", ""))
        referrer = urlsplit(fields.get("ReferrerUrl", ""))
        # Whitelist known evidence so credentials and query parameters cannot escape.
        if referrer.hostname == "data.mendeley.com" and source.path == "/fxjm8fb6mw-2.zip":
            lines.append("Zone.Identifier: Mendeley Data referrer; download URL basename fxjm8fb6mw-2.zip")
            signed = parse_qs(source.query).get("X-Amz-Date", [""])[0]
            try:
                request_time = datetime.strptime(signed, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                pass
            else:
                india = timezone(timedelta(hours=5, minutes=30))
                modified = datetime.fromtimestamp(archive.stat().st_mtime, india)
                created = datetime.fromtimestamp(archive.stat().st_ctime, india)
                local = request_time.astimezone(india)
                lines += [
                    f"Source URL issued: {local.isoformat()}",
                    f"Archive filesystem creation: {created.isoformat()}",
                    f"Archive last write: {modified.isoformat()}",
                ]
                if local.date() == created.date() == modified.date():
                    inferred = f"{local.date()} (Asia/Kolkata; signed URL, creation and last write agree)"
    return lines + [f"Download date inference: {inferred}"]


def write_archive_provenance(archive: Path, raw_dir: Path, out_dir: Path) -> bool:
    """Compare both ZIP layers with manifest.csv. No files are extracted."""
    nested_name = "Osteoporosis Knee X-ray.zip"
    with (out_dir / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream)}
    with archive.open("rb") as stream:
        archive_hash = _sha256(stream)
    archived = {}
    duplicates = set()
    lines = [f"Local source archive: {archive.name}", f"Archive SHA-256: {archive_hash}"]
    with ZipFile(archive) as outer:
        for info in outer.infolist():
            if info.is_dir():
                continue
            if info.filename != nested_name:
                if info.filename in archived:
                    duplicates.add(info.filename)
                with outer.open(info) as stream:
                    archived[info.filename] = _sha256(stream)
                continue
            # The only nested archive is approximately 191 MB; keep it in memory
            # so extraction never creates a working copy of the images.
            if info.file_size > 512 * 1024**2:
                raise ValueError("Unexpected nested archive size; inspect the supplied archive.")
            with io.BytesIO(outer.read(info)) as data:
                lines.append(f"Nested ZIP: {nested_name}; SHA-256: {_sha256(data)}")
                with ZipFile(data) as nested:
                    for member in nested.infolist():
                        if member.is_dir():
                            continue
                        prefix = "Osteoporosis Knee X-ray/"
                        name = member.filename
                        if name.startswith(prefix):
                            name = "Osteoporosis_Knee_X-ray/" + name[len(prefix):]
                        if name in archived:
                            duplicates.add(name)
                        with nested.open(member) as stream:
                            archived[name] = _sha256(stream)
    missing = set(manifest) - set(archived)
    additional = set(archived) - set(manifest)
    shared = set(manifest) & set(archived)
    mismatches = {name for name in shared if archived[name] != manifest[name]}
    matches = bool(manifest) and archived == manifest and not duplicates
    v2 = matches and archive.name == "fxjm8fb6mw-2.zip"
    lines += [
        f"Compared to: {raw_dir.name}/ (all files; see manifest.csv)",
        "Nested folder mapping: Osteoporosis Knee X-ray/ -> Osteoporosis_Knee_X-ray/",
        f"Matching payload files by path and SHA-256: {len(shared) - len(mismatches)}",
        f"Raw-only: {len(missing)}; archive-only: {len(additional)}; "
        f"digest mismatches: {len(mismatches)}; colliding archive paths: {len(duplicates)}",
        f"Version inference: {'V2' if v2 else 'NOT FOUND'} (Mendeley release filename and payload comparison)",
        *_download_trace(archive),
    ]
    (out_dir / "archive_provenance.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return v2
