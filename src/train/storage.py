"""Publish complete files atomically; publish their checksum last."""

import hashlib
import json
import os
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def put(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def save_json(path, value):
    put(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def valid(path):
    marker = Path(str(path) + ".sha256")
    return path.is_file() and marker.is_file() and marker.read_text().strip() == digest(path)


def seal(path):
    put(Path(str(path) + ".sha256"), lambda p: p.write_text(digest(path)))
