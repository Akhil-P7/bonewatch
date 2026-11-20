"""Fetch or explain how to fetch each dataset (reads configs/datasets.yaml).

Usage:  python -m bonewatch.data.download D-05        # downloads + checks md5
        python -m bonewatch.data.download D-01        # prints manual steps

Only datasets with a stable direct link are automated. Everything else needs a
browser or an account; the steps are printed from the config.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

from bonewatch.paths import CONFIGS, raw_dir


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    ds_id = sys.argv[1]
    cfg = yaml.safe_load((CONFIGS / "datasets.yaml").read_text())["datasets"]
    if ds_id not in cfg:
        raise SystemExit(f"{ds_id} not in configs/datasets.yaml")
    c = cfg[ds_id]
    print(f"{ds_id}: {c['name']}\nLicence: {c.get('licence', 'CHECK')}\nPage: {c['url']}\n")
    dest = raw_dir(ds_id)
    dest.mkdir(parents=True, exist_ok=True)
    if c["access"] != "direct":
        print("Manual download needed:\n" + c["instructions"])
        print(f"\nPut the files in: {dest}")
        return
    for f in c["files"]:
        out = dest / f["name"]
        if not out.exists():
            print(f"downloading {f['url']}")
            urllib.request.urlretrieve(f["url"], out)
        got = md5_file(out)
        status = "OK" if got == f["md5"] else f"MISMATCH (expected {f['md5']})"
        print(f"{f['name']}: md5 {got} -> {status}")


if __name__ == "__main__":
    main()
