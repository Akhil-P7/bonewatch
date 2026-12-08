"""Extract fixed ImageNet ResNet-50 average-pool features from DEC-13 arrays."""

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "audit" / "D-01" / ".runtime"
FEATURES = ROOT / "data" / "features"
REPORTS = ROOT / "reports"
EXPECTED_WEIGHT_SHA = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def run():
    rows = read_csv(REPORTS / "processed_manifest.csv")
    if len(rows) != 196:
        raise RuntimeError("Expected 196 processed images")
    ordered_ids = [r["image_id"] for r in rows]
    processed_fingerprint = hashlib.sha256(
        "\n".join(f"{r['image_id']} {r['processed_sha256']}" for r in rows).encode()
    ).hexdigest()
    config_hash = digest(ROOT / "configs" / "baseline_v0.json")
    target = FEATURES / "resnet50_224.npy"
    summary_path = REPORTS / "feature_summary.json"
    if target.is_file() and summary_path.is_file():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if prior.get("processed_fingerprint") == processed_fingerprint and prior.get("config_sha256") == config_hash:
            id_file = ROOT / prior["id_file"]
            if (
                prior.get("shape") == [196, 2048]
                and digest(target) == prior.get("feature_sha256")
                and id_file.is_file()
                and digest(id_file) == prior.get("id_sha256")
            ):
                return prior

    # Existing, offline CPU packages from the completed D-01 audit.
    sys.path.insert(0, str(RUNTIME / "python"))
    import numpy as np
    import torch
    import torchvision
    from torchvision import models

    weights = RUNTIME / "resnet50-11ad3fa6.pth"
    if not weights.is_file() or digest(weights) != EXPECTED_WEIGHT_SHA:
        raise RuntimeError("Verified ImageNet ResNet-50 V2 weights are unavailable")
    FEATURES.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(42)
    model = models.resnet50(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1)
    blocks = []
    start_time = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = np.stack(
                [np.load(ROOT / r["processed_npy"], allow_pickle=False) for r in rows[start : start + 8]]
            ).astype("float32", copy=False)
            x = torch.from_numpy(batch).unsqueeze(1).repeat(1, 3, 1, 1)
            x = (x - mean) / std
            blocks.append(model(x).cpu().numpy().astype("float32"))
            if start == 0:
                projected = (time.monotonic() - start_time) * (len(rows) / len(batch))
                if projected > 3600:
                    raise RuntimeError(f"Projected feature extraction {projected / 60:.1f} min exceeds 1-hour limit")
    features = np.concatenate(blocks)
    if features.shape != (196, 2048) or not np.isfinite(features).all():
        raise RuntimeError(f"Invalid ResNet features: {features.shape}")
    np.save(target, features)
    id_file = FEATURES / "resnet50_224_ids.csv"
    with id_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("row", "image_id"))
        writer.writerows(enumerate(ordered_ids))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summary = {
        "git_commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": "CPU",
        "model": "torchvision ResNet-50 IMAGENET1K_V2, average pool, fc=Identity",
        "weights_sha256": EXPECTED_WEIGHT_SHA,
        "config_sha256": config_hash,
        "processed_fingerprint": processed_fingerprint,
        "feature_file": str(target.relative_to(ROOT)).replace("\\", "/"),
        "feature_sha256": digest(target),
        "id_file": str(id_file.relative_to(ROOT)).replace("\\", "/"),
        "id_sha256": digest(id_file),
        "shape": list(features.shape),
        "seconds": time.monotonic() - start_time,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
