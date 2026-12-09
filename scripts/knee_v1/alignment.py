# ruff: noqa: E402
"""Isolate the exact v0 CPU environment from the sklearn control process."""

import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
runtime = Path(os.environ.get("V0_RUNTIME", ROOT / "audit/D-01/.runtime"))
sys.path.insert(0, str(runtime / "python"))
import csv

import numpy as np
import torch
from torchvision import models

data = Path(os.environ.get("DATA_ROOT", ROOT / "data"))
summary = json.loads((ROOT / "reports/feature_summary.json").read_text())
weights = runtime / "resnet50-11ad3fa6.pth"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


features = data / "features/resnet50_224.npy"
id_file = data / "features/resnet50_224_ids.csv"
if any(
    digest(p) != summary[k]
    for p, k in [(weights, "weights_sha256"), (features, "feature_sha256"), (id_file, "id_sha256")]
):
    raise RuntimeError("v0 artifact checksum mismatch")
with id_file.open() as stream:
    ids = [r["image_id"] for r in csv.DictReader(stream)]
with (data / "index/D-01_clean.csv").open() as stream:
    if ids != [r["image_id"] for r in csv.DictReader(stream)]:
        raise RuntimeError("Cache and index order differ")
torch.set_num_threads(min(4, os.cpu_count() or 1))
torch.manual_seed(42)
model = models.resnet50(weights=None)
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
model.fc = torch.nn.Identity()
model.eval()
cache = np.load(features)
sample = random.Random(42).sample(range(len(ids)), 5)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
diff = {}
with torch.inference_mode():
    for i in sample:
        start = i // 8 * 8
        arrays = [np.load(data / "processed/D-01_224" / (name + ".npy")) for name in ids[start : start + 8]]
        x = torch.from_numpy(np.stack(arrays)).unsqueeze(1).repeat(1, 3, 1, 1)
        actual = model((x - mean) / std)[i - start].numpy()
        diff[ids[i]] = float(np.max(np.abs(actual - cache[i])))
print(json.dumps(diff))
