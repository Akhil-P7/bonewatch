"""Frozen ImageNet ResNet-50 V2 penultimate features on CPU, in manifest image order."""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def main(raw, out):
    runtime = out / ".runtime"
    sys.path.insert(0, str(runtime / "python"))
    os.environ["TORCH_HOME"] = str(runtime)
    import numpy as np
    import torch
    import torchvision
    from PIL import Image
    from PIL import __version__ as pillow_version
    from torchvision import models, transforms

    weights = runtime / "resnet50-11ad3fa6.pth"
    with weights.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    if digest != "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca":
        raise ValueError("Unexpected ResNet-50 V2 weight digest")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(42)
    model = models.resnet50(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    )
    with (out / "participant_map.csv").open(encoding="utf-8", newline="") as f:
        paths = [raw / r["relative_path"] for r in csv.DictReader(f)]
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(paths), 8):
            begin = time.monotonic()
            batch = []
            for path in paths[start : start + 8]:
                with Image.open(path) as img:
                    image = img.convert("L").resize((224, 224), Image.Resampling.BILINEAR).convert("RGB")
                batch.append(transform(image))
            blocks.append(torch.nn.functional.normalize(model(torch.stack(batch)), dim=1))
            if start == 0 and (time.monotonic() - begin) * len(paths) / len(batch) > 1800:
                raise SystemExit("Projected extraction exceeds the 30-minute compute limit; ask the team.")
    vectors = torch.cat(blocks)
    scores = (vectors @ vectors.T).clamp(-1, 1).numpy()
    if vectors.shape != (len(paths), 2048) or not np.isfinite(scores).all():
        raise ValueError("Invalid ResNet features")
    np.save(runtime / "resnet_cosine.npy", scores)
    info = dict(
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        pillow=pillow_version,
        numpy=np.__version__,
        weights_sha256=digest,
        model="torchvision ResNet-50 IMAGENET1K_V2",
        weights_url="https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
        device="cpu",
        preprocessing="PIL grayscale; bilinear 224x224; grayscale repeated to RGB; ImageNet mean/std",
        features="2048 average-pool activations, L2-normalized; head removed",
        images=len(paths),
    )
    (out / "embedding_environment.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
