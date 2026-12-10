import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


def require_dataset(frame, expected):
    if "dataset" not in frame or frame.empty or frame.dataset.isna().any() or not frame.dataset.eq(expected).all():
        raise ValueError(f"Expected records from exactly one dataset ID: {expected}")


def d01(data, cfg):
    df = pd.read_csv(data / cfg["index"])
    df["image"] = [data / cfg["raw"] / p for p in df.path]
    df["patient_id"] = df.image_id  # audited filename-to-participant match
    if "dataset" in df:
        require_dataset(df, cfg["dataset"])
    df["dataset"] = cfg["dataset"]
    df["body_site"] = cfg["body_site"]
    df["view"] = cfg["view"]
    df["bmi"] = df.bmi_recomputed
    return df.set_index("image_id", drop=False)


def lumos(data, cfg):
    from pathlib import Path

    from .lumos_loader import LumosRecords

    if cfg.get("dataset") != "D-10":
        raise ValueError("Expected D-10 configuration")
    root = Path(data)
    return LumosRecords(
        root / cfg.get("processed", "processed/D-10_1024"),
        root / cfg.get("raw", "raw/LUMOS"),
        root / cfg.get("audit", "../audit/D-10"),
        training_only=cfg.get("training_only", True),
    ).frame


def load_records(data, cfg):
    return {"d01": d01, "lumos": lumos}[cfg["loader"]](data, cfg)


def partitions(frame, n, seed):
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    groups = frame.patient_id if "dataset" in frame and frame.dataset.eq("D-10").all() else frame.sha256
    for train, val in cv.split(frame, frame.label_bin, groups):
        yield frame.iloc[train], frame.iloc[val]


class ImageRecords:
    def __init__(self, frame, size, augment=False):
        from torchvision import transforms as T

        self.frame = frame
        self.size = size
        ops = (
            [
                T.RandomAffine(
                    10, translate=(0.05, 0.05), scale=(0.95, 1.05), interpolation=T.InterpolationMode.BILINEAR
                ),
                T.ColorJitter(brightness=0.1, contrast=0.1),
                T.RandomHorizontalFlip(),
            ]
            if augment
            else []
        )
        self.transform = T.Compose(
            [*ops, T.Grayscale(3), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with Image.open(row.image) as src:
            if row.get("dataset") == "D-10":
                # D-10 PNGs retain the original stored range in a 16-bit container.
                scale = 255 / (2 ** int(row.BitsStored) - 1)
                im = Image.fromarray(np.rint(np.asarray(src, dtype="float32") * scale).clip(0, 255).astype("uint8"))
            else:
                im = src.convert("L")
        w, h = im.size
        side = max(w, h)
        square = Image.new("L", (side, side))
        square.paste(im, ((side - w) // 2, (side - h) // 2))
        image = square.resize((self.size, self.size), Image.Resampling.BILINEAR)
        return self.transform(image), np.float32(row.label_bin)
