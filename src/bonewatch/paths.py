"""Central place for folder locations, so no script hard-codes a path."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
SPLITS = DATA / "splits"
CONFIGS = ROOT / "configs"


def raw_dir(dataset_id: str) -> Path:
    return RAW / dataset_id


def interim_dir(dataset_id: str) -> Path:
    d = INTERIM / dataset_id
    d.mkdir(parents=True, exist_ok=True)
    return d
