import numpy as np
import pytest
from PIL import Image


def make_pattern(seed: int, size: int = 128) -> np.ndarray:
    """A smooth, structured image (stable under tiny noise), unlike pure noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    img = np.zeros((size, size))
    for _ in range(6):
        fx, fy, ph = rng.uniform(1, 6, 3)
        img += np.sin(2 * np.pi * (fx * x + fy * y) + ph) * rng.uniform(0.5, 1.5)
    img = (img - img.min()) / (img.max() - img.min())
    return (img * 255).astype(np.uint8)


@pytest.fixture
def save_img(tmp_path):
    def _save(arr, rel):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(p)
        return p
    return _save
