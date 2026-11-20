import hashlib

import numpy as np
from bonewatch.data.download import md5_file
from bonewatch.eval.metrics import bootstrap_auroc


def test_bootstrap_auroc_interval_contains_point():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = y * 0.8 + rng.normal(0, 0.7, 300)
    p, lo, hi = bootstrap_auroc(y, s, n_boot=300, seed=1)
    assert lo <= p <= hi and 0.6 < p < 1.0


def test_md5_file(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"bonewatch")
    assert md5_file(f) == hashlib.md5(b"bonewatch").hexdigest()
