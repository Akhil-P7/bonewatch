import numpy as np
from bonewatch.data.duplicates import cluster_images, report
from bonewatch.data.inventory import build_inventory

from tests.conftest import make_pattern


def test_flip_noise_and_conflict_are_clustered(tmp_path, save_img):
    base = make_pattern(1)
    noisy = np.clip(base.astype(int) + np.random.default_rng(0).integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
    save_img(base, "normal/a.png")
    save_img(base[:, ::-1].copy(), "normal/a_flip.png")      # mirrored copy
    save_img(noisy, "normal/a_noisy.png")                    # near duplicate
    save_img(base, "osteoporosis/a_in_other_class.png")      # same image, different label
    save_img(make_pattern(2), "normal/b.png")                # genuinely different
    save_img(make_pattern(3), "osteoporosis/c.png")

    inv = build_inventory(tmp_path)
    inv, _ = cluster_images(inv, threshold=6)
    cid = dict(zip(inv["rel_path"], inv["cluster_id"]))
    assert cid["normal/a.png"] == cid["normal/a_flip.png"] == cid["normal/a_noisy.png"]
    assert cid["normal/a.png"] == cid["osteoporosis/a_in_other_class.png"]
    assert cid["normal/b.png"] != cid["normal/a.png"]
    assert cid["osteoporosis/c.png"] != cid["normal/b.png"]
    r = report(inv)
    assert r["n_label_conflict_clusters"] == 1
    assert r["n_clusters"] == 3
