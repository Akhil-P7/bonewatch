import numpy as np
import pandas as pd
import pytest
from bonewatch.data.splits import assert_no_leakage, make_splits


def _df(n_groups=120, per=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        lab = rng.choice(["normal", "osteopenia", "osteoporosis"], p=[0.3, 0.4, 0.3])
        for k in range(per):
            rows.append({"rel_path": f"g{g}_{k}.png", "label": lab, "cluster_id": g})
    return pd.DataFrame(rows)


def test_no_group_crosses_splits():
    out = make_splits(_df(), test_frac=0.2, n_folds=5, seed=1)
    assert_no_leakage(out, "cluster_id")
    assert set(out["split"]) == {"test", "trainval"}
    assert out["label"][out["split"] == "test"].nunique() == 3
    assert 0.12 < (out["split"] == "test").mean() < 0.30


def test_deterministic_for_same_seed():
    a = make_splits(_df(), seed=7)
    b = make_splits(_df(), seed=7)
    assert a["split"].tolist() == b["split"].tolist() and a["fold"].tolist() == b["fold"].tolist()


def test_leakage_detector_fires():
    out = make_splits(_df(), seed=3)
    i = out.index[out["split"] == "test"][0]
    j = out.index[out["split"] == "trainval"][0]
    out.loc[j, "cluster_id"] = out.loc[i, "cluster_id"]   # sneak a test group into trainval
    with pytest.raises(AssertionError):
        assert_no_leakage(out, "cluster_id")
