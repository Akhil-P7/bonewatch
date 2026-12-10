import json
from pathlib import Path

import pytest

from data.lumos_loader import ALLOWED_INPUTS, column_role, model_features


def test_lumos_features_match_reviewed_workbook_schema():
    root = Path(__file__).resolve().parents[1]
    sheet = json.loads((root / "audit/D-10/workbook_schema.json").read_text())["sheets"][0]
    roles = {col: column_role(col) for col in sheet["columns"]}
    assert roles == sheet["column_roles"]
    allowed = {"age", "gender", "ethnicity", "height", "weight", "BMI"}
    assert set(ALLOWED_INPUTS) == allowed == {k for k, v in roles.items() if v == "allowed_input"}
    row = {k: i for i, k in enumerate(sheet["columns"])}
    row["unreviewed"] = "must never enter X"
    assert model_features(row) == {k: row[k] for k in allowed}
    assert sum(v == "dxa_derived_never_input" for v in roles.values()) == 43
    with pytest.raises(ValueError, match="Unreviewed"):
        column_role("unreviewed")
