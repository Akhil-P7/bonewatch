"""D-10 workbook roles and projection for tabular model inputs."""

ALLOWED_INPUTS = ("age", "gender", "ethnicity", "height", "weight", "BMI")
REGIONS = ("L1-L2", "L1-L3", "L1-L4", "L2-L3", "L2-L4", "L3-L4")
DXA_FIELDS = {"bmd"} | {
    f"{prefix}_{region}" for prefix in ("bmd", "bmc", "s", "T", "Z", "avgh", "avgw") for region in REGIONS
}


def column_role(column):
    if column in ALLOWED_INPUTS:
        return "allowed_input"
    if column in {"Osteoporosis", "t_value"}:
        return "label"
    if column == "patient_id":
        return "id"
    if column in DXA_FIELDS:
        return "dxa_derived_never_input"
    raise ValueError(f"Unreviewed D-10 workbook column: {column}")


def model_features(row):
    """Project by an explicit allowlist; IDs, outcomes and DXA measurements cannot pass."""
    return {key: row[key] for key in ALLOWED_INPUTS}
