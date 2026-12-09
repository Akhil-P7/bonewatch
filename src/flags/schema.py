def flag(record, raw, probability, threshold, version, auroc):
    return dict(
        patient_id=record.patient_id,
        source=record.dataset,
        body_site=record.body_site,
        risk_score=float(raw),
        calibrated_probability=float(probability),
        threshold=float(threshold),
        model_version=version,
        validated_auroc_with_CI=auroc,
    )
