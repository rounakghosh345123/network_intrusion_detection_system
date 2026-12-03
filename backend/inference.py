"""Shared validation and inference helpers for the Intrushield applications."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


class MissingFeaturesError(ValueError):
    def __init__(self, missing):
        self.missing = missing
        super().__init__("The uploaded file is missing required model features.")


class InvalidFeatureValuesError(ValueError):
    pass


class EmptyCsvError(ValueError):
    pass


def build_class_mapping(raw):
    if isinstance(raw, dict):
        mapping = {}
        for key, value in raw.items():
            if isinstance(value, (int, np.integer)) and not isinstance(key, (int, np.integer)):
                mapping[int(value)] = str(key)
            else:
                mapping[int(key)] = str(value)
        return mapping
    return {i: str(label) for i, label in enumerate(raw)}


def load_scaler(path, joblib_module, feature_names):
    if not Path(path).is_file():
        raise FileNotFoundError(
            "The fitted training scaler is missing. Retrain the model and save "
            "its training-only fitted scaler before enabling inference."
        )
    scaler = joblib_module.load(path)
    if not callable(getattr(scaler, "transform", None)):
        raise ValueError("The saved preprocessing artifact is not a fitted scaler.")
    if getattr(scaler, "n_features_in_", None) != len(feature_names):
        raise ValueError(
            "The saved scaler does not match the model's required feature count."
        )
    scaler_features = getattr(scaler, "feature_names_in_", None)
    if scaler_features is not None and [
        str(feature) for feature in scaler_features
    ] != list(feature_names):
        raise ValueError(
            "The saved scaler feature order does not match the model feature order."
        )
    return scaler


def prepare_features(data, feature_names):
    data = data.copy()
    data.columns = [str(column).strip() for column in data.columns]
    if len(set(data.columns)) != len(data.columns):
        raise InvalidFeatureValuesError("The CSV contains duplicate column names.")

    missing = [feature for feature in feature_names if feature not in data.columns]
    if missing:
        raise MissingFeaturesError(missing)

    try:
        features = data.loc[:, feature_names].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise InvalidFeatureValuesError(
            "All model feature values must be numeric."
        ) from exc

    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise InvalidFeatureValuesError(
            "Model feature values cannot be blank, NaN, or infinite."
        )
    return features


def predict_frame(data, model, scaler, feature_names):
    features = prepare_features(data, feature_names)
    scaled = scaler.transform(features)
    if not np.isfinite(np.asarray(scaled, dtype=float)).all():
        raise InvalidFeatureValuesError(
            "The fitted scaler produced non-finite feature values."
        )

    predictions = np.asarray(model.predict(scaled))
    probabilities = np.asarray(model.predict_proba(scaled), dtype=float)
    if predictions.ndim != 1 or len(predictions) != len(features):
        raise ValueError("The model returned an invalid prediction shape.")
    if probabilities.ndim != 2 or probabilities.shape[0] != len(features):
        raise ValueError("The model returned invalid class probabilities.")
    if not np.isfinite(probabilities).all():
        raise ValueError("The model returned non-finite class probabilities.")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("The model returned probabilities outside the [0, 1] range.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("The model returned probabilities that do not sum to one.")

    try:
        numeric_predictions = predictions.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("The model returned invalid class IDs.") from exc
    if not np.equal(numeric_predictions, np.floor(numeric_predictions)).all():
        raise ValueError("The model returned non-integer class IDs.")

    return numeric_predictions.astype(int), probabilities.max(axis=1)


def analyze_csv(
    stream,
    model,
    scaler,
    feature_names,
    class_mapping,
    chunk_size,
    sample_limit,
):
    reader = pd.read_csv(stream, chunksize=chunk_size)
    distribution = Counter()
    sample = []
    rows_analyzed = 0
    confidence_sum = 0.0
    benign_count = 0

    for chunk in reader:
        class_ids, confidence = predict_frame(
            chunk, model, scaler, feature_names
        )
        labels = [
            class_mapping.get(class_id, f"Class {class_id}")
            for class_id in class_ids
        ]
        distribution.update(labels)
        benign_count += sum(label.upper() == "BENIGN" for label in labels)
        confidence_sum += float(confidence.sum())

        for offset, (class_id, label, score) in enumerate(
            zip(class_ids, labels, confidence)
        ):
            if len(sample) >= sample_limit:
                break
            sample.append({
                "row": rows_analyzed + offset + 1,
                "class_id": int(class_id),
                "label": label,
                "confidence": round(float(score), 4),
                "status": "BENIGN" if label.upper() == "BENIGN" else "ATTACK",
            })

        rows_analyzed += len(chunk)

    if rows_analyzed == 0:
        raise EmptyCsvError("The CSV file has no rows.")

    return {
        "success": True,
        "rows_analyzed": rows_analyzed,
        "benign_count": int(benign_count),
        "attack_count": int(rows_analyzed - benign_count),
        "average_confidence": round(confidence_sum / rows_analyzed, 4),
        "distribution": dict(distribution),
        "predictions": sample,
        "predictions_shown": len(sample),
    }
