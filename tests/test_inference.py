from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from backend.inference import (
    EmptyCsvError,
    InvalidFeatureValuesError,
    MissingFeaturesError,
    analyze_csv,
    load_scaler,
    predict_frame,
    prepare_features,
)


class RecordingScaler:
    def __init__(self):
        self.inputs = []

    def transform(self, features):
        values = features.to_numpy(dtype=float)
        self.inputs.append(values.copy())
        return values


class FakeModel:
    def predict(self, features):
        return (features[:, 0] > 2).astype(int)

    def predict_proba(self, features):
        class_one = np.where(features[:, 0] > 2, 0.9, 0.2)
        return np.column_stack((1 - class_one, class_one))


def test_prepare_features_orders_columns_and_rejects_invalid_values():
    data = pd.DataFrame({"first": ["2"], " second ": ["1"]})

    prepared = prepare_features(data, ["second", "first"])

    assert prepared.columns.tolist() == ["second", "first"]
    assert prepared.to_numpy().tolist() == [[1, 2]]

    with pytest.raises(MissingFeaturesError) as missing_error:
        prepare_features(pd.DataFrame({"first": [2]}), ["second", "first"])
    assert missing_error.value.missing == ["second"]

    for invalid in ("not-a-number", np.nan, np.inf):
        with pytest.raises(InvalidFeatureValuesError):
            prepare_features(
                pd.DataFrame({"second": [invalid], "first": [2]}),
                ["second", "first"],
            )


def test_prepare_features_rejects_names_ambiguous_after_normalization():
    data = pd.DataFrame([[1, 2]], columns=[" feature ", "feature"])

    with pytest.raises(InvalidFeatureValuesError, match="duplicate"):
        prepare_features(data, ["feature"])


def test_predict_frame_applies_scaler_before_model():
    scaler = RecordingScaler()
    model = FakeModel()
    data = pd.DataFrame({"second": [3], "first": [2]})

    class_ids, confidence = predict_frame(
        data, model, scaler, ["second", "first"]
    )

    assert scaler.inputs[0].tolist() == [[3, 2]]
    assert class_ids.tolist() == [1]
    assert confidence.tolist() == [pytest.approx(0.9)]


def test_load_scaler_requires_fitted_matching_feature_schema(tmp_path):
    class FittedScaler:
        n_features_in_ = 2
        feature_names_in_ = np.array(["second", "first"])

        def transform(self, features):
            return features

    class JoblibStub:
        def load(self, _path):
            return FittedScaler()

    scaler_path = tmp_path / "scaler.joblib"
    scaler_path.touch()

    assert load_scaler(scaler_path, JoblibStub(), ["second", "first"])
    with pytest.raises(ValueError, match="feature order"):
        load_scaler(scaler_path, JoblibStub(), ["first", "second"])


def test_analyze_csv_chunks_and_keeps_only_requested_prediction_sample():
    csv = BytesIO(b"second,first\n1,10\n3,20\n4,30\n")
    result = analyze_csv(
        csv,
        FakeModel(),
        RecordingScaler(),
        ["second", "first"],
        {0: "BENIGN", 1: "Bot"},
        chunk_size=2,
        sample_limit=2,
    )

    assert result["rows_analyzed"] == 3
    assert result["benign_count"] == 1
    assert result["attack_count"] == 2
    assert result["distribution"] == {"BENIGN": 1, "Bot": 2}
    assert [row["row"] for row in result["predictions"]] == [1, 2]
    assert result["predictions_shown"] == 2


def test_analyze_csv_rejects_empty_and_non_numeric_uploads():
    with pytest.raises(EmptyCsvError):
        analyze_csv(
            BytesIO(b"second,first\n"),
            FakeModel(),
            RecordingScaler(),
            ["second", "first"],
            {},
            chunk_size=2,
            sample_limit=2,
        )

    with pytest.raises(InvalidFeatureValuesError):
        analyze_csv(
            BytesIO(b"second,first\nbad,2\n"),
            FakeModel(),
            RecordingScaler(),
            ["second", "first"],
            {},
            chunk_size=2,
            sample_limit=2,
        )
