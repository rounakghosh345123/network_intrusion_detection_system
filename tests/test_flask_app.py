import importlib
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pytest


class IdentityScaler:
    def transform(self, features):
        return features.to_numpy(dtype=float)


class FakeModel:
    def predict(self, features):
        return (features[:, 0] > 2).astype(int)

    def predict_proba(self, features):
        class_one = np.where(features[:, 0] > 2, 0.9, 0.2)
        return np.column_stack((1 - class_one, class_one))


with patch(
    "joblib.load",
    side_effect=[
        FakeModel(),
        ["second", "first"],
        {0: "BENIGN", 1: "Bot"},
        FileNotFoundError(),
    ],
):
    backend_app = importlib.import_module("backend.app")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(backend_app, "model", FakeModel())
    monkeypatch.setattr(backend_app, "scaler", IdentityScaler())
    monkeypatch.setattr(backend_app, "feature_names", ["second", "first"])
    monkeypatch.setattr(backend_app, "class_mapping", {0: "BENIGN", 1: "Bot"})
    monkeypatch.setattr(backend_app, "inference_error", None)
    monkeypatch.setattr(backend_app, "CHUNK_SIZE", 1)
    return backend_app.app.test_client()


def upload(client, contents, filename="flows.csv"):
    return client.post(
        "/predict",
        data={"file": (BytesIO(contents), filename)},
        content_type="multipart/form-data",
    )


def test_predict_endpoint_returns_chunked_predictions(client):
    response = upload(client, b"first,second\n10,1\n20,3\n")

    assert response.status_code == 200
    result = response.get_json()
    assert result["rows_analyzed"] == 2
    assert result["distribution"] == {"BENIGN": 1, "Bot": 1}
    assert result["predictions"][1]["row"] == 2


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"second\n1\n", "missing required model features"),
        (b"second,first\nbad,1\n", "must be numeric"),
        (b"second,first\n,1\n", "cannot be blank"),
    ],
)
def test_predict_endpoint_rejects_invalid_features(client, contents, message):
    response = upload(client, contents)

    assert response.status_code == 400
    assert message in response.get_json()["error"]


def test_predict_endpoint_fails_closed_without_scaler(client, monkeypatch):
    monkeypatch.setattr(backend_app, "scaler", None)
    monkeypatch.setattr(backend_app, "inference_error", "Scaler artifact is missing.")

    health = client.get("/health")
    response = upload(client, b"second,first\n1,2\n")

    assert health.status_code == 503
    assert health.get_json()["status"] == "unavailable"
    assert response.status_code == 503
    assert response.get_json()["error"] == "Scaler artifact is missing."
