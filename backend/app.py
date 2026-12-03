"""Intrushield V2 Flask backend. Run with: python backend/app.py"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

if __package__:
    from .inference import (
        EmptyCsvError,
        InvalidFeatureValuesError,
        MissingFeaturesError,
        analyze_csv,
        build_class_mapping,
        load_scaler,
    )
else:
    from inference import (
        EmptyCsvError,
        InvalidFeatureValuesError,
        MissingFeaturesError,
        analyze_csv,
        build_class_mapping,
        load_scaler,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

MODEL_PATH = MODELS_DIR / "xgboost_attack_model_13class_balanced.joblib"
FEATURE_PATH = MODELS_DIR / "xgboost_attack_model_13class_features.joblib"
MAPPING_PATH = MODELS_DIR / "xgboost_attack_model_13class_mapping.joblib"
SCALER_PATH = MODELS_DIR / "xgboost_attack_model_13class_scaler.joblib"

model = joblib.load(MODEL_PATH)
feature_names = [str(feature) for feature in joblib.load(FEATURE_PATH)]
class_mapping = build_class_mapping(joblib.load(MAPPING_PATH))
try:
    scaler = load_scaler(SCALER_PATH, joblib, feature_names)
    inference_error = None
except (FileNotFoundError, ValueError) as exc:
    scaler = None
    inference_error = str(exc)

NUM_CLASSES = len(class_mapping)
NUM_FEATURES = len(feature_names)
MAX_SAMPLE_ROWS = 100
CHUNK_SIZE = 10_000
MAX_UPLOAD_BYTES = 500 * 1024 * 1024

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    if filename in ("style.css", "script.js"):
        return send_from_directory(FRONTEND_DIR, filename)
    return jsonify({"success": False, "error": "Not found."}), 404


@app.route("/health")
def health():
    response = {
        "status": "online" if scaler is not None else "unavailable",
        "model": "XGBoost",
        "classes": NUM_CLASSES,
        "features": NUM_FEATURES,
    }
    if inference_error:
        response["error"] = inference_error
    return jsonify(response), 200 if scaler is not None else 503


@app.route("/model-info")
def model_info():
    response = {
        "model": "XGBoost Multiclass Classifier",
        "classes": NUM_CLASSES,
        "features": NUM_FEATURES,
        "feature_names": feature_names,
        "class_mapping": {str(key): value for key, value in class_mapping.items()},
        "ready": scaler is not None,
    }
    if inference_error:
        response["error"] = inference_error
    return jsonify(response), 200 if scaler is not None else 503


@app.route("/predict", methods=["POST"])
def predict():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"success": False, "error": "No CSV file was provided."}), 400
    if not uploaded_file.filename.lower().endswith(".csv"):
        return jsonify({"success": False, "error": "Please upload a CSV file."}), 400
    if scaler is None:
        return jsonify({"success": False, "error": inference_error}), 503

    try:
        result = analyze_csv(
            uploaded_file.stream,
            model,
            scaler,
            feature_names,
            class_mapping,
            CHUNK_SIZE,
            MAX_SAMPLE_ROWS,
        )
    except MissingFeaturesError as exc:
        return jsonify({
            "success": False,
            "error": str(exc),
            "missing_features": exc.missing,
        }), 400
    except (InvalidFeatureValuesError, EmptyCsvError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return jsonify({
            "success": False,
            "error": "The file could not be read as a valid CSV.",
        }), 400
    except Exception:
        app.logger.exception("Model inference failed")
        return jsonify({
            "success": False,
            "error": "The model could not analyze this data.",
        }), 500
    return jsonify(result)


@app.errorhandler(413)
def too_large(_error):
    return jsonify({
        "success": False,
        "error": "File is too large (limit 500 MB).",
    }), 413


if __name__ == "__main__":
    print("Intrushield V2 running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
