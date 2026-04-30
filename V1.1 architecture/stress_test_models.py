#!/usr/bin/env python3
import os
import numpy as np
import joblib
from collections import Counter
from pathlib import Path

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split

from baseline import BaselineCalibrator
from feature_extractor import FeatureExtractor


BASE_DIR = Path(__file__).resolve().parent
DATASET_CANDIDATES = [BASE_DIR / "datasets", BASE_DIR / "gestures"]
MODEL_DIR = BASE_DIR / "models"


def _resolve_dataset_path() -> Path:
    for path in DATASET_CANDIDATES:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"No dataset directory found. Expected one of: {[str(p) for p in DATASET_CANDIDATES]}"
    )


def _load_window(csv_path: Path) -> np.ndarray:
    try:
        raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    except Exception as exc:
        raise ValueError(f"Could not parse numeric CSV data in {csv_path}: {exc}") from exc

    if raw.size == 0:
        raise ValueError(f"No data rows found in {csv_path}")

    if raw.ndim == 1:
        raw = raw.reshape(1, -1)

    if raw.shape[1] >= 7:
        return raw[:, [5, 6, 2, 3, 4]]

    if raw.shape[1] >= 6:
        return raw[:, [4, 5, 1, 2, 3]]

    raise ValueError(f"Unexpected column count ({raw.shape[1]}) in {csv_path}")


def load_dataset():
    X, y = [], []
    dataset_path = _resolve_dataset_path()
    calibrator = BaselineCalibrator(mode="adaptive")
    extractor = FeatureExtractor()

    for label in sorted(os.listdir(dataset_path)):
        label_path = dataset_path / label / "gestures"
        if not label_path.is_dir():
            continue

        for file_name in sorted(os.listdir(label_path)):
            csv_path = label_path / file_name
            if not csv_path.is_file() or csv_path.suffix.lower() != ".csv":
                continue

            data = _load_window(csv_path)
            data = calibrator.apply(data)
            features = extractor.extract(data)

            X.append(features)
            y.append(label)

    if not X:
        raise ValueError(f"No training samples found under: {dataset_path}")

    return np.array(X), np.array(y), dataset_path


def load_models():
    models = {}
    models["LDA"] = joblib.load(MODEL_DIR / "lda_model.pkl")
    models["RandomForest"] = joblib.load(MODEL_DIR / "rf_model.pkl")
    models["MLP"] = joblib.load(MODEL_DIR / "mlp_model.pkl")
    scaler_path = MODEL_DIR / "mlp_scaler.pkl"
    if scaler_path.exists():
        models["MLP_SCALER"] = joblib.load(scaler_path)
    else:
        raise FileNotFoundError("MLP scaler not found at models/mlp_scaler.pkl")
    return models


def ensure_proba(model):
    return hasattr(model, "predict_proba")


def subtle_summary(name, stats):
    print(f"\n{name} summary:")
    print(f"  Normal acc: {stats['normal_acc']:.4f}")
    for level, acc in stats["noise_acc"].items():
        print(f"  Noise {level:.2f} acc: {acc:.4f}")
    print(f"  Perturbation acc: {stats['perturb_acc']:.4f}")
    print(f"  Random input acc: {stats['random_acc']:.4f}")
    if stats.get("mean_confidence") is not None:
        print(f"  Mean confidence: {stats['mean_confidence']:.4f}")
        print(f"  Wrong mean confidence: {stats['wrong_confidence']:.4f}")
    return


def log_failures(y_true, y_pred, X_data, label, max_rows=10):
    wrong = np.where(y_true != y_pred)[0]
    if wrong.size == 0:
        print(f"  No failures for {label}")
        return

    print(f"  Failures for {label} ({len(wrong)} samples):")
    for i in wrong[:max_rows]:
        print(f"    true={y_true[i]} pred={y_pred[i]} features={X_data[i].tolist()}")


def stress_test_model(name, model, X_train, X_test, y_train, y_test, scaler=None):
    print(f"\n{'='*60}")
    print(f"STRESS TEST: {name}")
    print('='*60)

    if scaler is not None:
        X_train_eval = scaler.transform(X_train)
        X_test_eval = scaler.transform(X_test)
    else:
        X_train_eval = X_train
        X_test_eval = X_test

    train_acc = model.score(X_train_eval, y_train)
    test_acc = model.score(X_test_eval, y_test)
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy:  {test_acc:.4f}")

    y_pred = model.predict(X_test_eval)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    noise_levels = [0.01, 0.05, 0.1]
    noise_acc = {}
    for level in noise_levels:
        X_noisy = X_test_eval + np.random.normal(0, level, X_test_eval.shape)
        acc = model.score(X_noisy, y_test)
        noise_acc[level] = acc
        print(f"Noise level {level:.2f} acc: {acc:.4f}")

    scale_factor = np.random.uniform(0.8, 1.2, size=(X_test_eval.shape[0], 1))
    X_perturb = X_test_eval * scale_factor
    perturb_acc = model.score(X_perturb, y_test)
    print(f"Perturbation scaling acc: {perturb_acc:.4f}")

    low, high = X_test_eval.min(), X_test_eval.max()
    X_random = np.random.uniform(low=low, high=high, size=X_test_eval.shape)
    random_acc = model.score(X_random, y_test)
    print(f"Random input acc: {random_acc:.4f}")

    mean_confidence = None
    wrong_confidence = None
    if ensure_proba(model):
        probs = model.predict_proba(X_test_eval)
        confidences = np.max(probs, axis=1)
        mean_confidence = float(np.mean(confidences))
        wrong = np.where(y_pred != y_test)[0]
        wrong_confidence = float(np.mean(confidences[wrong])) if wrong.size else 0.0
        print(f"Mean confidence: {mean_confidence:.4f}")
        print(f"Wrong prediction mean confidence: {wrong_confidence:.4f}")
    else:
        print("Predict_proba not supported by this model")

    log_failures(y_test, y_pred, X_test_eval, name)

    return {
        "normal_acc": test_acc,
        "noise_acc": noise_acc,
        "perturb_acc": perturb_acc,
        "random_acc": random_acc,
        "mean_confidence": mean_confidence,
        "wrong_confidence": wrong_confidence,
    }


def main():
    X, y, dataset_path = load_dataset()
    print(f"Loaded dataset from {dataset_path}: {len(X)} samples, {X.shape[1]} features")
    print(f"Labels: {sorted(set(y))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split: {len(X_train)} train / {len(X_test)} test")

    models = load_models()
    scaler = models.get("MLP_SCALER")

    results = {}
    results["LDA"] = stress_test_model("LDA", models["LDA"], X_train, X_test, y_train, y_test)
    results["RandomForest"] = stress_test_model("RandomForest", models["RandomForest"], X_train, X_test, y_train, y_test)
    results["MLP"] = stress_test_model("MLP", models["MLP"], X_train, X_test, y_train, y_test, scaler=scaler)

    print("\nFINAL SUMMARY")
    print('-'*60)
    for name, stats in results.items():
        print(f"{name}:")
        subtle_summary(name, stats)


if __name__ == "__main__":
    main()