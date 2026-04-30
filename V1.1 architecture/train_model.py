import os
from collections import Counter
from pathlib import Path

import numpy as np

from baseline import BaselineCalibrator
from feature_extractor import FeatureExtractor


BASE_DIR = Path(__file__).resolve().parent
DATASET_CANDIDATES = [BASE_DIR / "datasets", BASE_DIR / "gestures"]
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
LDA_MODEL_PATH = MODELS_DIR / "lda_model.pkl"
RF_MODEL_PATH = MODELS_DIR / "rf_model.pkl"
PARTIAL_WINDOW_FRACTIONS = (0.4, 0.6, 0.8, 1.0)
MIN_WINDOW_SAMPLES = 6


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

    # Support logger format: seq,t_avg_us,mx,my,mz,a_mag,g_mag
    if raw.shape[1] >= 7:
        return raw[:, [5, 6, 2, 3, 4]]

    # Fallback to user-provided ordering assumptions.
    if raw.shape[1] >= 6:
        return raw[:, [4, 5, 1, 2, 3]]

    raise ValueError(f"Unexpected column count ({raw.shape[1]}) in {csv_path}")


def _iter_partial_windows(data: np.ndarray):
    n = len(data)
    emitted_ends = set()

    for fraction in PARTIAL_WINDOW_FRACTIONS:
        end = int(np.ceil(n * fraction))
        end = max(MIN_WINDOW_SAMPLES, min(end, n))

        if end < MIN_WINDOW_SAMPLES or end in emitted_ends:
            continue

        emitted_ends.add(end)
        yield data[:end]


def load_dataset():
    X, y = [], []
    dataset_path = _resolve_dataset_path()
    skipped_files = 0

    calibrator = BaselineCalibrator(mode="static")
    extractor = FeatureExtractor()

    for label in sorted(os.listdir(dataset_path)):
        label_path = dataset_path / label / "gestures"
        if not label_path.is_dir():
            continue

        for file_name in sorted(os.listdir(label_path)):
            csv_path = label_path / file_name
            if not csv_path.is_file() or csv_path.suffix.lower() != ".csv":
                continue

            try:
                data = _load_window(csv_path)
                if len(data) < MIN_WINDOW_SAMPLES:
                    raise ValueError(
                        f"Gesture has {len(data)} samples; minimum is {MIN_WINDOW_SAMPLES}"
                    )

                sample_features = []
                for window in _iter_partial_windows(data):
                    calibrated = calibrator.apply(window)
                    sample_features.append(extractor.extract(calibrated))
            except Exception as exc:
                skipped_files += 1
                print(f"[TRAIN WARN] Skipping {csv_path}: {exc}")
                continue

            X.extend(sample_features)
            y.extend([label] * len(sample_features))

    if not X:
        raise ValueError(
            f"No training samples found under: {dataset_path}. "
            "Expected layout: <dataset>/<label>/*.csv"
        )

    if skipped_files:
        print(f"[TRAIN] Skipped {skipped_files} invalid file(s)")

    return np.array(X), np.array(y), dataset_path


def split_dataset(X: np.ndarray, y: np.ndarray):
    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        raise ValueError("Training requires at least 2 different gesture labels.")

    if len(X) < 2:
        raise ValueError("Training requires at least 2 valid samples.")

    label_counts = Counter(y)
    if min(label_counts.values()) < 2 or len(X) < 2 * len(unique_labels):
        print(
            "[TRAIN WARN] Dataset too small for a reliable holdout split. "
            "Training on all samples; reported accuracy will be training accuracy."
        )
        return X, X, y, y, "training"

    try:
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for holdout splitting and model training"
        ) from exc

    return (
        *train_test_split(X, y, test_size=0.2, random_state=42, stratify=y),
        "holdout",
    )


def main():
    try:
        import joblib
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.metrics import accuracy_score
    except ImportError as exc:
        raise ImportError(
            "train_model.py requires joblib and scikit-learn to train and save the model"
        ) from exc

    X, y, dataset_path = load_dataset()
    print(f"Loaded {len(X)} samples from {dataset_path}")

    X_train, X_test, y_train, y_test, evaluation_mode = split_dataset(X, y)

    # Try multiple classifiers
    models = {
        'LDA': LinearDiscriminantAnalysis(),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42)
    }

    best_accuracy = 0
    best_model = None
    best_name = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{name} {evaluation_mode.capitalize()} Accuracy: {acc}")
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = name

    print(f"\nBest model: {best_name} with {best_accuracy:.4f} accuracy")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    lda_model = models['LDA']
    rf_model = models['RandomForest']

    joblib.dump(best_model, BEST_MODEL_PATH)
    joblib.dump(lda_model, LDA_MODEL_PATH)
    joblib.dump(rf_model, RF_MODEL_PATH)

    print(f"Best model ({best_name}) saved: {BEST_MODEL_PATH}")
    print(f"LDA model saved: {LDA_MODEL_PATH}")
    print(f"RandomForest model saved: {RF_MODEL_PATH}")


if __name__ == "__main__":
    main()
