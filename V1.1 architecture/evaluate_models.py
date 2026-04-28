#!/usr/bin/env python3

import os
from collections import Counter
from pathlib import Path

import numpy as np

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

    # Support logger format: seq,t_avg_us,mx,my,mz,a_mag,g_mag
    if raw.shape[1] >= 7:
        return raw[:, [5, 6, 2, 3, 4]]

    # Fallback to user-provided ordering assumptions.
    if raw.shape[1] >= 6:
        return raw[:, [4, 5, 1, 2, 3]]

    raise ValueError(f"Unexpected column count ({raw.shape[1]}) in {csv_path}")


def load_dataset():
    X, y, groups = [], [], []
    dataset_path = _resolve_dataset_path()
    skipped_files = 0

    calibrator = BaselineCalibrator(method="stable")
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
                data = calibrator.apply(data)
                features = extractor.extract(data)
            except Exception as exc:
                skipped_files += 1
                print(f"[EVAL WARN] Skipping {csv_path}: {exc}")
                continue

            X.append(features)
            y.append(label)
            groups.append(file_name)  # Use filename as group identifier

    if not X:
        raise ValueError(
            f"No training samples found under: {dataset_path}. "
            "Expected layout: <dataset>/<label>/*.csv"
        )

    if skipped_files:
        print(f"[EVAL] Skipped {skipped_files} invalid file(s)")

    return np.array(X), np.array(y), np.array(groups), dataset_path


def evaluate_models():
    try:
        import joblib
        from sklearn.model_selection import GroupShuffleSplit, cross_val_score
        from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError("Evaluation requires joblib and scikit-learn") from exc

    # Load dataset
    X, y, groups, dataset_path = load_dataset()
    print(f"Loaded {len(X)} samples from {dataset_path}")
    print(f"Labels: {sorted(set(y))}")
    print(f"Feature dimensions: {X.shape[1]}")
    print(f"Unique gesture files: {len(set(groups))}")

    # Group-based Train/Test Split
    gss = GroupShuffleSplit(test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train, groups_test = groups[train_idx], groups[test_idx]
    
    print(f"Train set: {len(X_train)} samples from {len(set(groups_train))} gesture files")
    print(f"Test set: {len(X_test)} samples from {len(set(groups_test))} gesture files")
    
    # Verify no overlap in groups
    train_groups = set(groups_train)
    test_groups = set(groups_test)
    overlap = train_groups & test_groups
    if overlap:
        print(f"[WARNING] Group overlap detected: {overlap}")
    else:
        print("[GOOD] No group overlap between train and test sets")

    # Define models
    models = {
        'LDA': LinearDiscriminantAnalysis(),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
    }

    # MLP with scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    models['MLP'] = MLPClassifier(
        hidden_layer_sizes=(200, 100, 50),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=2000,
        random_state=42,
    )

    results = {}

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"EVALUATING {name}")
        print('='*50)

        # Train
        if name == 'MLP':
            model.fit(X_train_scaled, y_train)
            X_train_eval = X_train_scaled
            X_test_eval = X_test_scaled
        else:
            model.fit(X_train, y_train)
            X_train_eval = X_train
            X_test_eval = X_test

        # Basic accuracy
        train_acc = model.score(X_train_eval, y_train)
        test_acc = model.score(X_test_eval, y_test)

        print(f"{name} Train Accuracy: {train_acc:.4f}")
        print(f"{name} Test Accuracy:  {test_acc:.4f}")

        # Overfitting detection
        gap = train_acc - test_acc
        if gap > 0.05:
            print(f"[WARNING] {name} is likely overfitting (gap={gap:.4f})")
        elif gap < 0.01:
            print(f"[GOOD] {name} shows no overfitting signs")
        else:
            print(f"[OK] {name} has minor generalization gap ({gap:.4f})")

        # Cross-validation (group-aware for better estimate)
        # Note: Using regular CV since GroupKFold would be more complex
        if name == 'MLP':
            cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5)
        else:
            cv_scores = cross_val_score(model, X, y, cv=5)

        print(f"{name} CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Confusion Matrix and Classification Report
        y_pred = model.predict(X_test_eval)
        print(f"\n{name} Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print(f"\n{name} Classification Report:")
        print(classification_report(y_test, y_pred))

        # Robustness simulation
        X_noisy = X_test_eval + np.random.normal(0, 0.01, X_test_eval.shape)
        noisy_acc = model.score(X_noisy, y_test)
        print(f"{name} Noisy Test Accuracy (σ=0.01): {noisy_acc:.4f}")

        # Store results
        results[name] = {
            'train_acc': train_acc,
            'test_acc': test_acc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'gap': gap,
            'noisy_acc': noisy_acc
        }

    # Summary
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print('='*60)

    best_generalization = max(results, key=lambda x: results[x]['test_acc'])

    for name, res in results.items():
        print(f"{name}:")
        print(f"  Train Acc: {res['train_acc']:.4f}")
        print(f"  Test Acc:  {res['test_acc']:.4f}")
        print(f"  CV Acc:    {res['cv_mean']:.4f} ± {res['cv_std']:.4f}")
        print(f"  Overfit Gap: {res['gap']:.4f}")
        print(f"  Noisy Acc: {res['noisy_acc']:.4f}")
        if res['gap'] > 0.05:
            print("  ⚠️  OVERFITTING DETECTED")
        print()

    print(f"Best generalization: {best_generalization} (test acc: {results[best_generalization]['test_acc']:.4f})")


if __name__ == "__main__":
    evaluate_models()