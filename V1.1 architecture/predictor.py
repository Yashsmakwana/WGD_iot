from pathlib import Path

import numpy as np


class Predictor:
    def __init__(self, lda_model_path=None, rf_model_path=None, mlp_model_path=None, mlp_scaler_path=None):
        try:
            import joblib
        except ImportError as exc:
            raise ImportError("joblib is required to load the predictor models") from exc

        base_dir = Path(__file__).resolve().parent
        models_dir = base_dir / "models"

        rf_model_path = Path(rf_model_path or models_dir / "rf_model.pkl")
        mlp_model_path = Path(mlp_model_path or models_dir / "mlp_model.pkl")
        mlp_scaler_path = Path(mlp_scaler_path or models_dir / "mlp_scaler.pkl")

        self.rf_model = joblib.load(rf_model_path)
        self.mlp_model = joblib.load(mlp_model_path)
        self.mlp_scaler = joblib.load(mlp_scaler_path)
        self.expected_features = self._resolve_expected_feature_count()

    def predict(self, features: np.ndarray) -> str:
        feature_row = self._prepare_features(features)
        return self.rf_model.predict(feature_row)[0]

    def _prepare_features(self, features: np.ndarray) -> np.ndarray:
        feature_array = np.asarray(features, dtype=float)

        if feature_array.ndim == 2 and feature_array.shape[0] == 1:
            feature_array = feature_array.ravel()
        elif feature_array.ndim != 1:
            raise ValueError(f"Expected a 1D feature vector, got shape {feature_array.shape}")

        if feature_array.size < 25:
            raise ValueError(f"Expected at least 25 features, got {feature_array.size}")

        if self.expected_features is not None and feature_array.size != self.expected_features:
            raise ValueError(
                f"Feature width mismatch: model expects {self.expected_features}, "
                f"got {feature_array.size}"
            )

        if not np.all(np.isfinite(feature_array)):
            raise ValueError("Feature vector contains NaN or infinite values")

        return feature_array.reshape(1, -1)

    def _resolve_expected_feature_count(self):
        counts = []
        for name, model in (
            ("RandomForest", self.rf_model),
            ("MLP", self.mlp_model),
            ("MLP scaler", self.mlp_scaler),
        ):
            feature_count = getattr(model, "n_features_in_", None)
            if feature_count is not None:
                counts.append((name, int(feature_count)))

        unique_counts = {count for _, count in counts}
        if len(unique_counts) > 1:
            details = ", ".join(f"{name}={count}" for name, count in counts)
            raise ValueError(f"Loaded models disagree on feature width: {details}")

        return next(iter(unique_counts), None)
