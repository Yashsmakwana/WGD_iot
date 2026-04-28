import numpy as np
from pathlib import Path


class Predictor:
    # Robustness thresholds
    MOTION_THRESHOLD = 0.1  # Reduced for less strict filtering
    
    # Gesture categories by axis (removed dominant axis enforcement)
    def __init__(self, lda_model_path=None, rf_model_path=None, mlp_model_path=None, mlp_scaler_path=None):
        try:
            import joblib
        except ImportError as exc:
            raise ImportError("joblib is required to load the predictor model") from exc

        # Use absolute paths if not provided
        base_dir = Path(__file__).resolve().parent
        models_dir = base_dir / "models"
        
        if lda_model_path is None:
            lda_model_path = models_dir / "lda_model.pkl"
        if rf_model_path is None:
            rf_model_path = models_dir / "rf_model.pkl"
        if mlp_model_path is None:
            mlp_model_path = models_dir / "mlp_model.pkl"
        if mlp_scaler_path is None:
            mlp_scaler_path = models_dir / "mlp_scaler.pkl"

        self.lda_model = joblib.load(lda_model_path)
        self.rf_model = joblib.load(rf_model_path)
        self.mlp_model = joblib.load(mlp_model_path)
        self.mlp_scaler = joblib.load(mlp_scaler_path)

        # print(self.lda_model.coef_)
        # print(self.lda_model.intercept_)
        # print(self.mlp_scaler.mean_)
        # print(self.mlp_scaler.scale_)

    def predict(self, features: np.ndarray):
        features = features.reshape(1, -1)
        
        # Extract directional features for motion threshold
        disp_x = features[0, 22]
        disp_y = features[0, 23]
        disp_z = features[0, 24]
        
        # Light motion threshold check (reduced strictness)
        motion_strength = abs(disp_x) + abs(disp_y) + abs(disp_z)
        if motion_strength < self.MOTION_THRESHOLD:
            return "no_gesture | Motion too weak"
        
        # Get model predictions (no diagonal or axis filtering)
        lda_pred = self.lda_model.predict(features)[0]
        rf_pred = self.rf_model.predict(features)[0]
        
        # Scale features for MLP
        features_scaled = self.mlp_scaler.transform(features)
        mlp_pred = self.mlp_model.predict(features_scaled)[0]
        
        # Consensus logic
        if lda_pred == rf_pred == mlp_pred:
            final = lda_pred
            confidence = "high"
        elif rf_pred == mlp_pred:
            final = rf_pred
            confidence = "medium"
        elif lda_pred == rf_pred:
            final = lda_pred
            confidence = "medium"
        elif lda_pred == mlp_pred:
            final = lda_pred
            confidence = "medium"
        else:
            final = "no_gesture"
            confidence = "low"
        
        return f"LDA: {lda_pred} | RF: {rf_pred} | MLP: {mlp_pred} | Final: {final} | Confidence: {confidence} "
