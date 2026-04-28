import csv
from pathlib import Path

import numpy as np


class FeatureCSVLogger:
    def __init__(self, save_dir="features"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def save(self, features, gesture_file_path, headers=None):
        feature_array = np.asarray(features, dtype=float).reshape(1, -1)
        feature_path = self._build_feature_path(gesture_file_path)
        row_headers = list(headers) if headers is not None else None
        if row_headers is not None and len(row_headers) != feature_array.shape[1]:
            raise ValueError(
                f"Feature header count {len(row_headers)} does not match feature width "
                f"{feature_array.shape[1]}"
            )

        with feature_path.open(mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if row_headers is not None:
                writer.writerow(row_headers)
            writer.writerow(feature_array[0].tolist())

        print(f"[FEATURE LOGGER] Saved -> {feature_path.name}")
        return feature_path

    def _build_feature_path(self, gesture_file_path):
        gesture_name = Path(gesture_file_path).name
        if gesture_name.startswith("gesture-"):
            feature_name = gesture_name.replace("gesture-", "features-", 1)
        else:
            feature_name = f"features-{gesture_name}"

        return self.save_dir / feature_name
