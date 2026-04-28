import csv
from pathlib import Path

import numpy as np


class BaselineCSVLogger:
    HEADERS = ["a_mag", "g_mag", "mx", "my", "mz"]

    def __init__(self, save_dir="baseline"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def save(self, data, gesture_file_path, headers=None):
        baseline_array = np.asarray(data, dtype=float)
        if baseline_array.ndim == 1:
            baseline_array = baseline_array.reshape(1, -1)
        if baseline_array.ndim != 2 or baseline_array.shape[1] != len(self.HEADERS):
            raise ValueError(
                f"Expected baseline data shaped (n, {len(self.HEADERS)}), got {baseline_array.shape}"
            )

        baseline_path = self._build_baseline_path(gesture_file_path)
        row_headers = list(headers or self.HEADERS)
        if len(row_headers) != baseline_array.shape[1]:
            raise ValueError(
                f"Baseline header count {len(row_headers)} does not match data width "
                f"{baseline_array.shape[1]}"
            )

        with baseline_path.open(mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(row_headers)
            writer.writerows(baseline_array.tolist())

        print(f"[BASELINE LOGGER] Saved -> {baseline_path.name}")
        return baseline_path

    def _build_baseline_path(self, gesture_file_path):
        gesture_name = Path(gesture_file_path).name
        if gesture_name.startswith("gesture-"):
            baseline_name = gesture_name.replace("gesture-", "baseline-", 1)
        else:
            baseline_name = f"baseline-{gesture_name}"

        return self.save_dir / baseline_name
