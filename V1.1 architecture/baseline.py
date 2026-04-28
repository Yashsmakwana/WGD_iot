import numpy as np


class BaselineCalibrator:
    """
    Handles baseline removal for IMU gesture windows.

    Expected data format:
    data[:, 0] = a_mag
    data[:, 1] = g_mag
    data[:, 2] = mx
    data[:, 3] = my
    data[:, 4] = mz
    """

    def __init__(self, method="stable", window_size=10):
        self.method = method
        self.window_size = max(1, int(window_size))

    # ==============================
    # Public API
    # ==============================
    def apply(self, data: np.ndarray) -> np.ndarray:
        """
        Returns baseline-corrected copy of data
        """
        data = np.asarray(data, dtype=float)
        self._validate_input(data)
        data = data.copy()

        baseline = self._compute_baseline(data)

        # subtract from mx, my, mz
        data[:, 2:5] -= baseline

        return data

    def _validate_input(self, data: np.ndarray) -> None:
        if data.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {data.shape}")
        if data.shape[0] == 0:
            raise ValueError("Cannot calibrate an empty gesture window")
        if data.shape[1] < 5:
            raise ValueError(
                f"Expected at least 5 columns [a_mag, g_mag, mx, my, mz], got {data.shape[1]}"
            )

    # ==============================
    # Baseline Methods
    # ==============================
    def _compute_baseline(self, data: np.ndarray) -> np.ndarray:
        if self.method == "first":
            return self._first_samples(data)

        elif self.method == "stable":
            return self._stable_region(data)

        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _first_samples(self, data):
        """
        Simple baseline using first N samples
        """
        return np.mean(data[:self.window_size, 2:5], axis=0)

    def _stable_region(self, data):
        """
        More robust: find lowest-motion region using a_mag
        """
        a_mag = data[:, 0]

        # find index of lowest motion
        idx = np.argmin(a_mag)

        start = max(0, idx - self.window_size // 2)
        end = min(len(data), idx + self.window_size // 2)

        return np.mean(data[start:end, 2:5], axis=0)
