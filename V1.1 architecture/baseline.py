import numpy as np


class BaselineCalibrator:
    """
    Baseline removal for IMU gesture windows.

    Expected columns:
    data[:, 0] = a_mag
    data[:, 1] = g_mag
    data[:, 2] = mx
    data[:, 3] = my
    data[:, 4] = mz
    """

    def __init__(
        self,
        mode="static",
        window_size=5,
        alpha=0.05,
        motion_threshold=0.15,
    ):
        self.mode = str(mode).lower()
        self.window_size = max(1, int(window_size))
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.motion_threshold = max(0.0, float(motion_threshold))

        self.baseline = None
        self.initial_buffer = []

    def apply(self, data: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=float)
        self._validate_input(data)

        if self.mode == "static":
            return self._static_baseline(data)

        if self.mode == "adaptive":
            return self._adaptive_baseline(data)

        raise ValueError(f"Unknown baseline mode: {self.mode}")

    def reset(self):
        self.baseline = None
        self.initial_buffer.clear()

    def _static_baseline(self, data):
        n = min(self.window_size, len(data))
        baseline = np.median(data[:n, 2:5], axis=0)

        corrected = data.copy()
        corrected[:, 2:5] -= baseline
        return corrected

    def _adaptive_baseline(self, data):
        if self.baseline is None:
            return self._initialize_baseline(data)

        motion_strength = self._compute_motion(data)
        if motion_strength < self.motion_threshold:
            self._update_baseline(data)

        return self._apply_baseline(data)

    def _initialize_baseline(self, data):
        for row in data:
            self.initial_buffer.append(row.copy())

            if len(self.initial_buffer) >= self.window_size:
                self.baseline = np.mean(self.initial_buffer, axis=0)
                self.initial_buffer.clear()
                break

        if self.baseline is None:
            return data.copy()

        return self._apply_baseline(data)

    def _compute_motion(self, data):
        a_mag = data[:, 0]
        return float(np.max(a_mag) - np.min(a_mag))

    def _update_baseline(self, data):
        current_mean = np.mean(data, axis=0)
        self.baseline = self.alpha * current_mean + (1 - self.alpha) * self.baseline

    def _apply_baseline(self, data):
        corrected = data.copy()
        corrected[:, 2:5] -= self.baseline[2:5]
        return corrected

    def _validate_input(self, data: np.ndarray) -> None:
        if data.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {data.shape}")
        if data.shape[0] == 0:
            raise ValueError("Cannot calibrate an empty gesture window")
        if data.shape[1] < 5:
            raise ValueError(
                f"Expected at least 5 columns [a_mag, g_mag, mx, my, mz], got {data.shape[1]}"
            )
        if not np.all(np.isfinite(data[:, :5])):
            raise ValueError("Gesture window contains NaN or infinite values")
