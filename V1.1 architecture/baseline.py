# import numpy as np


# class BaselineCalibrator:
#     """
#     Handles baseline removal for IMU gesture windows.

#     Expected data format:
#     data[:, 0] = a_mag
#     data[:, 1] = g_mag
#     data[:, 2] = mx
#     data[:, 3] = my
#     data[:, 4] = mz
#     """

#     def __init__(self, method="stable", window_size=10):
#         self.method = method
#         self.window_size = max(1, int(window_size))

#     # ==============================
#     # Public API
#     # ==============================
#     def apply(self, data: np.ndarray) -> np.ndarray:
#         """
#         Returns baseline-corrected copy of data
#         """
#         data = np.asarray(data, dtype=float)
#         self._validate_input(data)
#         data = data.copy()

#         baseline = self._compute_baseline(data)

#         # subtract from mx, my, mz
#         data[:, 2:5] -= baseline

#         return data

#     def _validate_input(self, data: np.ndarray) -> None:
#         if data.ndim != 2:
#             raise ValueError(f"Expected 2D input array, got shape {data.shape}")
#         if data.shape[0] == 0:
#             raise ValueError("Cannot calibrate an empty gesture window")
#         if data.shape[1] < 5:
#             raise ValueError(
#                 f"Expected at least 5 columns [a_mag, g_mag, mx, my, mz], got {data.shape[1]}"
#             )

#     # ==============================
#     # Baseline Methods
#     # ==============================
#     def _compute_baseline(self, data: np.ndarray) -> np.ndarray:
#         if self.method == "first":
#             return self._first_samples(data)

#         elif self.method == "stable":
#             return self._stable_region(data)

#         else:
#             raise ValueError(f"Unknown method: {self.method}")

#     def _first_samples(self, data):
#         """
#         Simple baseline using first N samples
#         """
#         return np.mean(data[:self.window_size, 2:5], axis=0)

#     def _stable_region(self, data):
#         """
#         More robust: find lowest-motion region using a_mag
#         """
#         a_mag = data[:, 0]

#         # find index of lowest motion
#         idx = np.argmin(a_mag)

#         start = max(0, idx - self.window_size // 2)
#         end = min(len(data), idx + self.window_size // 2)

#         return np.mean(data[start:end, 2:5], axis=0)
import numpy as np


class BaselineCalibrator:
    """
    Dual-mode calibrator:

    mode="static"  → for training (deterministic)
    mode="adaptive" → for real-time (stateful)
    """

    def __init__(
        self,
        mode="static",              # 🔥 NEW
        window_size=5,
        alpha=0.05,
        motion_threshold=0.15
    ):
        self.mode = mode
        self.window_size = window_size
        self.alpha = alpha
        self.motion_threshold = motion_threshold

        # adaptive state
        self.baseline = None
        self.initial_buffer = []

    # ==========================
    # MAIN APPLY
    # ==========================
    def apply(self, data: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=float)

        if data.ndim != 2 or data.shape[1] < 5:
            raise ValueError("Expected shape (n, 5)")

        if self.mode == "static":
            return self._static_baseline(data)

        elif self.mode == "adaptive":
            return self._adaptive_baseline(data)

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    # ==========================
    # STATIC (TRAINING SAFE)
    # ==========================
    def _static_baseline(self, data):
        n = min(self.window_size, len(data))
        baseline = np.median(data[:n, 2:5], axis=0)

        corrected = data.copy()
        corrected[:, 2:5] -= baseline
        return corrected

    # ==========================
    # ADAPTIVE (REAL-TIME)
    # ==========================
    def _adaptive_baseline(self, data):
        if self.baseline is None:
            return self._initialize_baseline(data)

        motion_strength = self._compute_motion(data)

        if motion_strength < self.motion_threshold:
            self._update_baseline(data)

        return self._apply_baseline(data)

    def _initialize_baseline(self, data):
        for row in data:
            self.initial_buffer.append(row)

            if len(self.initial_buffer) >= self.window_size:
                self.baseline = np.mean(self.initial_buffer, axis=0)
                self.initial_buffer.clear()
                break

        if self.baseline is None:
            return data

        return self._apply_baseline(data)

    def _compute_motion(self, data):
        a_mag = data[:, 0]
        return float(np.max(a_mag) - np.min(a_mag))

    def _update_baseline(self, data):
        current_mean = np.mean(data, axis=0)
        self.baseline = (
            self.alpha * current_mean +
            (1 - self.alpha) * self.baseline
        )

    def _apply_baseline(self, data):
        corrected = data.copy()
        corrected[:, 2:5] -= self.baseline[2:5]
        return corrected