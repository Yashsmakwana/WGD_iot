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
    Hybrid real-time baseline calibrator.

    Features:
    - Fast initialization (first N samples)
    - Adaptive smoothing (EMA)
    - Motion-aware freeze (prevents drift during gesture)
    """

    def __init__(
        self,
        window_size=5,
        alpha=0.05,                 # smoothing factor
        motion_threshold=0.15       # freeze threshold
    ):
        self.window_size = window_size
        self.alpha = alpha
        self.motion_threshold = motion_threshold

        self.baseline = None
        self.initial_buffer = []

    # ==========================
    # MAIN APPLY
    # ==========================
    def apply(self, data: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=float)

        if data.ndim != 2 or data.shape[1] < 5:
            raise ValueError("Expected shape (n, 5)")

        # Step 1: Initialize baseline quickly
        if self.baseline is None:
            return self._initialize_baseline(data)

        # Step 2: Compute motion strength
        motion_strength = self._compute_motion(data)

        # Step 3: Update baseline only if stable
        if motion_strength < self.motion_threshold:
            self._update_baseline(data)

        # Step 4: Apply correction
        return self._apply_baseline(data)

    # ==========================
    # INITIALIZATION
    # ==========================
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

    # ==========================
    # MOTION DETECTION
    # ==========================
    def _compute_motion(self, data):
        # use a_mag variation
        a_mag = data[:, 0]
        return float(np.max(a_mag) - np.min(a_mag))

    # ==========================
    # BASELINE UPDATE (EMA)
    # ==========================
    def _update_baseline(self, data):
        current_mean = np.mean(data, axis=0)

        self.baseline = (
            self.alpha * current_mean +
            (1 - self.alpha) * self.baseline
        )

    # ==========================
    # APPLY BASELINE
    # ==========================
    def _apply_baseline(self, data):
        # subtract only orientation-related axes (mx, my, mz)
        corrected = data.copy()

        # keep a_mag, g_mag unchanged
        corrected[:, 2:] = corrected[:, 2:] - self.baseline[2:]

        return corrected