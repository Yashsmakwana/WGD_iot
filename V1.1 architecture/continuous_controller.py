import numpy as np


class ContinuousController:
    def __init__(self):
        self.prev_intensity = 0.0
        self.smoothing_factor = 0.3
        self.dead_zone = 0.05
        self.max_step = 10
        self.normalization_min = 0.0
        self.normalization_max = 2.0

    def compute_intensity(self, data):
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] < 1:
            return 0.0

        # data shape: [N, 5] -> [a_mag, g_mag, mx, my, mz]
        a_mag = data[:, 0]

        intensity = np.max(a_mag) - np.min(a_mag)
        return float(intensity)

    def normalize(self, intensity, min_val=None, max_val=None):
        if min_val is None:
            min_val = self.normalization_min
        if max_val is None:
            max_val = self.normalization_max

        norm = (intensity - min_val) / (max_val - min_val + 1e-8)
        return float(np.clip(norm, 0.0, 1.0))

    def smooth(self, value):
        smoothed = (
            self.smoothing_factor * self.prev_intensity
            + (1 - self.smoothing_factor) * value
        )
        self.prev_intensity = smoothed
        return smoothed

    def compute_step(self, norm_intensity):
        if norm_intensity < self.dead_zone:
            return 0

        step = int((norm_intensity * self.max_step) + 1e-8)
        return min(step, self.max_step)

    def compute_control(self, data):
        intensity = self.compute_intensity(data)
        norm_intensity = self.normalize(intensity)
        smooth_intensity = self.smooth(norm_intensity)

        if norm_intensity < self.dead_zone:
            step = 0
        else:
            step = self.compute_step(smooth_intensity)

        return {
            "intensity": intensity,
            "norm_intensity": norm_intensity,
            "smooth_intensity": smooth_intensity,
            "step": min(step, self.max_step),
        }
