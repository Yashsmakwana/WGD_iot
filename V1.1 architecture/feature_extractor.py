import numpy as np


class FeatureExtractor:
    FEATURE_NAMES = [
        # Original features (22)
        "mean_a_mag",
        "std_a_mag",
        "mean_g_mag",
        "std_g_mag",
        "mean_mx",
        "mean_my",
        "mean_mz",
        "std_mx",
        "std_my",
        "std_mz",
        "max_mx",
        "min_mx",
        "max_my",
        "min_my",
        "max_mz",
        "min_mz",
        "zero_cross_mx",
        "zero_cross_my",
        "zero_cross_mz",
        "mean_abs_diff_mx",
        "mean_abs_diff_my",
        "mean_abs_diff_mz",
        # New directional features (13)
        "disp_x",
        "disp_y",
        "disp_z",
        "sum_dx",
        "sum_dy",
        "sum_dz",
        "pos_dx",
        "neg_dx",
        "pos_dy",
        "neg_dy",
        "pos_dz",
        "neg_dz",
        "dominant_axis",
        "dominant_axis_ratio",
        "signed_direction_strength",
        "axis_consistency",
        # Orientation-invariant features (12)
        "mean_mag",
        "std_mag",
        "max_mag",
        "min_mag",
        "mean_abs_dmag",
        "std_dmag",
        "mean_vertical",
        "std_vertical",
        "max_vertical",
        "min_vertical",
        "mean_h_mag",
        "std_h_mag",
    ]

    """
    Extracts robust features from IMU gesture window.

    Expected input format:
    data[:, 0] = a_mag
    data[:, 1] = g_mag
    data[:, 2] = mx
    data[:, 3] = my
    data[:, 4] = mz
    """

    def feature_names(self):
        return list(self.FEATURE_NAMES)

    def extract(self, data: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=float)
        self._validate_input(data)
        features = []

        a_mag = data[:, 0]
        g_mag = data[:, 1]
        mx = data[:, 2]
        my = data[:, 3]
        mz = data[:, 4]

        # ==============================
        # 1) INTENSITY
        # ==============================
        features.extend([
            np.mean(a_mag),
            np.std(a_mag),

            np.mean(g_mag),
            np.std(g_mag)
        ])

        # ==============================
        # 2) DIRECTION (MEAN)
        # ==============================
        features.extend([
            np.mean(mx),
            np.mean(my),
            np.mean(mz)
        ])

        # ==============================
        # 3) SPREAD (STD)
        # ==============================
        features.extend([
            np.std(mx),
            np.std(my),
            np.std(mz)
        ])

        # ==============================
        # 4) EXTREMES
        # ==============================
        features.extend([
            np.max(mx), np.min(mx),
            np.max(my), np.min(my),
            np.max(mz), np.min(mz)
        ])

        # ==============================
        # 5) ZERO CROSSINGS (ZIGZAG KEY)
        # ==============================
        features.extend([
            self._zero_crossings(mx),
            self._zero_crossings(my),
            self._zero_crossings(mz)
        ])

        # ==============================
        # 6) SMOOTHNESS (DIFF)
        # ==============================
        features.extend([
            self._mean_abs_diff(mx),
            self._mean_abs_diff(my),
            self._mean_abs_diff(mz)
        ])

        # ==============================
        # 7) NET DISPLACEMENT (DIRECTIONAL)
        # ==============================
        disp_x = mx[-1] - mx[0]
        disp_y = my[-1] - my[0]
        disp_z = mz[-1] - mz[0]
        
        features.extend([disp_x, disp_y, disp_z])

        # ==============================
        # 8) CUMULATIVE DIRECTIONAL MOVEMENT
        # ==============================
        sum_dx = np.sum(np.diff(mx))
        sum_dy = np.sum(np.diff(my))
        sum_dz = np.sum(np.diff(mz))
        
        features.extend([sum_dx, sum_dy, sum_dz])

        # ==============================
        # 9) POSITIVE vs NEGATIVE MOVEMENT BALANCE
        # ==============================
        diff_mx = np.diff(mx)
        diff_my = np.diff(my)
        diff_mz = np.diff(mz)
        
        pos_dx = np.sum(np.clip(diff_mx, 0, None))
        neg_dx = np.sum(np.clip(diff_mx, None, 0))
        
        pos_dy = np.sum(np.clip(diff_my, 0, None))
        neg_dy = np.sum(np.clip(diff_my, None, 0))
        
        pos_dz = np.sum(np.clip(diff_mz, 0, None))
        neg_dz = np.sum(np.clip(diff_mz, None, 0))
        
        features.extend([pos_dx, neg_dx, pos_dy, neg_dy, pos_dz, neg_dz])

        # ==============================
        # 10) DOMINANT AXIS INDEX
        # ==============================
        abs_displacements = np.array([abs(disp_x), abs(disp_y), abs(disp_z)])
        dominant_axis = np.argmax(abs_displacements).astype(float)
        
        features.append(dominant_axis)

        # ==============================
        # 11) ORIENTATION-INVARIANT DIRECTIONAL FEATURES
        # ==============================
        axis_sums = np.array([
            np.sum(np.abs(diff_mx)),
            np.sum(np.abs(diff_my)),
            np.sum(np.abs(diff_mz)),
        ])
        net_displacements = np.array([disp_x, disp_y, disp_z])
        dominant_sum_axis = int(np.argmax(axis_sums))

        dominant_ratio = np.max(axis_sums) / (np.sum(axis_sums) + 1e-6)
        signed_strength = np.max(np.abs(net_displacements))
        consistency = (
            abs(net_displacements[dominant_sum_axis]) /
            (axis_sums[dominant_sum_axis] + 1e-6)
        )

        features.extend([dominant_ratio, signed_strength, consistency])

        # ==============================
        # 12) ORIENTATION-INVARIANT FEATURES (NEW)
        # ==============================
        # 1) Magnitude-based features
        mag = np.sqrt(mx**2 + my**2 + mz**2)
        features.extend([
            np.mean(mag),
            np.std(mag),
            np.max(mag),
            np.min(mag)
        ])

        # 2) Magnitude delta
        dmag = np.diff(mag)
        features.extend([
            np.mean(np.abs(dmag)),
            np.std(dmag)
        ])

        # 3) Gravity-based vertical projection
        gx, gy, gz = np.mean(mx), np.mean(my), np.mean(mz)
        norm = np.sqrt(gx*gx + gy*gy + gz*gz) + 1e-8
        gx, gy, gz = gx/norm, gy/norm, gz/norm
        vertical = mx*gx + my*gy + mz*gz
        features.extend([
            np.mean(vertical),
            np.std(vertical),
            np.max(vertical),
            np.min(vertical)
        ])

        # 4) Horizontal motion magnitude
        proj = vertical[:, None] * np.array([gx, gy, gz])
        h = np.column_stack((mx, my, mz)) - proj
        h_mag = np.sqrt(h[:,0]**2 + h[:,1]**2 + h[:,2]**2)
        features.extend([
            np.mean(h_mag),
            np.std(h_mag)
        ])

        return np.array(features, dtype=float)

    # ==============================
    # HELPERS
    # ==============================
    def _zero_crossings(self, signal):
        return np.sum(signal[1:] * signal[:-1] < 0)

    def _mean_abs_diff(self, signal):
        if len(signal) < 2:
            return 0.0
        return np.mean(np.abs(np.diff(signal)))

    def _validate_input(self, data: np.ndarray) -> None:
        if data.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {data.shape}")
        if data.shape[0] == 0:
            raise ValueError("Cannot extract features from an empty gesture window")
        if data.shape[1] < 5:
            raise ValueError(
                f"Expected at least 5 columns [a_mag, g_mag, mx, my, mz], got {data.shape[1]}"
            )
        if not np.all(np.isfinite(data[:, :5])):
            raise ValueError("Gesture window contains NaN or infinite values")
