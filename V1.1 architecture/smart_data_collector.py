#!/usr/bin/env python3
"""
Smart Data Collector - safer version.

Changes vs original:
- No probabilistic acceptance for gold samples
- Gold / review / rejected separation
- Ensemble agreement used as an extra sanity check
- Duplicate filtering uses consistent normalized distance
- Safer file handling and clearer stats
- Deterministic behavior via optional seed
"""

import csv
import sys
import shutil
import uuid
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import joblib

from feature_extractor import FeatureExtractor
from baseline import BaselineCalibrator


class SmartDataCollector:
    """Intelligent gesture data collection with quality filtering."""

    GESTURES = ["left_swipe", "right_swipe", "up_swipe", "down_swipe", "zigzag"]

    CONFIDENCE_THRESHOLD_HIGH = 0.85
    CONFIDENCE_THRESHOLD_MEDIUM = 0.60
    DIVERSITY_THRESHOLD = 0.15
    MAX_FEATURE_MEMORY = 200

    def __init__(self, base_dir=None, seed=42):
        self.base_dir = Path(base_dir).resolve() if base_dir else Path(__file__).resolve().parent
        self.gestures_dir = self.base_dir / "gestures"
        self.models_dir = self.base_dir / "models"

        self.gold_datasets_dir = self.base_dir / "gold_datasets"
        self.review_datasets_dir = self.base_dir / "review_datasets"
        self.rejected_datasets_dir = self.base_dir / "rejected_datasets"
        self.processed_dir = self.base_dir / "processed_gestures"
        self.hard_cases_dir = self.base_dir / "hard_cases"

        parent_gestures = self.base_dir.parent / "gestures"
        if not self.gestures_dir.exists() and parent_gestures.exists():
            self.gestures_dir = parent_gestures

        for root in [
            self.gold_datasets_dir,
            self.review_datasets_dir,
            self.rejected_datasets_dir,
            self.processed_dir,
            self.hard_cases_dir,
        ]:
            root.mkdir(parents=True, exist_ok=True)

        for gesture in self.GESTURES:
            (self.gold_datasets_dir / gesture).mkdir(parents=True, exist_ok=True)
            (self.review_datasets_dir / gesture).mkdir(parents=True, exist_ok=True)
            (self.rejected_datasets_dir / gesture).mkdir(parents=True, exist_ok=True)
            (self.hard_cases_dir / gesture).mkdir(parents=True, exist_ok=True)

        self.feature_extractor = FeatureExtractor()
        self.baseline_calibrator = BaselineCalibrator(method="stable", window_size=10)

        self.models = {}
        self.load_models()

        self.accepted_features = []
        self.feature_mean = None
        self.feature_std = None
        self.warned_no_accept = False
        self.rng = np.random.default_rng(seed)

        self.stats = {
            "total_processed": 0,
            "gold_saved": 0,
            "review_saved": 0,
            "rejected": 0,
            "duplicates_removed": 0,
            "low_conf_flagged": 0,
            "unknown_prediction": 0,
            "by_label": defaultdict(int),
            "by_bucket": defaultdict(int),
        }

        self.processed_files = set()

    def load_models(self):
        """Load trained models."""
        model_paths = {
            "rf": self.models_dir / "rf_model.pkl",
            "lda": self.models_dir / "lda_model.pkl",
            "mlp": self.models_dir / "mlp_model.pkl",
        }

        for name, path in model_paths.items():
            if path.exists():
                try:
                    self.models[name] = joblib.load(path)
                    print(f"[INIT] {name.upper()} model loaded")
                except Exception as e:
                    print(f"[WARN] Failed to load {name.upper()} model: {e}")
            else:
                print(f"[WARN] {name.upper()} model not found")

        if not self.models:
            raise RuntimeError("No models found in models/")

    def process_sensor_data(self, csv_path):
        """
        Load and reformat sensor data from CSV file.

        CSV format: seq, t_avg_us, mx, my, mz, a_mag, g_mag
        Output format: [[a_mag, g_mag, mx, my, mz], ...]
        """
        rows = []
        try:
            with csv_path.open("r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        a_mag = float(row["a_mag"])
                        g_mag = float(row["g_mag"])
                        mx = float(row["mx"])
                        my = float(row["my"])
                        mz = float(row["mz"])
                        rows.append([a_mag, g_mag, mx, my, mz])
                    except (KeyError, ValueError, TypeError):
                        continue

            if not rows:
                return None

            return np.asarray(rows, dtype=float)
        except Exception as e:
            print(f"[ERROR] Failed to process {csv_path.name}: {e}")
            return None

    def _primary_model(self):
        """Prefer RF, then LDA, then MLP."""
        for key in ("rf", "lda", "mlp"):
            if key in self.models:
                return self.models[key], key
        return None, None

    def _predict_with_model(self, model, features):
        """Return prediction and confidence for a single model."""
        prediction = model.predict(features)[0]

        confidence = None
        proba = None
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(features)[0]
                confidence = float(np.max(proba))
            except Exception:
                proba = None
                confidence = None

        return prediction, confidence, proba

    def extract_and_predict(self, data):
        """Extract features and run prediction."""
        try:
            data_cal = self.baseline_calibrator.apply(data)
            features = self.feature_extractor.extract(data_cal)
            features = np.asarray(features, dtype=float).reshape(1, -1)

            primary_model, primary_name = self._primary_model()
            if primary_model is None:
                return None

            prediction, confidence, proba = self._predict_with_model(primary_model, features)

            # Optional ensemble agreement check
            votes = []
            confidences = []
            for name, model in self.models.items():
                try:
                    p, c, _ = self._predict_with_model(model, features)
                    votes.append(p)
                    if c is not None:
                        confidences.append(c)
                except Exception:
                    continue

            vote_counts = defaultdict(int)
            for v in votes:
                vote_counts[v] += 1

            consensus_label = None
            consensus_votes = 0
            if vote_counts:
                consensus_label = max(vote_counts.items(), key=lambda x: x[1])[0]
                consensus_votes = vote_counts[consensus_label]

            ensemble_agreement = 0.0
            if votes:
                ensemble_agreement = consensus_votes / len(votes)

            if confidence is None:
                confidence = float(np.mean(confidences)) if confidences else 0.0

            return {
                "features": features[0],
                "prediction": prediction,
                "confidence": float(confidence),
                "proba": proba,
                "primary_model": primary_name,
                "ensemble_agreement": float(ensemble_agreement),
                "consensus_label": consensus_label,
                "num_votes": len(votes),
            }

        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            return None

    def get_confidence_level(self, confidence):
        if confidence >= self.CONFIDENCE_THRESHOLD_HIGH:
            return "high"
        if confidence >= self.CONFIDENCE_THRESHOLD_MEDIUM:
            return "medium"
        return "low"

    def _update_feature_stats(self):
        """Recompute normalization stats from accepted features."""
        if len(self.accepted_features) < 2:
            self.feature_mean = None
            self.feature_std = None
            return

        arr = np.asarray(self.accepted_features, dtype=float)
        self.feature_mean = np.mean(arr, axis=0)
        self.feature_std = np.std(arr, axis=0) + 1e-8

    def is_duplicate(self, new_features):
        """Check for near-duplicate sample using normalized Euclidean distance."""
        if not self.accepted_features:
            return False

        if self.feature_mean is None or self.feature_std is None:
            self._update_feature_stats()

        new_features = np.asarray(new_features, dtype=float)

        if self.feature_mean is not None and self.feature_std is not None:
            new_norm = (new_features - self.feature_mean) / self.feature_std
            accepted_norm = [
                (np.asarray(existing, dtype=float) - self.feature_mean) / self.feature_std
                for existing in self.accepted_features
            ]
        else:
            new_norm = new_features
            accepted_norm = [np.asarray(existing, dtype=float) for existing in self.accepted_features]

        for existing in accepted_norm:
            distance = np.linalg.norm(new_norm - existing)
            if distance < self.DIVERSITY_THRESHOLD:
                return True

        return False

    def decide_bucket(self, result):
        """
        Decide where a sample goes:
        - gold: strong agreement, high confidence, not duplicate
        - review: plausible but not strong enough
        - rejected: weak / unknown / duplicate
        """
        prediction = result["prediction"]
        confidence = result["confidence"]
        conf_level = self.get_confidence_level(confidence)
        agreement = result["ensemble_agreement"]
        consensus = result["consensus_label"]
        features = result["features"]

        if self.is_duplicate(features):
            return {
                "bucket": "rejected",
                "reason": "duplicate",
                "label": prediction,
                "conf_level": conf_level,
            }

        if prediction not in self.GESTURES:
            return {
                "bucket": "rejected",
                "reason": f"unknown_prediction ({prediction})",
                "label": "unknown",
                "conf_level": conf_level,
            }

        # Strongest path: gold
        if (
            conf_level == "high"
            and agreement >= 0.67
            and consensus == prediction
        ):
            return {
                "bucket": "gold",
                "reason": "high_confidence_with_ensemble_agreement",
                "label": prediction,
                "conf_level": conf_level,
            }

        # Middle path: review
        if conf_level in ("high", "medium"):
            return {
                "bucket": "review",
                "reason": "needs_manual_review",
                "label": prediction,
                "conf_level": conf_level,
            }

        # Low confidence: reject or keep as hard case if it is at least a known class
        return {
            "bucket": "rejected",
            "reason": "low_confidence",
            "label": prediction,
            "conf_level": conf_level,
        }

    def _unique_name(self, prefix, original_name):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short = uuid.uuid4().hex[:8]
        return f"{prefix}-{stamp}-{short}-{original_name}"

    def save_sample(self, csv_path, result, bucket):
        """Save accepted sample into its bucket."""
        try:
            label = result["prediction"]
            original_name = csv_path.name
            filename = original_name

            if bucket == "gold":
                output_dir = self.gold_datasets_dir / label
            elif bucket == "review":
                output_dir = self.review_datasets_dir / label
            elif bucket == "rejected":
                output_dir = self.rejected_datasets_dir / label
            else:
                output_dir = self.hard_cases_dir / label

            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / filename

            shutil.copy2(csv_path, output_path)

            if bucket == "gold":
                self.accepted_features.append(np.asarray(result["features"], dtype=float))
                if len(self.accepted_features) > self.MAX_FEATURE_MEMORY:
                    self.accepted_features.pop(0)
                self._update_feature_stats()

            print(
                f"[SAVED:{bucket.upper()}] {label} -> {output_path.name} | "
                f"pred={label} | conf={result['confidence']:.2f} | "
                f"agree={result['ensemble_agreement']:.2f}"
            )

            return output_path

        except Exception as e:
            print(f"[ERROR] Failed to save sample: {e}")
            return None

    def print_stats(self):
        print("\n" + "-" * 60)
        print("SESSION STATS")
        print("-" * 60)
        print(f"Total processed: {self.stats['total_processed']}")
        print(f"Gold saved: {self.stats['gold_saved']}")
        print(f"Review saved: {self.stats['review_saved']}")
        print(f"Rejected: {self.stats['rejected']}")
        print(f"Duplicates removed: {self.stats['duplicates_removed']}")
        print(f"Low confidence flagged: {self.stats['low_conf_flagged']}")
        print(f"Unknown prediction: {self.stats['unknown_prediction']}")

        if self.stats["by_label"]:
            print("By label:")
            for label, count in self.stats["by_label"].items():
                print(f"  {label}: {count}")

        if self.stats["by_bucket"]:
            print("By bucket:")
            for bucket, count in self.stats["by_bucket"].items():
                print(f"  {bucket}: {count}")

        print("-" * 60 + "\n")

    def _archive_processed_file(self, csv_path):
        """Move processed original file into archive."""
        try:
            target = self.processed_dir / csv_path.name
            if target.exists():
                target = self.processed_dir / self._unique_name("processed", csv_path.name)
            shutil.move(str(csv_path), str(target))
        except Exception as e:
            print(f"[WARN] Could not archive {csv_path.name}: {e}")

    def process_existing_gestures(self):
        """Batch process all existing gesture files once."""
        print(f"\n[PROCESSING] Scanning {self.gestures_dir}/ for existing files")

        gesture_files = sorted(self.gestures_dir.glob("gesture-*.csv"))

        root_dir = self.base_dir.parent
        root_gesture_files = sorted(root_dir.glob("gesture_*.csv"))
        gesture_files.extend(root_gesture_files)

        # Deduplicate by resolved path
        unique_files = []
        seen = set()
        for p in gesture_files:
            try:
                key = str(p.resolve())
            except Exception:
                key = str(p)
            if key not in seen:
                seen.add(key)
                unique_files.append(p)

        if not unique_files:
            print("[INFO] No gesture files found.")
            return

        for csv_path in unique_files:
            try:
                if not csv_path.exists():
                    continue

                file_key = str(csv_path.resolve())
                if file_key in self.processed_files:
                    continue
                self.processed_files.add(file_key)

                data = self.process_sensor_data(csv_path)
                if data is None:
                    self._archive_processed_file(csv_path)
                    continue

                result = self.extract_and_predict(data)
                if result is None:
                    self._archive_processed_file(csv_path)
                    continue

                self.stats["total_processed"] += 1

                decision = self.decide_bucket(result)
                bucket = decision["bucket"]
                label = decision["label"]

                if bucket == "gold":
                    self.save_sample(csv_path, result, "gold")
                    self.stats["gold_saved"] += 1
                    self.stats["by_label"][label] += 1
                    self.stats["by_bucket"]["gold"] += 1

                elif bucket == "review":
                    self.save_sample(csv_path, result, "review")
                    self.stats["review_saved"] += 1
                    self.stats["by_label"][label] += 1
                    self.stats["by_bucket"]["review"] += 1

                else:
                    self.stats["rejected"] += 1
                    self.stats["by_bucket"]["rejected"] += 1

                    if decision["conf_level"] == "low":
                        self.stats["low_conf_flagged"] += 1

                    if "unknown_prediction" in decision["reason"]:
                        self.stats["unknown_prediction"] += 1
                        hard_dir = self.hard_cases_dir / "unknown"
                        hard_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(csv_path, hard_dir / self._unique_name("unknown", csv_path.name))
                    else:
                        hard_dir = self.hard_cases_dir / label
                        hard_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(csv_path, hard_dir / self._unique_name("hard", csv_path.name))

                    print(
                        f"[REJECTED] pred={result['prediction']} | conf={result['confidence']:.2f} | "
                        f"agree={result['ensemble_agreement']:.2f} | reason={decision['reason']}"
                    )

                    if decision["reason"] == "duplicate":
                        self.stats["duplicates_removed"] += 1

                if (
                    self.stats["total_processed"] >= 10
                    and self.stats["gold_saved"] == 0
                    and not self.warned_no_accept
                ):
                    print("\n[WARNING] No gold samples accepted after 10 processed.")
                    print("Possible reasons:")
                    print("  - Models are misaligned with current data")
                    print("  - Input data quality is poor")
                    print("  - Gesture classes are not matching model labels")
                    print()
                    self.warned_no_accept = True

                self._archive_processed_file(csv_path)

            except Exception as e:
                print(f"[ERROR] {csv_path.name}: {e}")

        self.print_stats()

        gold_rate = self.stats["gold_saved"] / max(1, self.stats["total_processed"])
        print(f"[INFO] Gold acceptance rate: {gold_rate:.1%}")

        if gold_rate < 0.2 and self.stats["total_processed"] > 0:
            print("[INSIGHT] Gold acceptance is low. Manual review is probably needed.")

    def run(self):
        """Start the data collector."""
        print("=" * 60)
        print("SMART DATA COLLECTOR - Safer Batch Processing")
        print("=" * 60)

        self.accepted_features = []
        self.feature_mean = None
        self.feature_std = None
        self.warned_no_accept = False

        for gesture in self.GESTURES:
            self.stats["by_label"][gesture] = 0
            self.stats["by_bucket"][gesture] = 0

        self.process_existing_gestures()
        print("[DONE] Batch processing complete!")


def main():
    try:
        collector = SmartDataCollector()
        collector.run()
    except Exception as e:
        print(f"[FATAL] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()