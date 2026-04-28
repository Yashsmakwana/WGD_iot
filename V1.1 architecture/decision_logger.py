import csv
import time
from pathlib import Path


class DecisionCSVLogger:
    HEADERS = [
        "time",
        "gesture",
        "confidence",
        "intensity",
        "action",
        "context",
        "status",
        "raw_prediction",
        "source_file",
    ]

    def __init__(self, save_dir="decision"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def save(self, decision_record, gesture_file_path):
        if not isinstance(decision_record, dict):
            raise ValueError("decision_record must be a dict")
        
        if gesture_file_path is None:
            print("[DECISION LOGGER] ERROR: gesture_file_path is None, cannot save decision")
            return None

        decision_path = self._build_decision_path(gesture_file_path)
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            intensity = float(decision_record.get("intensity", 0.0))
        except (TypeError, ValueError):
            intensity = 0.0

        row = [
            timestamp,
            decision_record.get("gesture", ""),
            decision_record.get("confidence", ""),
            intensity,
            decision_record.get("action", ""),
            decision_record.get("context", ""),
            decision_record.get("status", "unknown"),
            decision_record.get("raw_prediction", ""),
            Path(gesture_file_path).name if gesture_file_path else "",
        ]

        # Ensure directory exists
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        with decision_path.open(mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(self.HEADERS)
            writer.writerow(row)

        print(f"[DECISION LOGGER] Saved -> {decision_path.name}")
        return decision_path

    def _build_decision_path(self, gesture_file_path):
        gesture_name = Path(gesture_file_path).name
        if gesture_name.startswith("gesture-"):
            decision_name = gesture_name.replace("gesture-", "decision-", 1)
        else:
            decision_name = f"decision-{gesture_name}"

        return self.save_dir / decision_name
