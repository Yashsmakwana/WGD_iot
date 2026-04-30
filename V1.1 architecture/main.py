import argparse
import os
import queue
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from baseline import BaselineCalibrator
from baseline_logger import BaselineCSVLogger
from continuous_controller import ContinuousController
from decision_layer import DecisionLayer
from decision_logger import DecisionCSVLogger
from diagnostics import DiagnosticsModule
from feature_extractor import FeatureExtractor
from feature_logger import FeatureCSVLogger
from logger import CSVLogger
from predictor import Predictor
from router import UDPReceiver


DEFAULT_PORT = 5005
PORT_ENV_VAR = "WGD_UDP_PORT"
DEFAULT_IDLE_TIMEOUT = 0.15
MIN_IDLE_TIMEOUT = 0.05
REALTIME_MIN_SAMPLES = 15
REALTIME_WINDOW_SIZE = 20
PREDICTION_BUFFER_SIZE = 5
PREDICTION_MIN_VOTES = 3

BASE_DIR = Path(__file__).resolve().parent
GESTURES_DIR = BASE_DIR / "gestures"
BASELINE_DIR = BASE_DIR / "baseline"
FEATURES_DIR = BASE_DIR / "features"
DECISION_DIR = BASE_DIR / "decision"


prediction_buffer = deque(maxlen=PREDICTION_BUFFER_SIZE)


def _default_port() -> int:
    raw_port = os.environ.get(PORT_ENV_VAR)
    if raw_port is None:
        return DEFAULT_PORT

    try:
        return int(raw_port)
    except ValueError:
        print(f"[CONFIG WARN] Ignoring invalid ${PORT_ENV_VAR}={raw_port!r}")
        return DEFAULT_PORT


def parse_args():
    parser = argparse.ArgumentParser(description="Run the V1.1 gesture processing pipeline.")
    parser.add_argument(
        "--port",
        type=int,
        default=_default_port(),
        help=f"UDP port to listen on. Defaults to {DEFAULT_PORT} or ${PORT_ENV_VAR}.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT,
        help=f"Finalize a gesture after this many idle seconds. Minimum is {MIN_IDLE_TIMEOUT}.",
    )
    return parser.parse_args()


def _compute_motion_strength(features: np.ndarray) -> float:
    features = np.asarray(features, dtype=float).ravel()
    if features.size < 25:
        return 0.0

    directional = features[[22, 23, 24]]
    if not np.all(np.isfinite(directional)):
        return 0.0

    return float(np.sum(np.abs(directional)))


def _packet_to_row(packet):
    row = [
        packet.a_mag,
        packet.g_mag,
        packet.mx,
        packet.my,
        packet.mz,
    ]
    values = np.asarray(row, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"non-finite packet values: {row}")
    return values.tolist()


def _stable_prediction():
    if len(prediction_buffer) < PREDICTION_MIN_VOTES:
        return None

    votes = list(prediction_buffer)
    counts = Counter(votes)
    top_count = max(counts.values())
    winners = {prediction for prediction, count in counts.items() if count == top_count}

    if len(winners) == 1:
        return next(iter(winners))

    # Prefer the latest prediction when the short smoothing window is tied.
    return votes[-1]


def _load_predictor():
    try:
        predictor = Predictor()
    except FileNotFoundError as exc:
        print(f"[PREDICTOR] Model file missing: {exc}. Prediction disabled.")
        return None
    except ImportError as exc:
        print(f"[PREDICTOR] Dependency missing: {exc}. Prediction disabled.")
        return None
    except Exception as exc:
        print(f"[PREDICTOR] Failed to load models: {exc}. Prediction disabled.")
        return None

    print("[PREDICTOR] Loaded RandomForest and MLP models")
    return predictor


def _safe_save_decision(decision_logger, decision_record, gesture_file_path):
    if decision_record is None:
        return None
    if gesture_file_path is None:
        print("[DECISION LOGGER] Gesture file not active. Decision not saved.")
        return None

    try:
        return decision_logger.save(decision_record, gesture_file_path)
    except Exception as exc:
        print(f"[DECISION LOGGER ERROR] {exc}")
        return None


def _finalize_gesture(
    gesture_rows,
    gesture_file_path,
    calibrator,
    baseline_logger,
    extractor,
    feature_logger,
    decision_logger,
    predictor,
    decision_layer,
    prior_decision_record=None,
):
    if not gesture_rows:
        print("[FEATURES] No gesture samples collected")
        return None

    try:
        data = np.asarray(gesture_rows, dtype=float)
        data = calibrator.apply(data)
        features = extractor.extract(data)
        if not np.all(np.isfinite(features)):
            print("[FEATURES] Non-finite feature values detected")
            return None
    except Exception as exc:
        print(f"[FEATURES ERROR] Failed to prepare gesture: {exc}")
        return None

    if gesture_file_path is not None:
        try:
            baseline_logger.save(data, gesture_file_path)
        except Exception as exc:
            print(f"[BASELINE LOGGER ERROR] {exc}")

        try:
            feature_logger.save(features, gesture_file_path, headers=extractor.feature_names())
        except Exception as exc:
            print(f"[FEATURE LOGGER ERROR] {exc}")
    else:
        print("[LOGGER WARN] Gesture file not active. Derived data not saved.")

    prediction = None
    if predictor is not None:
        try:
            prediction = predictor.predict(features)
            print("[FINAL PREDICTION]", prediction)
        except Exception as exc:
            print(f"[PREDICTOR ERROR] Final prediction failed: {exc}")

    if prior_decision_record is not None:
        decision_record = dict(prior_decision_record)
        decision_record.setdefault("status", "realtime")
        _safe_save_decision(decision_logger, decision_record, gesture_file_path)
        return decision_record

    if prediction is None or decision_layer is None:
        return None

    try:
        decision_record = decision_layer.process(
            prediction,
            motion_strength=_compute_motion_strength(features),
            continuous_data=data,
        )
    except Exception as exc:
        print(f"[DECISION ERROR] Final decision failed: {exc}")
        return None

    if decision_record is not None:
        decision_record.setdefault("status", "final")
        print("[FINAL DECISION]", decision_record)
        _safe_save_decision(decision_logger, decision_record, gesture_file_path)

    return decision_record


def _reset_session_state(gesture_rows):
    gesture_rows.clear()
    prediction_buffer.clear()
    return False, None, None


def main():
    args = parse_args()
    idle_timeout = max(MIN_IDLE_TIMEOUT, float(args.idle_timeout))

    receiver = None
    diagnostics = None
    logger = None
    exit_code = 0

    gesture_rows = []
    session_active = False
    last_data_time = None
    realtime_decision_record = None

    try:
        main_queue = queue.Queue(maxsize=1000)
        diag_queue = queue.Queue(maxsize=1000)

        logger = CSVLogger(save_dir=GESTURES_DIR, batch_size=100, flush_interval=0.5)
        baseline_logger = BaselineCSVLogger(save_dir=BASELINE_DIR)
        decision_logger = DecisionCSVLogger(save_dir=DECISION_DIR)
        feature_logger = FeatureCSVLogger(save_dir=FEATURES_DIR)

        calibrator = BaselineCalibrator(mode="static")
        extractor = FeatureExtractor()
        controller = ContinuousController()
        decision_layer = DecisionLayer(continuous_controller=controller)
        predictor = _load_predictor()

        receiver = UDPReceiver(args.port, main_queue, diag_queue)
        receiver.start()
        if not receiver.wait_until_ready(timeout=2.0):
            raise RuntimeError("UDP receiver did not become ready within 2 seconds")

        if receiver.startup_error is not None:
            message = f"Receiver failed to start: {receiver.startup_error}"
            if args.port == DEFAULT_PORT:
                message += " Port 5005 may already be in use. Stop the existing listener or rerun with --port."
            raise RuntimeError(message)

        diagnostics = DiagnosticsModule(diag_queue)
        diagnostics.start()

        print(f"[SYSTEM] Running on UDP port {args.port}. Press Ctrl+C to stop.")

        while True:
            try:
                packet = main_queue.get(timeout=0.5)
            except queue.Empty:
                if (
                    session_active
                    and last_data_time is not None
                    and time.monotonic() - last_data_time >= idle_timeout
                ):
                    gesture_file_path = logger.stop_logging()
                    _finalize_gesture(
                        gesture_rows,
                        gesture_file_path,
                        calibrator,
                        baseline_logger,
                        extractor,
                        feature_logger,
                        decision_logger,
                        predictor,
                        decision_layer,
                        prior_decision_record=realtime_decision_record,
                    )
                    print(f"[SYSTEM] Auto-finalized gesture after {idle_timeout:.2f}s idle timeout.")
                    session_active, last_data_time, realtime_decision_record = _reset_session_state(gesture_rows)

                if receiver is not None and not receiver.is_alive():
                    raise RuntimeError("UDP receiver stopped unexpectedly")
                continue

            if packet.type == "START":
                if session_active:
                    print("[SYSTEM WARN] Received START before END. Finalizing unfinished gesture.")
                    gesture_file_path = logger.stop_logging()
                    _finalize_gesture(
                        gesture_rows,
                        gesture_file_path,
                        calibrator,
                        baseline_logger,
                        extractor,
                        feature_logger,
                        decision_logger,
                        predictor,
                        decision_layer,
                        prior_decision_record=realtime_decision_record,
                    )

                gesture_rows.clear()
                prediction_buffer.clear()
                realtime_decision_record = None
                logger.process(packet)
                session_active = logger.logging
                last_data_time = None

            elif packet.type == "DATA":
                try:
                    row = _packet_to_row(packet)
                except ValueError as exc:
                    print(f"[DATA WARN] Dropping malformed DATA packet: {exc}")
                    continue

                if not session_active:
                    logger.start_logging()
                    session_active = logger.logging
                    gesture_rows.clear()
                    prediction_buffer.clear()
                    realtime_decision_record = None

                gesture_rows.append(row)
                window_size = len(gesture_rows)

                if (
                    predictor is not None
                    and realtime_decision_record is None
                    and window_size >= 12
                ):
                    try:
                        data = np.asarray(gesture_rows[-15:], dtype=float)
                        if data.shape[0] < 6:
                            continue
                        data = calibrator.apply(data)
                        features = extractor.extract(data)

                        motion = _compute_motion_strength(features)
                        if window_size < 18 and motion < 0.06:
                            continue

                        feature_row = np.asarray(features, dtype=float).reshape(1, -1)
                        # ==========================
                        # FAST PATH (for games)
                        # ==========================
                        if motion > 0.14:  # aggressive movement
                            feature_row = np.asarray(features, dtype=float).reshape(1, -1)
                            fast_pred = predictor.rf_model.predict(feature_row)[0]

                            decision_record = decision_layer.process(
                                fast_pred,
                                motion_strength=motion,
                                continuous_data=data,
                            )

                            if decision_record is not None:
                                decision_record.setdefault("status", "realtime-fast")
                                realtime_decision_record = decision_record
                                print("[FAST ACTION]", decision_record)

                            continue
                        rf_pred = predictor.rf_model.predict(feature_row)[0]
                        prediction_buffer.append(rf_pred)

                        if len(prediction_buffer) < 3:
                            continue
                        stable = _stable_prediction()
                        if stable is None:
                            continue

                        final_pred = stable
                        confidence = list(prediction_buffer)[-3:].count(final_pred)

                        if confidence < 2:
                            mlp_features = predictor.mlp_scaler.transform(feature_row)
                            mlp_pred = predictor.mlp_model.predict(mlp_features)[0]

                            if mlp_pred != final_pred:
                                continue
                                            
                        # ==========================
                        # DIRECTION CORRECTION
                        # ==========================

                        if len(gesture_rows) >= 10:
                            full_data = np.asarray(gesture_rows, dtype=float)
                            if full_data.shape[0] < 6:
                                continue
                            mx = full_data[:, 2]
                            my = full_data[:, 3]

                            net_x = mx[-1] - mx[0]
                            net_y = my[-1] - my[0]

                            if abs(net_x) > abs(net_y):
                                dominant_direction = "right_swipe" if net_x > 0 else "left_swipe"
                            else:
                                dominant_direction = "up_swipe" if net_y > 0 else "down_swipe"

                            strength = abs(net_x) + abs(net_y)

                            if dominant_direction != final_pred and strength > 0.2:
                                final_pred = dominant_direction

                        # ==========================
                        # FINAL DECISION (MISSING BEFORE)
                        # ==========================

                        decision_record = decision_layer.process(
                            final_pred,
                            motion_strength=motion,
                            continuous_data=data,
                        )

                        if decision_record is not None:
                            decision_record.setdefault("status", "realtime")
                            realtime_decision_record = decision_record
                            print("[REALTIME ACTION]", decision_record)

                    except Exception as exc:
                        print(f"[REALTIME ERROR] {exc}")

                logger.process(packet)
                last_data_time = time.monotonic()

            elif packet.type == "END":
                gesture_file_path = logger.process(packet)

                if session_active:
                    _finalize_gesture(
                        gesture_rows,
                        gesture_file_path,
                        calibrator,
                        baseline_logger,
                        extractor,
                        feature_logger,
                        decision_logger,
                        predictor,
                        decision_layer,
                        prior_decision_record=realtime_decision_record,
                    )
                else:
                    print("[SYSTEM WARN] Received END without an active gesture.")

                session_active, last_data_time, realtime_decision_record = _reset_session_state(gesture_rows)

    except KeyboardInterrupt:
        print("\n[SYSTEM] Shutting down...")
    except RuntimeError as exc:
        print(f"[SYSTEM ERROR] {exc}")
        exit_code = 1
    except Exception as exc:
        print(f"[SYSTEM ERROR] Unexpected failure: {exc}")
        exit_code = 1
    finally:
        if logger is not None:
            try:
                logger.stop_logging()
            except Exception as exc:
                print(f"[LOGGER ERROR] Failed to stop logger: {exc}")

        if receiver is not None:
            receiver.stop()
        if diagnostics is not None:
            diagnostics.stop()

        if receiver is not None:
            receiver.join(timeout=1.5)
        if diagnostics is not None and diagnostics.is_alive():
            diagnostics.join(timeout=1.5)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
