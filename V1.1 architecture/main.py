# import argparse
# import os
# import queue
# import time
# from pathlib import Path
# import numpy as np
# from collections import deque
# prediction_buffer = deque(maxlen=5)

# from router import UDPReceiver
# from diagnostics import DiagnosticsModule
# from baseline_logger import BaselineCSVLogger
# from decision_logger import DecisionCSVLogger
# from logger import CSVLogger
# from feature_logger import FeatureCSVLogger
# from visualizer import Visualizer
# from baseline import BaselineCalibrator
# from feature_extractor import FeatureExtractor
# from predictor import Predictor
# from decision_layer import DecisionLayer
# from continuous_controller import ContinuousController

# DEFAULT_PORT = 5005
# PORT_ENV_VAR = "WGD_UDP_PORT"
# DEFAULT_IDLE_TIMEOUT = 0.15
# DEBUG_PACKETS = False
# DEBUG_EVERY_N = 100
# BASE_DIR = Path(__file__).resolve().parent
# GESTURES_DIR = BASE_DIR / "gestures"
# MODEL_PATH = BASE_DIR / "models" / "lda_model.pkl"
# BASELINE_DIR = BASE_DIR / "baseline"
# FEATURES_DIR = BASE_DIR / "features"
# DECISION_DIR = BASE_DIR / "decision"


# def _compute_motion_strength(features: np.ndarray) -> float:
#     if features.size < 25:
#         return 0.0

#     return float(abs(features[22]) + abs(features[23]) + abs(features[24]))


# def _build_visualizer():
#     print("[VISUALIZER] Disabled: Matplotlib GUI threading issues")
#     return None


# def parse_args():
#     parser = argparse.ArgumentParser(description="Run the full V1.1 gesture processing pipeline.")
#     parser.add_argument(
#         "--port",
#         type=int,
#         default=int(os.environ.get(PORT_ENV_VAR, DEFAULT_PORT)),
#         help=f"UDP port to listen on. Defaults to {DEFAULT_PORT} or ${PORT_ENV_VAR}.",
#     )
#     parser.add_argument(
#         "--idle-timeout",
#         type=float,
#         default=DEFAULT_IDLE_TIMEOUT,
#         help=(
#             "Auto-finalize a gesture after this many idle seconds when packets stop arriving. "
#             f"Defaults to {DEFAULT_IDLE_TIMEOUT}."
#         ),
#     )
#     return parser.parse_args()


# def _finalize_gesture(
#     gesture_rows,
#     gesture_file_path,
#     calibrator,
#     baseline_logger,
#     extractor,
#     feature_logger,
#     decision_logger,
#     predictor,
#     decision_layer,
# ):
#     if not gesture_rows:
#         print("[FEATURES] No gesture samples collected")
#         return

#     data = np.asarray(gesture_rows, dtype=float)
#     data = calibrator.apply(data)

#     if gesture_file_path is not None:
#         baseline_logger.save(data, gesture_file_path)
#     else:
#         print("[BASELINE LOGGER] Gesture file not active. Baseline data not saved.")

#     features = extractor.extract(data)
#     print("[FEATURES]", features.shape)

#     if gesture_file_path is not None:
#         feature_logger.save(
#             features,
#             gesture_file_path,
#             headers=extractor.feature_names(),
#         )
#     else:
#         print("[FEATURE LOGGER] Gesture file not active. Features not saved.")

#     if predictor is not None:
#         prediction = predictor.predict(features)

#         prediction_buffer.append(prediction)

#         if len(prediction_buffer) >= 3:
#             # majority vote
#             votes = list(prediction_buffer)
#             final_pred = max(set(votes), key=votes.count)
#         else:
#             final_pred = prediction
#         print("[PREDICTION]", prediction)
#         if decision_layer is not None:
#             print("[DEBUG] calling decision_layer.process with prediction:", final_pred)
#             decision_record = decision_layer.process(
#                 final_pred,
#                 motion_strength=_compute_motion_strength(features),
#                 continuous_data=data,
#             )
#             print("[DEBUG] decision_record returned:", decision_record)
#             if decision_record is not None:
#                 print("[DEBUG] decision_record is valid, gesture_file_path:", gesture_file_path)
#                 if gesture_file_path is not None:
#                     saved_decision_path = decision_logger.save(decision_record, gesture_file_path)
#                     if saved_decision_path:
#                         print(f"[DEBUG] saved decision to: {saved_decision_path.name}")
#                     else:
#                         print("[DEBUG] decision_logger.save returned None")
#                 else:
#                     print("[DECISION LOGGER] ERROR: gesture_file_path is None")
#             else:
#                 print("[DEBUG] decision_record is None - action may have failed or filters blocked it")


# def main():
#     args = parse_args()
#     port = args.port
#     idle_timeout = max(0.05, float(args.idle_timeout))
#     receiver = None
#     diagnostics = None
#     visualizer = None
#     visualizer_started = False
#     exit_code = 0

#     try:
#         # ==============================
#         # Queues
#         # ==============================
#         main_queue = queue.Queue(maxsize=1000)
#         diag_queue = queue.Queue(maxsize=1000)

#         logger = CSVLogger(save_dir=GESTURES_DIR, batch_size=100, flush_interval=0.5)
#         baseline_logger = BaselineCSVLogger(save_dir=BASELINE_DIR)
#         decision_logger = DecisionCSVLogger(save_dir=DECISION_DIR)
#         feature_logger = FeatureCSVLogger(save_dir=FEATURES_DIR)
#         visualizer = _build_visualizer()
#         calibrator = BaselineCalibrator(mode="adaptive", window_size=5)
#         extractor = FeatureExtractor()
#         continuous_controller = ContinuousController()
#         decision_layer = DecisionLayer(continuous_controller=continuous_controller)
#         predictor = None
#         try:
#             predictor = Predictor()
#             print(f"[PREDICTOR] Loaded LDA, RandomForest, and MLP models")
#         except FileNotFoundError as e:
#             print(f"[PREDICTOR] Models not found: {e}. Prediction disabled.")
#         except Exception as e:
#             print(f"[PREDICTOR] Failed to load models: {e}. Prediction disabled.")

#         debug_counter = 0
#         gesture_rows = []
#         session_active = False
#         last_data_time = None

#         # ==============================
#         # Start UDP Receiver
#         # ==============================
#         receiver = UDPReceiver(port, main_queue, diag_queue)
#         receiver.start()
#         receiver.wait_until_ready(timeout=2.0)
#         if receiver.startup_error is not None:
#             message = f"Receiver failed to start: {receiver.startup_error}"
#             if port == DEFAULT_PORT:
#                 message += " Port 5005 may already be in use. Stop the existing listener or rerun with --port."
#             raise RuntimeError(message)

#         if visualizer is not None:
#             visualizer.start()
#             visualizer_started = True

#         # ==============================
#         # Start Diagnostics (separate)
#         # ==============================
#         diagnostics = DiagnosticsModule(diag_queue)
#         diagnostics.start()

#         print(f"[SYSTEM] Running on UDP port {port}... Press Ctrl+C to stop")

#         # ==============================
#         # Main Processing Loop
#         # ==============================
#         while True:
#             try:
#                 packet = main_queue.get(timeout=0.5)
#             except queue.Empty:
#                 if (
#                     session_active
#                     and last_data_time is not None
#                     and time.monotonic() - last_data_time >= idle_timeout
#                 ):
#                     gesture_file_path = logger.stop_logging()
#                     try:
#                         _finalize_gesture(
#                             gesture_rows,
#                             gesture_file_path,
#                             calibrator,
#                             baseline_logger,
#                             extractor,
#                             feature_logger,
#                             decision_logger,
#                             predictor,
#                             decision_layer,
#                         )
#                     except Exception as exc:
#                         print(f"[SYSTEM ERROR] Failed to finalize gesture after timeout: {exc}")
#                     print(f"[SYSTEM] Auto-finalized gesture after {idle_timeout:.2f}s idle timeout.")
#                     gesture_rows.clear()
#                     session_active = False
#                     last_data_time = None

#                 if not receiver.is_alive():
#                     raise RuntimeError("UDP receiver stopped unexpectedly")
#                 continue
#             # ---- Debug (temporary) ----
#             if packet.type == "DATA" and DEBUG_PACKETS:
#                 debug_counter += 1
#                 if debug_counter % DEBUG_EVERY_N == 0:
#                     print(
#                         f"[MAIN] seq={packet.seq} "
#                         f"mx={packet.mx:.2f} my={packet.my:.2f} mz={packet.mz:.2f}"
#                     )

#             if packet.type == "START":
#                 if session_active and gesture_rows:
#                     print("[SYSTEM WARN] Received START before END. Discarding unfinished gesture.")
#                 gesture_rows.clear()
#                 logger.process(packet)
#                 session_active = logger.logging
#                 last_data_time = None

#             # elif packet.type == "DATA":
#             #     if not session_active:
#             #         logger.start_logging()
#             #         session_active = logger.logging
#             #         gesture_rows.clear()

#             #     if session_active:
#             #         gesture_rows.append([
#             #             packet.a_mag,
#             #             packet.g_mag,
#             #             packet.mx,
#             #             packet.my,
#             #             packet.mz
#             #         ])
#             #     logger.process(packet)
#             #     last_data_time = time.monotonic()
#             elif packet.type == "DATA":
#                 if not session_active:
#                     logger.start_logging()
#                     session_active = logger.logging
#                     gesture_rows.clear()

#                 if session_active:
#                     gesture_rows.append([
#                         packet.a_mag,
#                         packet.g_mag,
#                         packet.mx,
#                         packet.my,
#                         packet.mz
#                     ])

#                     # ==========================
#                     # 🔥 EARLY REAL-TIME PREDICTION (ADD HERE)
#                     # ==========================
#                     if predictor is not None and len(gesture_rows) >= 15:
#                         data = np.asarray(gesture_rows[-20:], dtype=float)

#                         try:
#                             data = calibrator.apply(data)
#                             features = extractor.extract(data)

#                             prediction = predictor.predict(features)

#                             decision_record = decision_layer.process(
#                                 prediction,
#                                 motion_strength=_compute_motion_strength(features),
#                                 continuous_data=data,
#                             )

#                             if decision_record is not None:
#                                 print("[REALTIME ACTION]", decision_record)

#                         except Exception as e:
#                             print("[REALTIME ERROR]", e)

#                 logger.process(packet)
#                 last_data_time = time.monotonic()

#             elif packet.type == "END":
#                 gesture_file_path = logger.process(packet)
#                 if session_active:
#                     try:
#                         _finalize_gesture(
#                             gesture_rows,
#                             gesture_file_path,
#                             calibrator,
#                             baseline_logger,
#                             extractor,
#                             feature_logger,
#                             decision_logger,
#                             predictor,
#                             decision_layer,
#                         )
#                     except Exception as exc:
#                         print(f"[SYSTEM ERROR] Failed to finalize gesture: {exc}")
#                 else:
#                     print("[SYSTEM WARN] Received END without an active gesture.")
#                 gesture_rows.clear()
#                 session_active = False
#                 last_data_time = None

#             if visualizer is not None:
#                 visualizer.process(packet)
#             # ==========================
#             # FUTURE MODULES (plug here)
#             # ==========================
#             # ml_module.process(packet)

#     except KeyboardInterrupt:
#         print("\n[SYSTEM] Shutting down...")
#     except RuntimeError as exc:
#         print(f"[SYSTEM ERROR] {exc}")
#         exit_code = 1
#     except Exception as exc:
#         print(f"[SYSTEM ERROR] Unexpected failure: {exc}")
#         exit_code = 1
#     finally:
#         if receiver is not None:
#             receiver.stop()
#         if diagnostics is not None:
#             diagnostics.stop()
#         if visualizer is not None:
#             visualizer.stop()
#         if "logger" in locals():
#             logger.stop_logging()

#         if receiver is not None:
#             receiver.join(timeout=1.5)
#         if diagnostics is not None and diagnostics.is_alive():
#             diagnostics.join(timeout=1.5)
#         if visualizer is not None and visualizer_started and visualizer.is_alive():
#             visualizer.join(timeout=1.5)

#     return exit_code


# if __name__ == "__main__":
#     raise SystemExit(main())

import argparse
import os
import queue
import time
from pathlib import Path
import numpy as np
from collections import deque

from router import UDPReceiver
from diagnostics import DiagnosticsModule
from baseline_logger import BaselineCSVLogger
from decision_logger import DecisionCSVLogger
from logger import CSVLogger
from feature_logger import FeatureCSVLogger
from visualizer import Visualizer
from baseline import BaselineCalibrator
from feature_extractor import FeatureExtractor
from predictor import Predictor
from decision_layer import DecisionLayer
from continuous_controller import ContinuousController

# ==============================
# CONFIG
# ==============================
DEFAULT_PORT = 5005
DEFAULT_IDLE_TIMEOUT = 0.15
BASE_DIR = Path(__file__).resolve().parent
GESTURES_DIR = BASE_DIR / "gestures"
MODEL_PATH = BASE_DIR / "models" / "lda_model.pkl"
BASELINE_DIR = BASE_DIR / "baseline"
FEATURES_DIR = BASE_DIR / "features"
DECISION_DIR = BASE_DIR / "decision"

# ==============================
# GLOBAL BUFFER
# ==============================
prediction_buffer = deque(maxlen=5)

# ==============================
# HELPERS
# ==============================
def _compute_motion_strength(features: np.ndarray) -> float:
    if features.size < 25:
        return 0.0
    return float(abs(features[22]) + abs(features[23]) + abs(features[24]))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT)
    return parser.parse_args()


# ==============================
# FINALIZE (CLEAN - NO BUFFER)
# ==============================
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
):
    if not gesture_rows:
        return

    data = np.asarray(gesture_rows, dtype=float)
    data = calibrator.apply(data)

    if gesture_file_path is not None:
        baseline_logger.save(data, gesture_file_path)

    features = extractor.extract(data)

    if gesture_file_path is not None:
        feature_logger.save(features, gesture_file_path, headers=extractor.feature_names())

    if predictor is not None:
        prediction = predictor.predict(features)
        print("[FINAL PREDICTION]", prediction)

        if decision_layer is not None:
            decision_record = decision_layer.process(
                prediction,
                motion_strength=_compute_motion_strength(features),
                continuous_data=data,
            )

            print("[FINAL DECISION]", decision_record)

            if decision_record and gesture_file_path is not None:
                decision_logger.save(decision_record, gesture_file_path)


# ==============================
# MAIN
# ==============================
def main():
    args = parse_args()

    main_queue = queue.Queue(maxsize=1000)
    diag_queue = queue.Queue(maxsize=1000)

    logger = CSVLogger(save_dir=GESTURES_DIR)
    baseline_logger = BaselineCSVLogger(save_dir=BASELINE_DIR)
    decision_logger = DecisionCSVLogger(save_dir=DECISION_DIR)
    feature_logger = FeatureCSVLogger(save_dir=FEATURES_DIR)

    calibrator = BaselineCalibrator(mode="adaptive", window_size=5)
    extractor = FeatureExtractor()
    controller = ContinuousController()
    decision_layer = DecisionLayer(continuous_controller=controller)

    predictor = Predictor()

    receiver = UDPReceiver(args.port, main_queue, diag_queue)
    receiver.start()

    diagnostics = DiagnosticsModule(diag_queue)
    diagnostics.start()

    gesture_rows = []
    session_active = False
    last_data_time = None

    print("[SYSTEM] Running...")

    while True:
        try:
            packet = main_queue.get(timeout=0.5)
        except queue.Empty:
            if session_active and last_data_time and time.monotonic() - last_data_time >= args.idle_timeout:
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
                )
                gesture_rows.clear()
                session_active = False
                last_data_time = None
            continue

        # ==========================
        # START
        # ==========================
        if packet.type == "START":
            gesture_rows.clear()
            prediction_buffer.clear()

            logger.process(packet)
            session_active = logger.logging
            last_data_time = None

        # ==========================
        # DATA (REAL-TIME ENGINE)
        # ==========================
        elif packet.type == "DATA":
            if not session_active:
                logger.start_logging()
                session_active = True
                gesture_rows.clear()
                prediction_buffer.clear()

            gesture_rows.append([
                packet.a_mag,
                packet.g_mag,
                packet.mx,
                packet.my,
                packet.mz
            ])

            if len(gesture_rows) >= 15:
                try:
                    data = np.asarray(gesture_rows[-20:], dtype=float)

                    data = calibrator.apply(data)
                    features = extractor.extract(data)

                    prediction = predictor.predict(features)
                    prediction_buffer.append(prediction)

                    if len(prediction_buffer) < 3:
                        continue

                    votes = list(prediction_buffer)
                    final_pred = max(set(votes), key=votes.count)

                    decision_record = decision_layer.process(
                        final_pred,
                        motion_strength=_compute_motion_strength(features),
                        continuous_data=data,
                    )

                    if decision_record:
                        print("[REALTIME ACTION]", decision_record)

                except Exception as e:
                    print("[REALTIME ERROR]", e)

            logger.process(packet)
            last_data_time = time.monotonic()

        # ==========================
        # END
        # ==========================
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
                )

            gesture_rows.clear()
            session_active = False
            last_data_time = None


if __name__ == "__main__":
    main()
