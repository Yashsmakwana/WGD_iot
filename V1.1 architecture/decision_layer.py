# import importlib
# import re
# import time
# from collections import Counter, deque

# from continuous_controller import ContinuousController


# class DecisionLayer:
#     _FINAL_RE = re.compile(r"(?:^|\|)\s*Final:\s*([^|]+)", re.IGNORECASE)
#     _CONFIDENCE_RE = re.compile(r"(?:^|\|)\s*Confidence:\s*([^|]+)", re.IGNORECASE)
#     _VALID_CONFIDENCE = {"low", "medium", "high"}
#     _CONTINUOUS_GESTURES = {"UP", "DOWN", "UP_SWIPE", "DOWN_SWIPE"}
#     HIGH_CONF_MOTION_THRESHOLD = 0.2
#     DEFAULT_MOTION_THRESHOLD = 0.3

#     def __init__(
#         self,
#         cooldown_seconds: float = 1.0,
#         buffer_size: int = 5,
#         continuous_controller=None,
#     ):
#         self.cooldown_seconds = max(0.0, float(cooldown_seconds))
#         self.buffer_size = max(1, int(buffer_size))
#         self.gesture_buffer = deque(maxlen=self.buffer_size)
#         self.last_action_time = 0.0
#         self.last_action_gesture = None
#         self.continuous_controller = continuous_controller or ContinuousController()
#         self.context_resolver = importlib.import_module(
#             "context_resolver"
#         ).ContextResolver()
#         self.action_mapper = importlib.import_module(
#             "action_mapper"
#         ).ActionMapper()

#     def process(
#         self,
#         prediction_str: str,
#         motion_strength: float = None,
#         continuous_data=None,
#     ):
#         print("[DEBUG] DecisionLayer.process called")
#         print("[DEBUG] prediction_str:", prediction_str)
#         parsed = self._parse_prediction(prediction_str)
#         print("[DEBUG] parsed:", parsed)
#         if parsed is None:
#             return None

#         gesture, confidence = parsed
#         print("[DEBUG] bypass filters, gesture:", gesture)
#         # Temporarily disable all filters
#         # if confidence == "low":
#         #     print("[IGNORED] low confidence")
#         #     return

#         # if confidence == "medium" and len(self.gesture_buffer) < 2:
#         #     print("[IGNORED] buffer not stable")
#         #     return

#         if motion_strength is not None and motion_strength < self.DEFAULT_MOTION_THRESHOLD:
#             print("[IGNORED] motion too weak")
#             return None

#         # self.gesture_buffer.append(gesture)

#         # candidate = self._smoothed_gesture()
#         # if candidate is None:
#         #     if not self.gesture_buffer:
#         #         print("[IGNORED] empty buffer")
#         #     else:
#         #         print("[IGNORED] buffer not stable")
#         #     return

#         # now = time.monotonic()
#         # if now - self.last_action_time < self.cooldown_seconds:
#         #     print("[IGNORED] cooldown active")
#         #     return

#         action_intensity = None
#         step = None

#         if gesture in self._CONTINUOUS_GESTURES and continuous_data is not None:
#             continuous_control = self.continuous_controller.compute_control(
#                 continuous_data
#             )
#             raw_intensity = float(continuous_control.get("intensity", 0.0) or 0.0)
#             action_intensity = float(continuous_control.get("smooth_intensity", 0.0) or 0.0)
#             step = int(continuous_control.get("step", 0) or 0)
#             step = max(0, min(step, 10))
#             print(f"[CONTINUOUS] {gesture} | intensity={raw_intensity:.2f} | step={step}")

#             if step == 0:
#                 print("[IGNORED] continuous motion too weak")
#                 return None
#         elif gesture in self._CONTINUOUS_GESTURES:
#             print("[IGNORED] continuous data missing")
#             return None

#         action_result = self._execute_action(gesture, action_intensity, step)
#         print("[DEBUG] action_result:", action_result)
#         if action_result:
#             recorded_intensity = float(action_intensity or 0.0)
#             decision_record = {
#                 "gesture": gesture,
#                 "confidence": confidence,
#                 "intensity": recorded_intensity,
#                 "action": action_result["action"],
#                 "context": action_result["context"],
#                 "raw_prediction": prediction_str,
#             }
#             print(
#                 "[ACTION]",
#                 f"{gesture} | {confidence} | {recorded_intensity:.2f} | "
#                 f"{action_result['action']} | {action_result['context']}",
#             )
#             # self.last_action_time = now
#             # self.last_action_gesture = candidate
#             # self.gesture_buffer.clear()
#             # self.gesture_buffer.append(candidate)
#             return decision_record

#         return None

#     def _parse_prediction(self, prediction_str: str):
#         if prediction_str is None:
#             print("[IGNORED] malformed prediction")
#             return None

#         raw = str(prediction_str).strip()
#         if not raw or raw.lower() == "none":
#             print("[IGNORED] malformed prediction")
#             return None

#         lowered = raw.lower()
#         final_match = self._FINAL_RE.search(raw)
#         confidence_match = self._CONFIDENCE_RE.search(raw)

#         if final_match is None or confidence_match is None:
#             if "no_gesture" in lowered:
#                 print("[IGNORED] no_gesture")
#             else:
#                 print("[IGNORED] malformed prediction")
#             return None

#         gesture = final_match.group(1).strip().upper()
#         confidence = confidence_match.group(1).strip().lower()

#         if not gesture or gesture == "NONE":
#             print("[IGNORED] malformed prediction")
#             return None

#         if gesture.lower() == "no_gesture":
#             print("[IGNORED] no_gesture")
#             return None

#         if confidence not in self._VALID_CONFIDENCE:
#             print("[IGNORED] malformed prediction")
#             return None

#         return gesture, confidence

#     def _smoothed_gesture(self):
#         if not self.gesture_buffer:
#             return None

#         if len(self.gesture_buffer) >= 3:
#             last_two = list(self.gesture_buffer)[-2:]
#             if last_two[0] != last_two[1]:
#                 return None

#         counts = Counter(self.gesture_buffer)
#         top_count = max(counts.values())
#         winners = [gesture for gesture, count in counts.items() if count == top_count]

#         if len(winners) != 1:
#             return None

#         candidate = winners[0]
#         if top_count < max(2, len(self.gesture_buffer) // 2):
#             return None

#         return candidate

#     def _execute_action(self, gesture: str, intensity: float, step: int = None):
#         context = self.context_resolver.get_active_app()
#         return self.action_mapper.execute(gesture, context, intensity, step)


#!/usr/bin/env python3

import importlib
import re
import time

from continuous_controller import ContinuousController


class DecisionLayer:
    _FINAL_RE = re.compile(r"(?:^|\|)\s*Final:\s*([^|]+)", re.IGNORECASE)
    _CONFIDENCE_RE = re.compile(r"(?:^|\|)\s*Confidence:\s*([^|]+)", re.IGNORECASE)
    _VALID_CONFIDENCE = {"low", "medium", "high"}

    # ✅ ONLY true continuous gestures
    _CONTINUOUS_GESTURES = {"UP_CONT", "DOWN_CONT"}

    # Lowered threshold (less rejection)
    DEFAULT_MOTION_THRESHOLD = 0.15

    def __init__(
        self,
        cooldown_seconds: float = 0.0,  # no delay
        continuous_controller=None,
    ):
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.last_action_time = 0.0

        self.continuous_controller = continuous_controller or ContinuousController()

        self.context_resolver = importlib.import_module(
            "context_resolver"
        ).ContextResolver()

        self.action_mapper = importlib.import_module(
            "action_mapper"
        ).ActionMapper()

    # ========================
    # MAIN PROCESS
    # ========================
    def process(
        self,
        prediction_str: str,
        motion_strength: float = None,
        continuous_data=None,
    ):
        parsed = self._parse_prediction(prediction_str)
        if parsed is None:
            return None

        gesture, confidence = parsed

        # ✅ LIGHT FILTER (don’t kill gameplay)
        if motion_strength is not None and motion_strength < self.DEFAULT_MOTION_THRESHOLD:
            return None

        now = time.monotonic()
        if now - self.last_action_time < self.cooldown_seconds:
            return None

        action_intensity = None
        step = None

        # ========================
        # CONTINUOUS (ONLY *_CONT)
        # ========================
        if gesture in self._CONTINUOUS_GESTURES:
            if continuous_data is None:
                return None

            continuous_control = self.continuous_controller.compute_control(
                continuous_data
            )

            action_intensity = float(
                continuous_control.get("smooth_intensity", 0.0) or 0.0
            )
            step = int(continuous_control.get("step", 0) or 0)
            step = max(0, min(step, 10))

            if step == 0:
                return None

        # ========================
        # DISCRETE (ALL SWIPES)
        # ========================
        action_result = self._execute_action(gesture, action_intensity, step)

        if action_result:
            self.last_action_time = now

            return {
                "gesture": gesture,
                "confidence": confidence,
                "intensity": float(action_intensity or 0.0),
                "action": action_result["action"],
                "context": action_result["context"],
                "raw_prediction": prediction_str,
            }

        return None

    # ========================
    # PARSING
    # ========================
    def _parse_prediction(self, prediction_str: str):
        if prediction_str is None:
            return None

        raw = str(prediction_str).strip()
        if not raw or raw.lower() == "none":
            return None

        lowered = raw.lower()

        final_match = self._FINAL_RE.search(raw)
        confidence_match = self._CONFIDENCE_RE.search(raw)

        if final_match is None or confidence_match is None:
            if "no_gesture" in lowered:
                return None
            return None

        gesture = final_match.group(1).strip().upper()
        confidence = confidence_match.group(1).strip().lower()

        if not gesture or gesture == "NONE":
            return None

        if gesture.lower() == "no_gesture":
            return None

        if confidence not in self._VALID_CONFIDENCE:
            return None

        return gesture, confidence

    # ========================
    # EXECUTION
    # ========================
    def _execute_action(self, gesture: str, intensity: float, step: int = None):
        context = self.context_resolver.get_active_app()
        return self.action_mapper.execute(gesture, context, intensity, step)