import importlib
import re
import time

from continuous_controller import ContinuousController


class DecisionLayer:
    _FINAL_RE = re.compile(r"(?:^|\|)\s*Final:\s*([^|]+)", re.IGNORECASE)
    _CONFIDENCE_RE = re.compile(r"(?:^|\|)\s*Confidence:\s*([^|]+)", re.IGNORECASE)
    _VALID_CONFIDENCE = {"low", "medium", "high"}
    _CONTINUOUS_GESTURES = {"UP_CONT", "DOWN_CONT"}
    _KNOWN_GESTURES = {
        "LEFT_SWIPE",
        "RIGHT_SWIPE",
        "UP_SWIPE",
        "DOWN_SWIPE",
        "VERTICAL_ZIGZAG",
        "UP_CONT",
        "DOWN_CONT",
    }
    _ALIASES = {
        "LEFT": "LEFT_SWIPE",
        "RIGHT": "RIGHT_SWIPE",
        "UP": "UP_SWIPE",
        "DOWN": "DOWN_SWIPE",
    }

    DEFAULT_MOTION_THRESHOLD = 0.08

    def __init__(
        self,
        cooldown_seconds: float = 0.10,
        continuous_controller=None,
        context_resolver=None,
        action_mapper=None,
    ):
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.last_action_time = 0.0
        self.continuous_controller = continuous_controller or ContinuousController()

        self.context_resolver = context_resolver or importlib.import_module(
            "context_resolver"
        ).ContextResolver()
        self.action_mapper = action_mapper or importlib.import_module(
            "action_mapper"
        ).ActionMapper()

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

        if motion_strength is not None and motion_strength < self.DEFAULT_MOTION_THRESHOLD:
            return None

        now = time.monotonic()
        if now - self.last_action_time < self.cooldown_seconds:
            return None

        action_intensity = None
        step = None

        if gesture in self._CONTINUOUS_GESTURES:
            if continuous_data is None:
                return None

            continuous_control = self.continuous_controller.compute_control(continuous_data)
            action_intensity = float(continuous_control.get("smooth_intensity", 0.0) or 0.0)
            step = int(continuous_control.get("step", 0) or 0)
            step = max(0, min(step, 10))

            if step == 0:
                return None

        action_result = self._execute_action(gesture, action_intensity, step)
        if action_result is None:
            return None

        self.last_action_time = now
        return {
            "gesture": gesture,
            "confidence": confidence,
            "intensity": float(action_intensity or 0.0),
            "action": action_result["action"],
            "context": action_result["context"],
            "raw_prediction": str(prediction_str),
        }

    def _parse_prediction(self, prediction_str: str):
        if prediction_str is None:
            return None

        raw = str(prediction_str).strip()
        if not raw or raw.lower() == "none":
            return None

        if "no_gesture" in raw.lower():
            return None

        final_match = self._FINAL_RE.search(raw)
        confidence_match = self._CONFIDENCE_RE.search(raw)

        if final_match is None:
            gesture = self._normalize_gesture(raw)
            if gesture in self._KNOWN_GESTURES:
                return gesture, "medium"
            return None

        gesture = self._normalize_gesture(final_match.group(1))
        if gesture not in self._KNOWN_GESTURES:
            return None

        confidence = "medium"
        if confidence_match is not None:
            confidence = confidence_match.group(1).strip().lower()
            if confidence not in self._VALID_CONFIDENCE:
                return None

        return gesture, confidence

    def _normalize_gesture(self, gesture):
        normalized = str(gesture or "").strip().upper()
        return self._ALIASES.get(normalized, normalized)

    def _execute_action(self, gesture: str, intensity: float, step: int = None):
        try:
            context = self.context_resolver.get_active_app()
        except Exception as exc:
            print(f"[CONTEXT ERROR] {exc}")
            context = "unknown"

        return self.action_mapper.execute(gesture, context, intensity, step)
