import importlib
import os
import time


class ActionMapper:
    _MAX_VOLUME_STEP = 10
    _COOLDOWN = 0.02
    _TRUE_VALUES = {"1", "true", "yes", "on"}

    def __init__(self, dry_run=None):
        self.pg = None
        self._backend_error = None
        self._backend_error_reported = False
        self._last_action_time = 0.0

        if dry_run is None:
            dry_run = os.environ.get("WGD_DRY_RUN_ACTIONS", "").lower() in self._TRUE_VALUES
        self.dry_run = bool(dry_run)

        self.mappings = {
            "spotify.exe": {
                "LEFT_SWIPE": self.next_track,
                "RIGHT_SWIPE": self.prev_track,
            },
            "default": {
                "LEFT_SWIPE": self.key_left,
                "RIGHT_SWIPE": self.key_right,
                "UP_SWIPE": self.key_up,
                "DOWN_SWIPE": self.key_down,
                "VERTICAL_ZIGZAG": self.key_up,
            },
        }

        if self.dry_run:
            print("[ACTION MAPPER] Dry-run mode enabled. Actions will be reported only.")
            return

        try:
            pyautogui = importlib.import_module("pyautogui")
        except Exception as exc:
            self._backend_error = exc
            print(f"[ACTION MAPPER] pyautogui unavailable: {exc}. Actions disabled.")
            self._backend_error_reported = True
        else:
            pyautogui.PAUSE = 0.0
            self.pg = pyautogui

    def execute(self, gesture: str, context: str, intensity: float = None, step: int = None):
        gesture = self._normalize_gesture(gesture)
        if not gesture:
            return None

        if self.pg is None and not self.dry_run:
            if not self._backend_error_reported:
                print(f"[ACTION ERROR] {gesture} -> {self._backend_error}")
                self._backend_error_reported = True
            return None

        now = time.monotonic()
        if now - self._last_action_time < self._COOLDOWN:
            return None

        try:
            if gesture in {"UP_CONT", "DOWN_CONT"}:
                result = self._execute_continuous(gesture, intensity, step)
            else:
                result = self._execute_discrete(gesture, context)
        except Exception as exc:
            print(f"[ACTION ERROR] {gesture} -> {exc}")
            return None

        if result is not None:
            self._last_action_time = now
        return result

    def _execute_continuous(self, gesture, intensity, step):
        volume_step = self._resolve_volume_step(intensity, step)
        if volume_step == 0:
            return None

        if gesture == "UP_CONT":
            action_name = self.volume_up(volume_step)
        else:
            action_name = self.volume_down(volume_step)

        return self._build_result(action_name, "default")

    def _execute_discrete(self, gesture, context):
        mapping_context, action = self._resolve_discrete_action(gesture, context)
        if action is None:
            print(f"[ACTION WARN] Unmapped gesture: {gesture}")
            return None

        action_name = action()
        return self._build_result(action_name, mapping_context)

    def _resolve_discrete_action(self, gesture, context):
        context_name = (context or "").lower()

        for key, mappings in self.mappings.items():
            if key != "default" and key in context_name:
                action = mappings.get(gesture)
                if action is not None:
                    return key, action

        return "default", self.mappings["default"].get(gesture)

    def _normalize_gesture(self, gesture):
        if gesture is None:
            return None

        normalized = str(gesture).strip().upper()
        aliases = {
            "LEFT": "LEFT_SWIPE",
            "RIGHT": "RIGHT_SWIPE",
            "UP": "UP_SWIPE",
            "DOWN": "DOWN_SWIPE",
        }
        return aliases.get(normalized, normalized)

    def _build_result(self, action_name, mapping_context):
        return {
            "action": action_name,
            "context": mapping_context,
        }

    def _resolve_volume_step(self, intensity, step):
        if step is not None:
            return max(0, min(int(step), self._MAX_VOLUME_STEP))

        try:
            intensity = float(intensity or 0.0)
        except (TypeError, ValueError):
            intensity = 0.0

        if intensity < 0.15:
            return 0

        return max(0, min(int(intensity * self._MAX_VOLUME_STEP), self._MAX_VOLUME_STEP))

    def _press(self, key):
        if self.dry_run:
            return
        self.pg.press(key)

    def next_track(self):
        self._press("nexttrack")
        return "next_track"

    def prev_track(self):
        self._press("prevtrack")
        return "prev_track"

    def key_left(self):
        self._press("left")
        return "press left"

    def key_right(self):
        self._press("right")
        return "press right"

    def key_up(self):
        self._press("up")
        return "press up"

    def key_down(self):
        self._press("down")
        return "press down"

    def volume_up(self, steps):
        steps = max(0, min(int(steps or 0), self._MAX_VOLUME_STEP))
        for _ in range(steps):
            self._press("volumeup")
        return f"volume +{steps}"

    def volume_down(self, steps):
        steps = max(0, min(int(steps or 0), self._MAX_VOLUME_STEP))
        for _ in range(steps):
            self._press("volumedown")
        return f"volume -{steps}"
