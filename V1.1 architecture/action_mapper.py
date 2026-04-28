# import importlib
# import time


# class ActionMapper:
#     _MAX_VOLUME_STEP = 10
#     _COOLDOWN = 0.02  # 20ms between actions

#     def __init__(self):
#         self.pg = None
#         self._backend_error = None
#         self._last_action_time = 0

#         # --- Gesture Mappings ---
#         self.mappings = {
#             "spotify.exe": {
#                 "LEFT": self.next_track,
#                 "RIGHT": self.prev_track,
#                 "LEFT_SWIPE": self.next_track,
#                 "RIGHT_SWIPE": self.prev_track,
#             },
#             "default": {
#                 "LEFT_SWIPE": self.key_left,
#                 "RIGHT_SWIPE": self.key_right,
#                 "UP_SWIPE": self.key_up,
#                 "DOWN_SWIPE": self.key_down,
#             },
#         }

#         # --- Load backend ---
#         try:
#             pyautogui = importlib.import_module("pyautogui")
#         except Exception as exc:
#             self._backend_error = exc
#             print(f"[ACTION MAPPER] pyautogui unavailable: {exc}. Actions disabled.")
#         else:
#             pyautogui.PAUSE = 0.0
#             self.pg = pyautogui
#             print("[DEBUG] pyautogui loaded:", self.pg is not None)

#     # ========================
#     # MAIN EXECUTION
#     # ========================
#     def execute(self, gesture: str, context: str, intensity: float = None, step: int = None):
#         print("[DEBUG] executing action:", gesture)

#         if self.pg is None:
#             print(f"[ACTION ERROR] {context or 'unknown'} | {gesture} -> {self._backend_error}")
#             return None

#         # --- Rate limiting ---
#         now = time.time()
#         if now - self._last_action_time < self._COOLDOWN:
#             return None
#         self._last_action_time = now

#         try:
#             # --- CONTINUOUS (ONLY UP/DOWN, NOT SWIPES) ---
#             if gesture in {"UP", "DOWN"}:
#                 volume_step = self._resolve_volume_step(intensity, step)

#                 if volume_step == 0:
#                     print(f"[IGNORED] weak continuous motion: {gesture}")
#                     return None

#                 if gesture == "UP":
#                     action_name = self.volume_up(volume_step)
#                 else:
#                     action_name = self.volume_down(volume_step)

#                 return self._build_result(action_name, "default")

#             # --- DISCRETE ---
#             return self._execute_discrete(gesture, context)

#         except Exception as exc:
#             print(f"[ACTION ERROR] {context or 'unknown'} | {gesture} -> {exc}")
#             return None

#     # ========================
#     # DISCRETE HANDLING
#     # ========================
#     def _execute_discrete(self, gesture, context):
#         mapping_context, action = self._resolve_discrete_action(gesture, context)

#         if action is None:
#             print(f"[IGNORED] unmapped gesture: {gesture}")
#             return None

#         action_name = action()
#         return self._build_result(action_name, mapping_context)

#     def _resolve_discrete_action(self, gesture, context):
#         context_name = (context or "").lower()

#         # --- smarter context matching ---
#         for key in self.mappings:
#             if key != "default" and key in context_name:
#                 action = self.mappings[key].get(gesture)
#                 if action:
#                     return key, action

#         # fallback
#         return "default", self.mappings["default"].get(gesture)

#     # ========================
#     # HELPERS
#     # ========================
#     def _build_result(self, action_name, mapping_context):
#         result = {
#             "action": action_name,
#             "context": mapping_context,
#         }
#         print("[DEBUG] action_mapper returning:", result)
#         return result

#     def _resolve_volume_step(self, intensity, step):
#         # --- direct override ---
#         if step is not None:
#             return max(0, min(int(step), self._MAX_VOLUME_STEP))

#         # --- normalize intensity ---
#         try:
#             intensity = float(intensity or 0.0)
#         except (TypeError, ValueError):
#             intensity = 0.0

#         # --- dead zone ---
#         if intensity < 0.15:
#             return 0

#         return min(int(intensity * self._MAX_VOLUME_STEP), self._MAX_VOLUME_STEP)

#     # ========================
#     # ACTIONS
#     # ========================
#     def next_track(self):
#         self.pg.press("nexttrack")
#         return "next_track"

#     def prev_track(self):
#         self.pg.press("prevtrack")
#         return "prev_track"

#     def key_left(self):
#         self.pg.press("left")
#         return "press left"

#     def key_right(self):
#         self.pg.press("right")
#         return "press right"

#     def key_up(self):
#         self.pg.press("up")
#         return "press up"

#     def key_down(self):
#         self.pg.press("down")
#         return "press down"

#     def volume_up(self, steps):
#         steps = max(0, min(int(steps or 0), self._MAX_VOLUME_STEP))
#         for _ in range(steps):
#             self.pg.press("volumeup")
#             time.sleep(0.01)  # smoothing
#         return f"volume +{steps}"

#     def volume_down(self, steps):
#         steps = max(0, min(int(steps or 0), self._MAX_VOLUME_STEP))
#         for _ in range(steps):
#             self.pg.press("volumedown")
#             time.sleep(0.01)
#         return f"volume -{steps}"



#!/usr/bin/env python3

import importlib
import time


class ActionMapper:
    _MAX_VOLUME_STEP = 10
    _COOLDOWN = 0.005  # fast but stable

    def __init__(self):
        self.pg = None
        self._backend_error = None
        self._last_action_time = 0

        # --- Gesture Mappings (STRICT) ---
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
            },
        }

        # --- Load backend ---
        try:
            pyautogui = importlib.import_module("pyautogui")
        except Exception as exc:
            self._backend_error = exc
            print(f"[ACTION MAPPER] pyautogui unavailable: {exc}. Actions disabled.")
        else:
            pyautogui.PAUSE = 0.0
            self.pg = pyautogui

    # ========================
    # MAIN EXECUTION
    # ========================
    def execute(self, gesture: str, context: str, intensity: float = None, step: int = None):
        if self.pg is None:
            print(f"[ACTION ERROR] {gesture} -> {self._backend_error}")
            return None

        # --- Ultra-light rate limiting ---
        now = time.time()
        if now - self._last_action_time < self._COOLDOWN:
            return None
        self._last_action_time = now

        try:
            # ⚡ FAST PATH (game critical)
            if gesture == "UP_SWIPE":
                return self._build_result(self.key_up(), "default")

            if gesture == "DOWN_SWIPE":
                return self._build_result(self.key_down(), "default")

            if gesture == "LEFT_SWIPE":
                return self._build_result(self.key_left(), "default")

            if gesture == "RIGHT_SWIPE":
                return self._build_result(self.key_right(), "default")

            # --- CONTINUOUS (kept but separate) ---
            if gesture in {"UP_CONT", "DOWN_CONT"}:
                volume_step = self._resolve_volume_step(intensity, step)
                if volume_step == 0:
                    return None

                if gesture == "UP_CONT":
                    action_name = self.volume_up(volume_step)
                else:
                    action_name = self.volume_down(volume_step)

                return self._build_result(action_name, "default")

            # --- CONTEXT FALLBACK ---
            return self._execute_discrete(gesture, context)

        except Exception as exc:
            print(f"[ACTION ERROR] {gesture} -> {exc}")
            return None

    # ========================
    # DISCRETE HANDLING
    # ========================
    def _execute_discrete(self, gesture, context):
        mapping_context, action = self._resolve_discrete_action(gesture, context)

        if action is None:
            return None

        action_name = action()
        return self._build_result(action_name, mapping_context)

    def _resolve_discrete_action(self, gesture, context):
        context_name = (context or "").lower()

        for key in self.mappings:
            if key != "default" and key in context_name:
                action = self.mappings[key].get(gesture)
                if action:
                    return key, action

        return "default", self.mappings["default"].get(gesture)

    # ========================
    # HELPERS
    # ========================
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
        except:
            intensity = 0.0

        if intensity < 0.15:
            return 0

        return min(int(intensity * self._MAX_VOLUME_STEP), self._MAX_VOLUME_STEP)

    # ========================
    # ACTIONS
    # ========================
    def next_track(self):
        self.pg.press("nexttrack")
        return "next_track"

    def prev_track(self):
        self.pg.press("prevtrack")
        return "prev_track"

    def key_left(self):
        self.pg.press("left")
        return "press left"

    def key_right(self):
        self.pg.press("right")
        return "press right"

    def key_up(self):
        self.pg.press("up")
        return "press up"

    def key_down(self):
        self.pg.press("down")
        return "press down"

    def volume_up(self, steps):
        for _ in range(min(int(steps or 0), self._MAX_VOLUME_STEP)):
            self.pg.press("volumeup")
        return f"volume +{steps}"

    def volume_down(self, steps):
        for _ in range(min(int(steps or 0), self._MAX_VOLUME_STEP)):
            self.pg.press("volumedown")
        return f"volume -{steps}"