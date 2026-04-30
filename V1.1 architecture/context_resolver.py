import importlib
import os


class ContextResolver:
    def __init__(self):
        self.win32gui = None
        self.win32process = None
        self.psutil = None
        self._available = False
        self.debug = os.environ.get("WGD_DEBUG_CONTEXT", "").lower() in {"1", "true", "yes", "on"}

        try:
            self.win32gui = importlib.import_module("win32gui")
            self.win32process = importlib.import_module("win32process")
            self.psutil = importlib.import_module("psutil")
        except Exception:
            self.win32gui = None
            self.win32process = None
            self.psutil = None
        else:
            self._available = True

    def get_active_app(self) -> str:
        if not self._available:
            result = "unknown"
        else:
            try:
                hwnd = self.win32gui.GetForegroundWindow()
                if not hwnd:
                    result = "unknown"
                else:
                    _, pid = self.win32process.GetWindowThreadProcessId(hwnd)
                    if not pid:
                        result = "unknown"
                    else:
                        process = self.psutil.Process(pid)
                        result = process.name().lower()
            except Exception:
                result = "unknown"
        if self.debug:
            print("[CONTEXT]", result)
        return result
