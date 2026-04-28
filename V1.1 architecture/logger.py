import csv
import time
import uuid
from pathlib import Path

class CSVLogger:
    HEADERS = [
        "seq",
        "t_avg_us",
        "mx",
        "my",
        "mz",
        "a_mag",
        "g_mag",
    ]

    def __init__(self, save_dir="data", batch_size=100, flush_interval=0.5):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.file = None
        self.writer = None
        self.current_file_path = None
        self.last_saved_file_path = None
        self.logging = False
        self.batch_size = max(1, int(batch_size))
        self.flush_interval = max(0.0, float(flush_interval))
        self.buffer = []
        self.last_flush_time = 0.0

    def process(self, packet):
        if packet.type == "START":
            return self.start_logging()

        if packet.type == "END":
            return self.stop_logging()

        if packet.type == "DATA" and self.logging:
            self.write_row(packet)
            now = time.monotonic()
            if (
                len(self.buffer) >= self.batch_size
                or now - self.last_flush_time >= self.flush_interval
            ):
                self.flush_buffer(now)

        return None

    # ==============================
    # Logging Control
    # ==============================
    def start_logging(self):
        if self.logging:
            print("[LOGGER WARN] Received START while logging. Rotating file.")
            self.stop_logging()

        filename = self.generate_filename()
        filepath = self.save_dir / filename

        self.file = filepath.open(mode="w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.current_file_path = filepath
        self.buffer = []
        self.last_flush_time = time.monotonic()

        self.writer.writerow(self.HEADERS)
        self.file.flush()

        self.logging = True
        print(f"[LOGGER] Started -> {filename}")
        return self.current_file_path

    def stop_logging(self):
        if not self.logging:
            return None

        self.flush_buffer()
        self.file.close()
        saved_path = self.current_file_path
        self.file = None
        self.writer = None
        self.current_file_path = None
        self.last_saved_file_path = saved_path
        self.logging = False

        if saved_path is not None:
            print(f"[LOGGER] Saved file -> {saved_path.name}")
        return saved_path

    # ==============================
    # Write Data
    # ==============================
    def write_row(self, packet):
        self.buffer.append([
            packet.seq,
            packet.t_avg_us,
            packet.mx,
            packet.my,
            packet.mz,
            packet.a_mag,
            packet.g_mag,
        ])

    def flush_buffer(self, now=None):
        if not self.logging or not self.buffer:
            return
        self.writer.writerows(self.buffer)
        self.file.flush()
        self.buffer.clear()
        self.last_flush_time = time.monotonic() if now is None else now

    # ==============================
    # Filename Generator
    # ==============================
    def generate_filename(self):
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        unique_id = str(uuid.uuid4())[:6]

        return f"gesture-{timestamp}-{unique_id}.csv"
