import time
import threading
import queue

class DiagnosticsModule(threading.Thread):
    def __init__(self, diag_queue: queue.Queue):
        super().__init__(daemon=True)
        self.q = diag_queue
        self.reset()
        self.running = True

    def reset(self):
        self.count = 0
        self.loss = 0
        self.last_seq = None
        self.start_time = time.time()
        self.last_print_time = self.start_time
        self.start_seen = False
        self.end_seen = False

    def run(self):
        while self.running:
            try:
                packet = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            self.process(packet)

    def stop(self):
        self.running = False

    def process(self, packet):
        if packet.type == "START":
            self.start_seen = True
            self.end_seen = False
            self.count = 0
            self.loss = 0
            self.last_seq = None
            self.start_time = time.time()
            self.last_print_time = self.start_time
            return

        if packet.type == "END":
            self.end_seen = True
            self.report(final=True)
            return

        if packet.type != "DATA":
            return

        now = time.time()
        self.count += 1

        if self.last_seq is not None:
            expected = self.last_seq + 1
            if packet.seq <= self.last_seq:
                self.loss = 0
                self.count = 1
                self.start_time = now
                self.last_print_time = now
            elif packet.seq > expected:
                self.loss += packet.seq - expected

        self.last_seq = packet.seq

        if now - self.last_print_time >= 1.0:
            self.report(final=False)
            self.last_print_time = now

    def report(self, final=False):
        elapsed = max(time.time() - self.start_time, 1e-6)
        rate = self.count / elapsed
        prefix = "[DIAG-FINAL]" if final else "[DIAG]"
        print(
            f"{prefix} rate={rate:.2f} pkt/s "
            f"count={self.count} loss={self.loss} "
            f"start={self.start_seen} end={self.end_seen}"
        )
