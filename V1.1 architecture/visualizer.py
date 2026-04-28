import threading
import queue
import time
from collections import deque


class Visualizer(threading.Thread):
    def __init__(self, buffer_size=200, refresh_hz=20, autoscale_every=10):
        super().__init__(daemon=True)
        try:
            import matplotlib
            matplotlib.use('Agg')  # Use non-GUI backend to avoid threading issues
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("matplotlib is required to enable the visualizer") from exc

        self.plt = plt

        self.q = queue.Queue(maxsize=1000)

        self.mx = deque(maxlen=buffer_size)
        self.my = deque(maxlen=buffer_size)
        self.mz = deque(maxlen=buffer_size)
        self.a = deque(maxlen=buffer_size)

        self.running = True
        self.refresh_interval = 1.0 / max(1, int(refresh_hz))
        self.autoscale_every = max(1, int(autoscale_every))
        self.last_error = None

    def stop(self):
        self.running = False

    # ==============================
    # External entry (from main)
    # ==============================
    def process(self, packet):
        if packet.type == "DATA":
            try:
                self.q.put_nowait(packet)
            except queue.Full:
                pass

    # ==============================
    # Thread loop
    # ==============================
    def run(self):
        plt = self.plt
        fig = None

        try:
            plt.ion()
            fig, ax = plt.subplots()

            line_mx, = ax.plot([], [], label="mx")
            line_my, = ax.plot([], [], label="my")
            line_mz, = ax.plot([], [], label="mz")
            line_a,  = ax.plot([], [], label="a_mag")

            ax.legend()
            ax.set_title("Real-Time IMU Data")
            frame_count = 0
            last_draw = 0.0

            while self.running:
                if not plt.fignum_exists(fig.number):
                    self.running = False
                    break

                # drain queue
                drained = 0
                while drained < 2000:
                    try:
                        packet = self.q.get_nowait()
                    except queue.Empty:
                        break

                    self.mx.append(packet.mx)
                    self.my.append(packet.my)
                    self.mz.append(packet.mz)
                    self.a.append(packet.a_mag)
                    drained += 1

                now = time.monotonic()
                if drained == 0 and now - last_draw < self.refresh_interval:
                    time.sleep(min(self.refresh_interval - (now - last_draw), 0.01))
                    continue

                # update plot
                x = range(len(self.mx))

                line_mx.set_data(x, self.mx)
                line_my.set_data(x, self.my)
                line_mz.set_data(x, self.mz)
                line_a.set_data(x, self.a)

                if frame_count % self.autoscale_every == 0:
                    ax.relim()
                    ax.autoscale_view()
                frame_count += 1
                last_draw = now

                plt.pause(0.001)
        except Exception as exc:
            self.last_error = exc
            self.running = False
            print(f"[VISUALIZER ERROR] {exc}")
        finally:
            if fig is not None:
                try:
                    plt.close(fig)
                except Exception:
                    pass
