import argparse
import os
import socket
import threading
import queue
import time
import math


class Packet:
    def __init__(self, type_, seq=None, ts=None,
                 mx=None, my=None, mz=None,
                 a_mag=None, g_mag=None):

        self.type = type_
        self.seq = seq
        self.t_avg_us = ts

        self.mx = mx
        self.my = my
        self.mz = mz

        self.a_mag = a_mag
        self.g_mag = g_mag


class UDPReceiver(threading.Thread):
    def __init__(self, port, main_queue, diag_queue=None, host="0.0.0.0"):
        super().__init__(daemon=True)
        self.host = host
        self.port = port
        self.main_queue = main_queue
        self.diag_queue = diag_queue
        self.running = True
        self.sock = None
        self.drop_counts = {}
        self.last_drop_report = time.monotonic()
        self.ready = threading.Event()
        self.startup_error = None

    def run(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.settimeout(1.0)
            self.sock.bind((self.host, self.port))
        except Exception as exc:
            self.startup_error = exc
            self.running = False
            self.ready.set()
            print(f"[UDP ERROR] Failed to bind {self.host}:{self.port}: {exc}")
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None
            return

        self.ready.set()
        print(f"[INFO] UDP listening on port {self.port}")

        while self.running:
            try:
                data, _ = self.sock.recvfrom(1024)
                raw = data.decode().strip()
            except socket.timeout:
                continue
            except OSError as e:
                if not self.running:
                    break
                print("[UDP ERROR]", e)
                continue
            except Exception as e:
                print("[UDP ERROR]", e)
                continue

            packet = self.parse_packet(raw)

            if packet:
                self._enqueue(self.main_queue, packet, "main")
                if self.diag_queue is not None:
                    self._enqueue(self.diag_queue, packet, "diag")

        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        self.ready.set()

    def stop(self):
        self.running = False
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass

    def wait_until_ready(self, timeout=None):
        return self.ready.wait(timeout)

    def _enqueue(self, target_queue, packet, queue_name):
        try:
            target_queue.put_nowait(packet)
        except queue.Full:
            self.drop_counts[queue_name] = self.drop_counts.get(queue_name, 0) + 1
            now = time.monotonic()
            if now - self.last_drop_report >= 1.0:
                dropped = " ".join(
                    f"{name}:{count}" for name, count in sorted(self.drop_counts.items())
                )
                print(f"[UDP WARN] queue full; dropped {dropped} packets")
                self.drop_counts.clear()
                self.last_drop_report = now

    def parse_packet(self, raw):
        try:
            command = raw.strip().upper()
            if command == "START":
                return Packet("START")

            if command == "END":
                return Packet("END")

            if command.startswith("D,"):
                parts = raw.split(",")
                if len(parts) != 8:
                    raise ValueError(f"Expected exactly 8 fields for DATA packet, got {len(parts)}")

                seq = int(parts[1])
                ts = int(parts[2])
                mx = float(parts[3])
                my = float(parts[4])
                mz = float(parts[5])
                a_mag = float(parts[6])
                g_mag = float(parts[7])

                numeric_values = (mx, my, mz, a_mag, g_mag)
                if not all(math.isfinite(value) for value in numeric_values):
                    raise ValueError("DATA packet contains NaN or infinite values")

                return Packet(
                    type_="DATA",
                    seq=seq,
                    ts=ts,
                    mx=mx,
                    my=my,
                    mz=mz,
                    a_mag=a_mag,
                    g_mag=g_mag
                )
            return None

        except Exception as e:
            print("[PARSE ERROR]", raw, e)

        return None


class Router:
    def __init__(self, queue_):
        self.queue = queue_
        self.modules = []
        self.running = False
        self.thread = None

    def add_module(self, module):
        self.modules.append(module)

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return

        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def join(self, timeout=None):
        if self.thread is not None:
            self.thread.join(timeout)

    def loop(self):
        while self.running:
            try:
                packet = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue

            for module in self.modules:
                try:
                    module.process(packet)
                except Exception as e:
                    print("[MODULE ERROR]", module.__class__.__name__, e)


class DebugPrint:
    def process(self, packet):
        if packet.type == "DATA":
            print(
                f"[DATA] seq={packet.seq} "
                f"mx={packet.mx:.2f} my={packet.my:.2f} mz={packet.mz:.2f}"
            )


DEFAULT_PORT = 5005
PORT_ENV_VAR = "WGD_UDP_PORT"


def parse_args():
    parser = argparse.ArgumentParser(description="Debug UDP packet routing.")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get(PORT_ENV_VAR, DEFAULT_PORT)),
        help=f"UDP port to listen on. Defaults to {DEFAULT_PORT} or ${PORT_ENV_VAR}.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    port = args.port
    exit_code = 0

    main_queue = queue.Queue(maxsize=1000)

    router = Router(main_queue)

    router.add_module(DebugPrint())

    router.start()

    receiver = UDPReceiver(port, main_queue)
    receiver.start()

    try:
        receiver.wait_until_ready(timeout=2.0)
        if receiver.startup_error is not None:
            message = str(receiver.startup_error)
            if port == DEFAULT_PORT:
                message += " Port 5005 may already be in use. Stop the existing listener or rerun with --port."
            raise RuntimeError(message)

        while receiver.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[ROUTER] Shutting down...")
    except RuntimeError as exc:
        print(f"[ROUTER ERROR] {exc}")
        exit_code = 1
    finally:
        receiver.stop()
        router.stop()
        receiver.join(timeout=1.5)
        router.join(timeout=1.5)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
