import argparse
import os
import queue
import time
from pathlib import Path

from logger import CSVLogger
from router import UDPReceiver


DEFAULT_PORT = 5005
PORT_ENV_VAR = "WGD_UDP_PORT"
DEFAULT_IDLE_TIMEOUT = 0.4
BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "gestures"
BATCH_SIZE = 100
FLUSH_INTERVAL = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="Collect raw UDP gesture packets into CSV files.")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get(PORT_ENV_VAR, DEFAULT_PORT)),
        help=f"UDP port to listen on. Defaults to {DEFAULT_PORT} or ${PORT_ENV_VAR}.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT,
        help=(
            "Auto-close a gesture after this many idle seconds when packets stop arriving. "
            f"Defaults to {DEFAULT_IDLE_TIMEOUT}."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    port = args.port
    idle_timeout = max(0.05, float(args.idle_timeout))
    main_queue = queue.Queue(maxsize=1000)
    receiver = None
    exit_code = 0
    session_active = False
    last_data_time = None
    legacy_notice_printed = False

    logger = CSVLogger(
        save_dir=str(SAVE_DIR),
        batch_size=BATCH_SIZE,
        flush_interval=FLUSH_INTERVAL,
    )

    try:
        receiver = UDPReceiver(port, main_queue)

        receiver.start()
        receiver.wait_until_ready(timeout=2.0)
        if receiver.startup_error is not None:
            message = f"Receiver failed to start: {receiver.startup_error}"
            if port == DEFAULT_PORT:
                message += " Port 5005 may already be in use. Stop the existing listener or rerun with --port."
            raise RuntimeError(message)

        print(f"[COLLECTOR] Listening on UDP port {port}")
        print(f"[COLLECTOR] Saving CSV files to {SAVE_DIR}")
        print("[COLLECTOR] Waiting for START/DATA/END packets. Press Ctrl+C to stop.")

        while True:
            try:
                packet = main_queue.get(timeout=0.5)
            except queue.Empty:
                if (
                    session_active
                    and last_data_time is not None
                    and time.monotonic() - last_data_time >= idle_timeout
                ):
                    logger.stop_logging()
                    print(f"[COLLECTOR] Auto-saved gesture after {idle_timeout:.2f}s idle timeout.")
                    session_active = False
                    last_data_time = None

                if not receiver.is_alive():
                    raise RuntimeError("UDP receiver stopped unexpectedly")
                continue

            if packet.type == "START":
                logger.process(packet)
                session_active = logger.logging
                last_data_time = None

            elif packet.type == "DATA":
                if not session_active:
                    logger.start_logging()
                    session_active = logger.logging
                    if packet.source_format == "legacy_6axis" and not legacy_notice_printed:
                        print(
                            "[COLLECTOR] Legacy 6-axis packet mode detected. "
                            "Using gyro axes plus computed magnitudes."
                        )
                        legacy_notice_printed = True

                logger.process(packet)
                last_data_time = time.monotonic()

            elif packet.type == "END":
                logger.process(packet)
                session_active = False
                last_data_time = None

    except KeyboardInterrupt:
        print("\n[COLLECTOR] Shutting down...")
    except RuntimeError as exc:
        print(f"[COLLECTOR ERROR] {exc}")
        exit_code = 1
    except Exception as exc:
        print(f"[COLLECTOR ERROR] Unexpected failure: {exc}")
        exit_code = 1

    finally:
        if receiver is not None:
            receiver.stop()
        logger.stop_logging()
        if receiver is not None:
            receiver.join(timeout=1.5)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
