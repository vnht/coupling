"""Console and file logging."""

from __future__ import annotations

import logging
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"
_SKIP_KEYS = {"history", "payload", "fingerprints"}


class _FlushingHandler(logging.StreamHandler):
    """Write each line immediately so a redirected GPU job still looks alive."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


class _StderrHandler(_FlushingHandler):
    """Writes to ``sys.stderr`` as it is at each record, so a stream swapped
    in and later closed (pytest's capture) is never written to."""

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        pass


def setup_logging(level: int | str = logging.INFO, log_file: Path | None = None) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    stream = _StderrHandler()
    stream.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
    root.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = _FlushingHandler(log_file.open("a"))
        file_handler.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
        root.addHandler(file_handler)

    for noisy in ("datasets", "urllib3", "httpx", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def flush_logs() -> None:
    """Force handlers to write. GPU steps can sit for minutes between lines."""
    for handler in logging.getLogger().handlers:
        handler.flush()
    sys.stderr.flush()


def log_step(log: logging.Logger, message: str, *args: Any) -> None:
    log.info(message, *args)
    flush_logs()


@contextmanager
def heartbeat(log: logging.Logger, message: str, every: float = 15.0) -> Iterator[None]:
    """Keep logging while a silent I/O or GPU call is in progress."""
    stop = threading.Event()
    started = time.monotonic()

    def _tick() -> None:
        while not stop.wait(every):
            elapsed = time.monotonic() - started
            rss = ""
            try:
                import resource

                usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                rss_gb = usage / 1e6 if sys.platform != "darwin" else usage / 1e9
                rss = f", rss {rss_gb:.1f} GB"
            except Exception:
                pass
            log.info("  still %s (%.0fs%s)", message, elapsed, rss)
            flush_logs()

    worker = threading.Thread(target=_tick, name="lucky-heartbeat", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=1)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if abs(value) >= 100 or value == 0:
            return f"{value:.4g}"
        return f"{value:.6g}"
    return str(value)


def log_result(log: logging.Logger, title: str, payload: dict[str, Any]) -> None:
    """Write a result block to the console and the run log.

    Nested dicts are indented. Long lists are summarised by length so a
    training history does not dump hundreds of lines into the report.
    """
    log.info("%s", title)
    for key, value in payload.items():
        if key in _SKIP_KEYS:
            if isinstance(value, list):
                log.info("    %s: [%d items]", key, len(value))
            elif isinstance(value, dict):
                log.info("    %s: {%d keys}", key, len(value))
            else:
                log.info("    %s: %s", key, _fmt(value))
            continue
        if isinstance(value, dict):
            log.info("    %s:", key)
            for inner, inner_val in value.items():
                if isinstance(inner_val, dict):
                    log.info("      %s:", inner)
                    for nested_key, nested_val in inner_val.items():
                        log.info("        %s: %s", nested_key, _fmt(nested_val))
                else:
                    log.info("      %s: %s", inner, _fmt(inner_val))
        elif isinstance(value, list):
            log.info("    %s: [%d items]", key, len(value))
        else:
            log.info("    %s: %s", key, _fmt(value))
    flush_logs()


def progress_logger(log: logging.Logger, label: str, every: int = 25):
    """Report progress, rate and ETA.

    Logs the first update immediately, then every ``every`` items, and always
    the last. Flush after each line so a redirected run still shows movement.
    """
    state = {"next": 0, "started": time.monotonic()}

    def report(done: int, total: int) -> None:
        if done < state["next"] and done != total:
            return
        elapsed = time.monotonic() - state["started"]
        rate = done / elapsed if elapsed > 0 and done else 0.0
        remaining = (total - done) / rate if rate and total > done else 0.0
        percent = 100 * done / total if total else 0.0
        eta = f"  eta {remaining:.0f}s" if remaining > 0 else ""
        log.info(
            "  %s %d/%d (%.0f%%)  %.1fs  %.2f/s%s",
            label,
            done,
            total,
            percent,
            elapsed,
            rate,
            eta,
        )
        flush_logs()
        state["next"] = done + every

    return report
