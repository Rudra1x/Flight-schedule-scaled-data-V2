# =============================================================================
#  src/logger.py — Centralised logging (rotating file + console)
# =============================================================================
"""
Every module imports `from logger import log` to obtain the shared logger.
- File handler:    UTF-8, rotates at 10 MB, keeps 10 backups.
- Console handler: INFO-level, UTF-8-safe (handles Windows cp1252 terminals).
"""
import logging
import logging.handlers
import os
import sys
from datetime import datetime
import config


def _create_logger() -> logging.Logger:
    os.makedirs(config.LOG_DIR, exist_ok=True)
    ts  = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = os.path.join(config.LOG_DIR, f"pipeline_{ts}.log")

    logger = logging.getLogger("HybridTailSolver")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:          # already configured (module re-import guard)
        return logger

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(module)s - %(message)s")

    # Rotating file handler — DEBUG and above
    fh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10 * 1024 * 1024, backupCount=10, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — INFO and above, safe on Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


log = _create_logger()