# src/logger.py
"""
Standardised logging setup.
- File handler: UTF-8, rotating at 10 MB, keeps 10 backups.
- Console handler: UTF-8-safe (reconfigures stdout on Windows cp1252).
Both handlers share the same formatter.
"""
import logging
import logging.handlers
import os
import sys
from datetime import datetime
import config


def setup_logger() -> logging.Logger:
    os.makedirs(config.LOG_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file  = os.path.join(config.LOG_DIR, f"pipeline_{timestamp}.log")

    logger = logging.getLogger("HybridTailSolver")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger   # already initialised (e.g. module reimported in REPL)

    fmt = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(module)s - %(message)s"
    )

    # File handler — UTF-8 always, rotate at 10 MB
    fh = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=10, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — force UTF-8 on Windows terminals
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


log = setup_logger()