"""
Logging Utility
===============
Configures a project-wide logger with both file and console handlers.
Ensures consistent, timestamped log output across all modules.
"""

import logging
import os
from datetime import datetime


def setup_logger(
    name: str = "animal_classification",
    log_dir: str = "outputs/logs",
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Create and configure a logger instance.

    Args:
        name:    Logger name (used as identifier across modules).
        log_dir: Directory where log files are written.
        level:   Minimum logging level.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Prevent duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- Console handler ---
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # --- File handler ---
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"train_{timestamp}.log")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"Logger initialised  →  log file: {log_file}")
    return logger
