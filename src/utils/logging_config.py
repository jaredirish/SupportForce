"""Logging configuration for SupportForce."""

import sys
from pathlib import Path
from loguru import logger
import yaml


def setup_logging(config_path: str = "config/default.yaml") -> None:
    """
    Configure logging using loguru.

    Args:
        config_path: Path to configuration file

    Returns:
        None
    """
    # Remove default handler
    logger.remove()

    # Load config
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        log_config = config.get('logging', {})
    except FileNotFoundError:
        log_config = {
            'level': 'INFO',
            'format': '<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>',
            'file': 'logs/supportforce.log'
        }

    # Add console handler
    logger.add(
        sys.stderr,
        format=log_config.get('format'),
        level=log_config.get('level', 'INFO'),
        colorize=True,
        backtrace=True,
        diagnose=True
    )

    # Add file handler
    log_file = log_config.get('file', 'logs/supportforce.log')
    log_dir = Path(log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_file,
        format=log_config.get('format'),
        level=log_config.get('level', 'INFO'),
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        backtrace=True,
        diagnose=True
    )

    logger.info("Logging initialized")
