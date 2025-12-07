import logging
from rich.logging import RichHandler
from rich.console import Console

def setup_logging(level: str = "CRITICAL", log_file: str = "app.log"):
    """
    Minimal logging setup - mostly disabled for clean output.
    """
    logger = logging.getLogger()

    # Clear existing handlers to avoid duplicates
    if logger.hasHandlers():
        logger.handlers.clear()

    # Set to critical to disable most logging
    logger.setLevel(logging.CRITICAL)

    # Disable all noisy library logs
    logging.getLogger("aiohttp").setLevel(logging.CRITICAL)
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)
    logging.getLogger("urllib3").setLevel(logging.CRITICAL)
    logging.getLogger("solana").setLevel(logging.CRITICAL)
    logging.getLogger("solana.rpc").setLevel(logging.CRITICAL)
    logging.getLogger("websockets").setLevel(logging.CRITICAL)

    return logger
