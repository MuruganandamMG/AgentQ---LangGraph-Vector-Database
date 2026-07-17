import os
import sys
from pathlib import Path
from loguru import logger
from rich.console import Console
from app.config import settings

# Initialize rich console for CLI interaction
if sys.platform.startswith("win"):
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

console = Console()

def setup_logging():
    """Configure loguru logger to print to console (Rich-compatible) and write to a file."""
    # Ensure logs folder exists
    logs_dir = Path(settings.LOG_DIR)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    # Remove default handler
    logger.remove()
    
    # Add console handler (standard error or stdout)
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:7}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=settings.CONSOLE_LOG_LEVEL,
        colorize=True
    )
    
    # Add file handler for debug tracing
    log_file = logs_dir / "agentq.log"
    logger.add(
        str(log_file),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:7} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8"
    )
    
    logger.info(f"Logging initialized. Log file: {log_file}")

# Set up logging immediately on import
setup_logging()
