"""
ALGORITHM SUMMARY:
Initializes the asynchronous logging foundation for the CorpRAG Target Application.
1. Dynamically injects a custom TRACE (level 5) into the standard Python logging module 
   to track high-resolution algorithmic steps (e.g., LanceDB vector ingestion loops) 
   without spamming the DEBUG channel.
2. Loads the `logging.json` configuration from the `config/` directory to establish 
   formatters and rotating file handlers.
3. Wraps all designated handlers in a `QueueHandler` and `QueueListener` to ensure that 
   writing logs to the disk does not block the highly concurrent FastAPI event loop.

TECHNOLOGY QUIRKS:
- Python Logging Namespace: Python's `logging` module uses internal dictionaries to map 
  level names to integers. We must monkeypatch `logging.Logger` to add the `.trace()` 
  method universally.
- Non-Blocking I/O: FastAPI uses `asyncio`. Writing to a rotating file handler is a 
  blocking OS-level operation. By using `logging.handlers.QueueListener`, the actual file 
  I/O is offloaded to a dedicated background thread, preserving the main event loop's tick rate.
- Path Resolution: Uses bedrock `os.path` to reliably locate `logging.json` relative to 
  this file, avoiding asynchronous monkeypatching quirks.
"""

import logging
import logging.config
import logging.handlers
import json
import queue
import os

# ==========================================
# 1. ESTABLISH CUSTOM TRACE LEVEL
# ==========================================
TRACE_LEVEL_NUM = 5
if not hasattr(logging, "TRACE"):
    logging.addLevelName(TRACE_LEVEL_NUM, "TRACE")
    logging.TRACE = TRACE_LEVEL_NUM

def trace(self, message, *args, **kws):
    """Allows logger.trace('message') calls across the codebase."""
    if self.isEnabledFor(TRACE_LEVEL_NUM):
        self._log(TRACE_LEVEL_NUM, message, args, **kws)

# Bind the trace method to the base Logger class
logging.Logger.trace = trace


class LogManager:
    """
    Object-Oriented manager for the asynchronous logging infrastructure.
    Uses the Singleton pattern implicitly by managing a single background QueueListener.
    """
    
    # FIX: Updated default path to reflect the new config/ directory
    def __init__(self, config_filepath: str = "config/logging.json"):
        self.log_queue = queue.Queue(-1) # Infinite queue size
        self.listener = None
        self._setup_logging(config_filepath)

    def _setup_logging(self, config_filepath: str):
        """Loads JSON config and wraps physical handlers in an asynchronous Queue."""
        
        # Bedrock path resolution to find the project root
        _THIS_FILE = os.path.abspath(__file__)
        _CORE_DIR = os.path.dirname(_THIS_FILE)
        _CORPRAG_DIR = os.path.dirname(_CORE_DIR)
        _SRC_DIR = os.path.dirname(_CORPRAG_DIR)
        project_root = os.path.dirname(_SRC_DIR)
        
        # Join the project root with the config folder path
        config_path = os.path.join(project_root, config_filepath)

        if not os.path.exists(config_path):
            # Fallback to basic logging if JSON is missing
            logging.basicConfig(level=logging.INFO)
            logger = logging.getLogger("corprag.system")
            logger.warning(f"Could not find {config_path}. Falling back to basic config.")
            return

        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            logging.config.dictConfig(config)

        # Retrieve the physical handlers created by dictConfig
        root_logger = logging.getLogger()
        handlers = root_logger.handlers
        
        if not handlers:
            return

        # 1. Clear the blocking handlers from the root logger
        root_logger.handlers = []

        # 2. Create the QueueHandler (this is what the app will talk to)
        queue_handler = logging.handlers.QueueHandler(self.log_queue)
        root_logger.addHandler(queue_handler)

        # 3. Create the QueueListener (this talks to the disk in a background thread)
        self.listener = logging.handlers.QueueListener(
            self.log_queue, 
            *handlers, 
            respect_handler_level=True
        )

    def start(self):
        """Starts the background thread that writes logs to disk."""
        if self.listener:
            self.listener.start()
            logger = logging.getLogger("corprag.system")
            logger.trace("Asynchronous QueueListener started. Logging foundation is active.")

    def stop(self):
        """Safely flushes the queue and stops the background writing thread."""
        if self.listener:
            logger = logging.getLogger("corprag.system")
            logger.trace("Flushing log queue and stopping QueueListener...")
            self.listener.stop()

    @staticmethod
    def get_logger(name: str) -> logging.Logger:
        """Factory method to retrieve a queue-wrapped logger instance."""
        return logging.getLogger(name)