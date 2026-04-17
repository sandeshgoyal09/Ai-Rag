import logging
import sys

class CustomFormatter(logging.Formatter):
    """Logging color formatter"""
    
    grey = "\x1b[38;20m"
    blue = "\x1b[34;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    cyan = "\x1b[36;20m"
    reset = "\x1b[0m"
    
    # [LEVEL] TIMESTAMP - NAME - MESSAGE
    format_str = "[%(levelname)s] %(asctime)s - %(name)s - %(message)s"

    FORMATS = {
        logging.DEBUG: grey + format_str + reset,
        logging.INFO: cyan + format_str + reset,
        logging.WARNING: yellow + format_str + reset,
        logging.ERROR: red + format_str + reset,
        logging.CRITICAL: bold_red + format_str + reset
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, datefmt="%Y-%m-%d %H:%M:%S")
        return formatter.format(record)

def get_logger(name):
    """Return a logger with the custom formatter"""
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(CustomFormatter())
        
        logger.addHandler(ch)
        
    return logger

# Global loggers for convenience
logger = get_logger("MasterRAG")
ingest_logger = get_logger("Ingestion")
retriever_logger = get_logger("Retrieval")
server_logger = get_logger("Server")
db_logger = get_logger("Database")
