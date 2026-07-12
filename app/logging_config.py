import json
import logging
from contextvars import ContextVar

# ContextVar to store request_id across async call chains
request_id_var: ContextVar[str] = ContextVar("request_id", default="")

class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Build core log structure
        log_entry = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        
        # Inject request_id if set in the current context
        req_id = request_id_var.get()
        if req_id:
            log_entry["request_id"] = req_id
            
        # Include extra fields passed via logger.info("msg", extra={"key": "val"})
        standard_fields = {
            "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
            "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
            "created", "msecs", "relativeCreated", "thread", "threadName",
            "processName", "process", "message"
        }
        for k, v in record.__dict__.items():
            if k not in standard_fields and not k.startswith("_"):
                log_entry[k] = v
                
        return json.dumps(log_entry)

def setup_logging():
    """Configures the root logger to output in structured JSON format."""
    root_logger = logging.getLogger()
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter(datefmt="%Y-%m-%dT%H:%M:%S"))
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
