
import os
import sys
import logging
from logging.handlers import SysLogHandler

def setup_papertrail_logging():
    # Get Papertrail port from environment
    papertrail_port = int(os.getenv('PAPERTRAIL_PORT'))
    if not papertrail_port:
        raise ValueError("PAPERTRAIL_PORT environment variable is not set")

    # Setup logger with app name
    logger = logging.getLogger('astro_tutor')
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers = []

    # Simpler format without hostname
    #format = '%(asctime)s astro_tutor: %(message)s'
    formatter = logging.Formatter('%(message)s')
    #formatter = logging.Formatter(format, datefmt='%b %d %H:%M:%S')

    syslog = SysLogHandler(
        address=('logs4.papertrailapp.com', papertrail_port)
    )
    syslog.setFormatter(formatter)
    logger.addHandler(syslog)
    
    return logger

class StreamToLogger:
    def __init__(self, logger, string_buffer=None, log_level=logging.INFO):
        self.logger = logger
        self.log_level = log_level
        self.terminal = sys.stdout
        self.string_buffer = string_buffer
        self.is_logging = False

    def write(self, buf):
        # Write to terminal and flush immediately
        self.terminal.write(buf)
        self.terminal.flush()
        
        # Write to string buffer if provided and still open
        if self.string_buffer is not None:
            try:
                self.string_buffer.write(buf)
            except ValueError as e:
                if "I/O operation on closed file" in str(e):
                    # Buffer is closed, remove reference to avoid future attempts
                    self.string_buffer = None
                else:
                    raise
        
        # Handle multi-line messages
        for line in buf.rstrip().splitlines():
            if line.strip() and not self.is_logging:
                self.is_logging = True
                try:
                    self.logger.log(self.log_level, line.rstrip())
                finally:
                    self.is_logging = False
    
    def flush(self):
        self.terminal.flush()
        if self.string_buffer is not None:
            try:
                self.string_buffer.flush()
            except ValueError as e:
                if "I/O operation on closed file" in str(e):
                    self.string_buffer = None
                else:
                    raise