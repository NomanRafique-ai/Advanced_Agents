# LangGraph Agents - Common Utilities

## 🔧 Utility Functions

### State Management Utilities
```python
from typing import Dict, Any, List, Optional
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

def merge_states(state1: Dict[str, Any], state2: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two state dictionaries."""
    merged = state1.copy()
    merged.update(state2)
    return merged

def validate_state_keys(state: Dict[str, Any], required_keys: List[str]) -> bool:
    """Validate that state contains all required keys."""
    missing_keys = [key for key in required_keys if key not in state]
    if missing_keys:
        logger.error(f"Missing required state keys: {missing_keys}")
        return False
    return True

def sanitize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize state data."""
    sanitized = {}
    for key, value in state.items():
        if isinstance(value, str):
            sanitized[key] = value.strip()
        elif isinstance(value, (dict, list)):
            sanitized[key] = value
        else:
            sanitized[key] = value
    return sanitized
```

### Error Handling Utilities
```python
import functools
import time
from typing import Callable, Any

def retry_on_exception(max_retries: int = 3, delay: float = 1.0):
    """Decorator to retry function on exception."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                        time.sleep(delay)
                    else:
                        logger.error(f"All {max_retries} attempts failed")
            
            raise last_exception
        return wrapper
    return decorator

def safe_execute(func: Callable, *args, **kwargs) -> Dict[str, Any]:
    """Safely execute a function and return result with error handling."""
    try:
        result = func(*args, **kwargs)
        return {"success": True, "result": result, "error": None}
    except Exception as e:
        logger.error(f"Function execution failed: {str(e)}")
        return {"success": False, "result": None, "error": str(e)}

def handle_agent_error(error: Exception, context: str = "") -> Dict[str, Any]:
    """Handle agent errors with proper logging and formatting."""
    error_info = {
        "error_type": type(error).__name__,
        "error_message": str(error),
        "context": context,
        "timestamp": datetime.now().isoformat()
    }
    
    logger.error(f"Agent error: {error_info}")
    
    return {
        "success": False,
        "error": error_info,
        "message": "An error occurred while processing your request"
    }
```

### Data Processing Utilities
```python
import pandas as pd
import numpy as np
from typing import Union, List, Dict, Any

def clean_text(text: str) -> str:
    """Clean and normalize text input."""
    if not text:
        return ""
    
    # Remove extra whitespace
    cleaned = " ".join(text.split())
    
    # Remove special characters (keep basic punctuation)
    import re
    cleaned = re.sub(r'[^\w\s.,!?;:-]', '', cleaned)
    
    return cleaned.strip()

def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    """Extract keywords from text."""
    if not text:
        return []
    
    # Simple keyword extraction (in practice, use more sophisticated methods)
    words = text.lower().split()
    
    # Remove common stop words
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    keywords = [word for word in words if word not in stop_words and len(word) > 2]
    
    # Count word frequency
    word_count = {}
    for word in keywords:
        word_count[word] = word_count.get(word, 0) + 1
    
    # Sort by frequency and return top keywords
    sorted_keywords = sorted(word_count.items(), key=lambda x: x[1], reverse=True)
    return [word for word, count in sorted_keywords[:max_keywords]]

def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate DataFrame structure."""
    if df.empty:
        logger.error("DataFrame is empty")
        return False
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        return False
    
    return True

def summarize_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate summary statistics for DataFrame."""
    if df.empty:
        return {"error": "DataFrame is empty"}
    
    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "numeric_summary": df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else None
    }
    
    return summary
```

### Configuration Utilities
```python
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import json

@dataclass
class AgentConfig:
    """Configuration for agent settings."""
    model_name: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 1000
    timeout: int = 30
    retry_attempts: int = 3
    log_level: str = "INFO"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'AgentConfig':
        """Create config from dictionary."""
        return cls(**config_dict)
    
    @classmethod
    def from_file(cls, config_file: str) -> 'AgentConfig':
        """Load config from JSON file."""
        try:
            with open(config_file, 'r') as f:
                config_dict = json.load(f)
            return cls.from_dict(config_dict)
        except Exception as e:
            logger.error(f"Failed to load config from file: {str(e)}")
            return cls()  # Return default config
    
    def save_to_file(self, config_file: str) -> bool:
        """Save config to JSON file."""
        try:
            with open(config_file, 'w') as f:
                json.dump(self.to_dict(), f, indent=2)
            return True
        except Exception as e:
            logger.error(f"Failed to save config to file: {str(e)}")
            return False

def load_environment_config() -> Dict[str, Any]:
    """Load configuration from environment variables."""
    config = {}
    
    # Common environment variables
    env_mapping = {
        "OPENAI_API_KEY": "openai_api_key",
        "MODEL_NAME": "model_name",
        "TEMPERATURE": "temperature",
        "MAX_TOKENS": "max_tokens",
        "LOG_LEVEL": "log_level"
    }
    
    for env_var, config_key in env_mapping.items():
        value = os.getenv(env_var)
        if value:
            # Convert numeric values
            if config_key in ["temperature", "max_tokens"]:
                try:
                    config[config_key] = float(value) if config_key == "temperature" else int(value)
                except ValueError:
                    logger.warning(f"Invalid value for {env_var}: {value}")
            else:
                config[config_key] = value
    
    return config
```

### Monitoring Utilities
```python
import time
from typing import Dict, Any, Callable
from dataclasses import dataclass
from datetime import datetime

@dataclass
class PerformanceMetrics:
    """Track performance metrics."""
    start_time: float
    end_time: Optional[float] = None
    duration: Optional[float] = None
    success: bool = False
    error_message: Optional[str] = None
    
    def finish(self, success: bool = True, error_message: Optional[str] = None):
        """Finish timing and record results."""
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time
        self.success = success
        self.error_message = error_message
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "success": self.success,
            "error_message": self.error_message,
            "timestamp": datetime.now().isoformat()
        }

def track_performance(func: Callable) -> Callable:
    """Decorator to track function performance."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        metrics = PerformanceMetrics(start_time=time.time())
        
        try:
            result = func(*args, **kwargs)
            metrics.finish(success=True)
            logger.info(f"Function {func.__name__} completed successfully in {metrics.duration:.2f}s")
            return result
        except Exception as e:
            metrics.finish(success=False, error_message=str(e))
            logger.error(f"Function {func.__name__} failed after {metrics.duration:.2f}s: {str(e)}")
            raise
    
    return wrapper

class MetricsCollector:
    """Collect and store performance metrics."""
    
    def __init__(self):
        self.metrics: List[Dict[str, Any]] = []
    
    def add_metric(self, metric: PerformanceMetrics):
        """Add a metric to the collection."""
        self.metrics.append(metric.to_dict())
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self.metrics:
            return {"error": "No metrics available"}
        
        durations = [m["duration"] for m in self.metrics if m["duration"] is not None]
        successes = [m["success"] for m in self.metrics]
        
        return {
            "total_requests": len(self.metrics),
            "success_rate": sum(successes) / len(successes),
            "average_duration": sum(durations) / len(durations) if durations else 0,
            "min_duration": min(durations) if durations else 0,
            "max_duration": max(durations) if durations else 0
        }
    
    def clear_metrics(self):
        """Clear all stored metrics."""
        self.metrics.clear()

# Global metrics collector
metrics_collector = MetricsCollector()
```

### Validation Utilities
```python
from typing import Any, List, Dict, Union
import re

def validate_email(email: str) -> bool:
    """Validate email format."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_url(url: str) -> bool:
    """Validate URL format."""
    pattern = r'^https?://(?:[-\w.])+(?:\:[0-9]+)?(?:/(?:[\w/_.])*(?:\?(?:[\w&=%.])*)?(?:\#(?:[\w.])*)?)?$'
    return re.match(pattern, url) is not None

def validate_required_fields(data: Dict[str, Any], required_fields: List[str]) -> List[str]:
    """Validate that all required fields are present and not empty."""
    missing_fields = []
    
    for field in required_fields:
        if field not in data:
            missing_fields.append(field)
        elif data[field] is None or (isinstance(data[field], str) and not data[field].strip()):
            missing_fields.append(field)
    
    return missing_fields

def validate_data_types(data: Dict[str, Any], type_mapping: Dict[str, type]) -> List[str]:
    """Validate data types for specified fields."""
    type_errors = []
    
    for field, expected_type in type_mapping.items():
        if field in data:
            if not isinstance(data[field], expected_type):
                type_errors.append(f"{field}: expected {expected_type.__name__}, got {type(data[field]).__name__}")
    
    return type_errors

def sanitize_input(input_data: Any, max_length: int = 10000) -> Any:
    """Sanitize input data."""
    if isinstance(input_data, str):
        # Remove potentially dangerous characters
        sanitized = re.sub(r'[<>"\']', '', input_data)
        
        # Limit length
        if len(sanitized) > max_length:
            sanitized = sanitized[:max_length]
        
        return sanitized.strip()
    
    elif isinstance(input_data, dict):
        return {key: sanitize_input(value, max_length) for key, value in input_data.items()}
    
    elif isinstance(input_data, list):
        return [sanitize_input(item, max_length) for item in input_data]
    
    else:
        return input_data
```

---

**Usage**: Import these utilities in your agent projects to add robust error handling, data processing, configuration management, and monitoring capabilities.
