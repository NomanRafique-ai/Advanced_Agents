# LangGraph Agent Templates

## 🚀 Quick Start Templates

### Basic Agent Template
```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define state
class AgentState(TypedDict):
    input: str
    output: str
    error: Optional[str]

# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

def process_node(state: AgentState) -> AgentState:
    """Process the input and generate output."""
    try:
        user_input = state["input"]
        
        # Your processing logic here
        response = llm.invoke(f"Process this: {user_input}").content
        
        return {
            **state,
            "output": response
        }
    except Exception as e:
        logger.error(f"Processing failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def create_agent():
    """Create and return the agent."""
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("process", process_node)
    
    # Define flow
    workflow.set_entry_point("process")
    workflow.add_edge("process", END)
    
    return workflow.compile()

# Usage
if __name__ == "__main__":
    agent = create_agent()
    result = agent.invoke({"input": "Hello, world!", "output": "", "error": None})
    print(result["output"])
```

### Multi-Node Agent Template
```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define state
class MultiNodeState(TypedDict):
    input: str
    step1_result: str
    step2_result: str
    final_output: str
    error: Optional[str]

# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

def step1_node(state: MultiNodeState) -> MultiNodeState:
    """First processing step."""
    try:
        user_input = state["input"]
        
        # Step 1 processing
        result = llm.invoke(f"Step 1: Analyze {user_input}").content
        
        return {
            **state,
            "step1_result": result
        }
    except Exception as e:
        logger.error(f"Step 1 failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def step2_node(state: MultiNodeState) -> MultiNodeState:
    """Second processing step."""
    try:
        step1_result = state["step1_result"]
        
        # Step 2 processing
        result = llm.invoke(f"Step 2: Process {step1_result}").content
        
        return {
            **state,
            "step2_result": result
        }
    except Exception as e:
        logger.error(f"Step 2 failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def finalize_node(state: MultiNodeState) -> MultiNodeState:
    """Final processing step."""
    try:
        step1_result = state["step1_result"]
        step2_result = state["step2_result"]
        
        # Final processing
        result = llm.invoke(f"Finalize: {step1_result} + {step2_result}").content
        
        return {
            **state,
            "final_output": result
        }
    except Exception as e:
        logger.error(f"Finalization failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def create_multi_node_agent():
    """Create and return the multi-node agent."""
    workflow = StateGraph(MultiNodeState)
    
    # Add nodes
    workflow.add_node("step1", step1_node)
    workflow.add_node("step2", step2_node)
    workflow.add_node("finalize", finalize_node)
    
    # Define flow
    workflow.set_entry_point("step1")
    workflow.add_edge("step1", "step2")
    workflow.add_edge("step2", "finalize")
    workflow.add_edge("finalize", END)
    
    return workflow.compile()

# Usage
if __name__ == "__main__":
    agent = create_multi_node_agent()
    result = agent.invoke({
        "input": "Hello, world!",
        "step1_result": "",
        "step2_result": "",
        "final_output": "",
        "error": None
    })
    print(result["final_output"])
```

### Conditional Agent Template
```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, List, Dict, Literal
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define state
class ConditionalState(TypedDict):
    input: str
    intent: str
    output: str
    error: Optional[str]

# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)

def classify_intent(state: ConditionalState) -> ConditionalState:
    """Classify the intent of the input."""
    try:
        user_input = state["input"]
        
        # Intent classification
        response = llm.invoke(f"Classify this intent: {user_input}").content
        
        # Simple intent extraction (in practice, use proper parsing)
        if "question" in response.lower():
            intent = "question"
        elif "request" in response.lower():
            intent = "request"
        else:
            intent = "general"
        
        return {
            **state,
            "intent": intent
        }
    except Exception as e:
        logger.error(f"Intent classification failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def handle_question(state: ConditionalState) -> ConditionalState:
    """Handle question intent."""
    try:
        user_input = state["input"]
        
        response = llm.invoke(f"Answer this question: {user_input}").content
        
        return {
            **state,
            "output": response
        }
    except Exception as e:
        logger.error(f"Question handling failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def handle_request(state: ConditionalState) -> ConditionalState:
    """Handle request intent."""
    try:
        user_input = state["input"]
        
        response = llm.invoke(f"Process this request: {user_input}").content
        
        return {
            **state,
            "output": response
        }
    except Exception as e:
        logger.error(f"Request handling failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def handle_general(state: ConditionalState) -> ConditionalState:
    """Handle general intent."""
    try:
        user_input = state["input"]
        
        response = llm.invoke(f"Respond to this: {user_input}").content
        
        return {
            **state,
            "output": response
        }
    except Exception as e:
        logger.error(f"General handling failed: {str(e)}")
        return {
            **state,
            "error": str(e)
        }

def route_intent(state: ConditionalState) -> str:
    """Route based on intent."""
    intent = state.get("intent", "general")
    
    routing_map = {
        "question": "handle_question",
        "request": "handle_request",
        "general": "handle_general"
    }
    
    return routing_map.get(intent, "handle_general")

def create_conditional_agent():
    """Create and return the conditional agent."""
    workflow = StateGraph(ConditionalState)
    
    # Add nodes
    workflow.add_node("classify", classify_intent)
    workflow.add_node("handle_question", handle_question)
    workflow.add_node("handle_request", handle_request)
    workflow.add_node("handle_general", handle_general)
    
    # Define flow
    workflow.set_entry_point("classify")
    
    # Add conditional routing
    workflow.add_conditional_edges(
        "classify",
        route_intent,
        {
            "handle_question": "handle_question",
            "handle_request": "handle_request",
            "handle_general": "handle_general"
        }
    )
    
    # All handlers lead to END
    workflow.add_edge("handle_question", END)
    workflow.add_edge("handle_request", END)
    workflow.add_edge("handle_general", END)
    
    return workflow.compile()

# Usage
if __name__ == "__main__":
    agent = create_conditional_agent()
    result = agent.invoke({
        "input": "What is the weather like today?",
        "intent": "",
        "output": "",
        "error": None
    })
    print(result["output"])
```

## 🛠️ Utility Functions

### Error Handling Template
```python
def safe_execute(func, *args, **kwargs):
    """Safely execute a function with error handling."""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        logger.error(f"Function execution failed: {str(e)}")
        return {"error": str(e), "success": False}

def retry_on_failure(func, max_retries=3, delay=1):
    """Retry function execution on failure."""
    import time
    
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error(f"Max retries exceeded: {str(e)}")
                raise
            logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
            time.sleep(delay)
```

### State Validation Template
```python
def validate_state(state: Dict[str, Any], required_fields: List[str]) -> bool:
    """Validate that state contains required fields."""
    for field in required_fields:
        if field not in state or state[field] is None:
            logger.error(f"Missing required field: {field}")
            return False
    return True

def sanitize_input(input_text: str) -> str:
    """Sanitize user input."""
    if not input_text:
        return ""
    
    # Basic sanitization
    sanitized = input_text.strip()
    
    # Length limit
    if len(sanitized) > 10000:
        sanitized = sanitized[:10000]
    
    return sanitized
```

### Logging Template
```python
import logging
from datetime import datetime

def setup_logging(log_file: str = "agent.log"):
    """Setup comprehensive logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def log_agent_action(agent_name: str, action: str, details: Dict[str, Any]):
    """Log agent actions with structured data."""
    logger = logging.getLogger(agent_name)
    logger.info(f"Action: {action}, Details: {details}")

def log_performance_metrics(metrics: Dict[str, Any]):
    """Log performance metrics."""
    logger = logging.getLogger("performance")
    logger.info(f"Performance metrics: {metrics}")
```

## 📊 Testing Templates

### Unit Test Template
```python
import pytest
from unittest.mock import Mock, patch
from your_agent_module import create_agent

class TestAgent:
    def setup_method(self):
        """Setup test environment."""
        self.agent = create_agent()
    
    def test_basic_functionality(self):
        """Test basic agent functionality."""
        result = self.agent.invoke({
            "input": "test input",
            "output": "",
            "error": None
        })
        
        assert "output" in result
        assert result["output"] is not None
    
    def test_error_handling(self):
        """Test error handling."""
        with patch('your_agent_module.llm') as mock_llm:
            mock_llm.invoke.side_effect = Exception("Test error")
            
            result = self.agent.invoke({
                "input": "test input",
                "output": "",
                "error": None
            })
            
            assert "error" in result
            assert result["error"] is not None
    
    def test_state_validation(self):
        """Test state validation."""
        with pytest.raises(Exception):
            self.agent.invoke({
                "input": "",  # Empty input
                "output": "",
                "error": None
            })
```

### Integration Test Template
```python
import pytest
import asyncio
from your_agent_module import create_agent, process_request

class TestAgentIntegration:
    def test_end_to_end_workflow(self):
        """Test complete workflow."""
        # Test data
        test_input = "Process this data"
        
        # Execute workflow
        result = process_request(test_input)
        
        # Assertions
        assert result["status"] == "success"
        assert "output" in result
        assert result["output"] is not None
    
    @pytest.mark.asyncio
    async def test_async_processing(self):
        """Test async processing."""
        # Test async functionality
        result = await process_request_async("test input")
        
        assert result["status"] == "success"
```

---

**Usage**: Copy these templates and customize them for your specific use cases. They provide a solid foundation for building LangGraph agents with proper error handling, logging, and testing.
