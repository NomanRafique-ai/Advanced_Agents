# Phase 3: Advanced Concepts - Project 6: Production-Ready Agent

## 🎯 Learning Objectives
- Learn deployment considerations for LangGraph agents
- Implement monitoring and observability
- Build error handling and recovery mechanisms
- Create scalable and maintainable agent systems

## 📚 Theory

### Production Considerations
Building agents for production requires attention to reliability, scalability, monitoring, and maintainability. This involves implementing proper error handling, logging, metrics, and deployment strategies.

### Key Production Aspects:
1. **Reliability**: Error handling, retries, circuit breakers
2. **Scalability**: Load balancing, horizontal scaling
3. **Monitoring**: Metrics, logging, alerting
4. **Security**: Authentication, authorization, data protection
5. **Maintainability**: Code organization, testing, documentation

## 🛠️ Implementation

### Step 1: Production Agent Architecture
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Optional, Any
from langchain_openai import ChatOpenAI
import logging
import time
import json
from datetime import datetime
from dataclasses import dataclass
import asyncio
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class AgentMetrics:
    """Track agent performance metrics."""
    request_count: int = 0
    success_count: int = 0
    error_count: int = 0
    average_response_time: float = 0.0
    last_request_time: Optional[datetime] = None

class ProductionAgentState(TypedDict):
    request_id: str
    user_input: str
    response: str
    error_message: Optional[str]
    processing_time: float
    metrics: Dict[str, Any]
    retry_count: int
    circuit_breaker_state: str

class CircuitBreaker:
    """Circuit breaker pattern for fault tolerance."""
    
    def __init__(self, failure_threshold: int = 5, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    
    def can_execute(self) -> bool:
        """Check if the circuit breaker allows execution."""
        if self.state == "CLOSED":
            return True
        elif self.state == "OPEN":
            if time.time() - self.last_failure_time > self.timeout:
                self.state = "HALF_OPEN"
                return True
            return False
        else:  # HALF_OPEN
            return True
    
    def record_success(self):
        """Record a successful execution."""
        self.failure_count = 0
        self.state = "CLOSED"
    
    def record_failure(self):
        """Record a failed execution."""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
            logger.warning(f"Circuit breaker opened after {self.failure_count} failures")

# Global circuit breaker instance
circuit_breaker = CircuitBreaker()
agent_metrics = AgentMetrics()
```

### Step 2: Implement Production Nodes
```python
def validate_input(state: ProductionAgentState) -> ProductionAgentState:
    """Validate and sanitize user input."""
    user_input = state["user_input"]
    
    # Input validation
    if not user_input or len(user_input.strip()) == 0:
        return {
            **state,
            "error_message": "Empty input provided",
            "response": "Please provide a valid input."
        }
    
    if len(user_input) > 10000:  # Length limit
        return {
            **state,
            "error_message": "Input too long",
            "response": "Input is too long. Please keep it under 10,000 characters."
        }
    
    # Sanitize input (basic example)
    sanitized_input = user_input.strip()
    
    logger.info(f"Input validated for request {state['request_id']}")
    
    return {
        **state,
        "user_input": sanitized_input
    }

def check_circuit_breaker(state: ProductionAgentState) -> ProductionAgentState:
    """Check circuit breaker state before processing."""
    if not circuit_breaker.can_execute():
        logger.warning(f"Circuit breaker is OPEN for request {state['request_id']}")
        return {
            **state,
            "error_message": "Service temporarily unavailable",
            "response": "The service is temporarily unavailable. Please try again later.",
            "circuit_breaker_state": "OPEN"
        }
    
    return {
        **state,
        "circuit_breaker_state": circuit_breaker.state
    }

def process_with_retry(state: ProductionAgentState) -> ProductionAgentState:
    """Process request with retry logic."""
    max_retries = 3
    retry_count = state.get("retry_count", 0)
    
    if retry_count >= max_retries:
        logger.error(f"Max retries exceeded for request {state['request_id']}")
        return {
            **state,
            "error_message": "Max retries exceeded",
            "response": "Unable to process request after multiple attempts."
        }
    
    try:
        # Simulate processing with potential failure
        user_input = state["user_input"]
        
        # Mock LLM call with potential failure
        if "fail" in user_input.lower():
            raise Exception("Simulated processing failure")
        
        # Successful processing
        response = f"Processed: {user_input}"
        
        circuit_breaker.record_success()
        agent_metrics.success_count += 1
        
        logger.info(f"Request {state['request_id']} processed successfully")
        
        return {
            **state,
            "response": response,
            "retry_count": retry_count
        }
        
    except Exception as e:
        retry_count += 1
        circuit_breaker.record_failure()
        agent_metrics.error_count += 1
        
        logger.error(f"Processing failed for request {state['request_id']}: {str(e)}")
        
        if retry_count < max_retries:
            logger.info(f"Retrying request {state['request_id']} (attempt {retry_count + 1})")
            return {
                **state,
                "retry_count": retry_count,
                "error_message": f"Retry {retry_count}: {str(e)}"
            }
        else:
            return {
                **state,
                "error_message": f"Final failure: {str(e)}",
                "response": "I encountered an error processing your request. Please try again."
            }

def record_metrics(state: ProductionAgentState) -> ProductionAgentState:
    """Record performance metrics."""
    processing_time = time.time() - state.get("start_time", time.time())
    
    agent_metrics.request_count += 1
    agent_metrics.last_request_time = datetime.now()
    
    # Update average response time
    total_time = agent_metrics.average_response_time * (agent_metrics.request_count - 1)
    agent_metrics.average_response_time = (total_time + processing_time) / agent_metrics.request_count
    
    metrics = {
        "request_count": agent_metrics.request_count,
        "success_count": agent_metrics.success_count,
        "error_count": agent_metrics.error_count,
        "average_response_time": agent_metrics.average_response_time,
        "processing_time": processing_time,
        "circuit_breaker_state": state.get("circuit_breaker_state", "CLOSED")
    }
    
    logger.info(f"Metrics recorded for request {state['request_id']}: {metrics}")
    
    return {
        **state,
        "metrics": metrics,
        "processing_time": processing_time
    }
```

### Step 3: Implement Monitoring and Health Checks
```python
class HealthChecker:
    """Health check system for the agent."""
    
    def __init__(self):
        self.health_status = "healthy"
        self.last_health_check = datetime.now()
    
    def check_health(self) -> Dict[str, Any]:
        """Perform comprehensive health check."""
        health_status = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "request_count": agent_metrics.request_count,
                "success_rate": agent_metrics.success_count / max(agent_metrics.request_count, 1),
                "average_response_time": agent_metrics.average_response_time,
                "circuit_breaker_state": circuit_breaker.state
            },
            "checks": {}
        }
        
        # Check circuit breaker
        if circuit_breaker.state == "OPEN":
            health_status["status"] = "degraded"
            health_status["checks"]["circuit_breaker"] = "OPEN"
        
        # Check error rate
        error_rate = agent_metrics.error_count / max(agent_metrics.request_count, 1)
        if error_rate > 0.1:  # 10% error rate threshold
            health_status["status"] = "degraded"
            health_status["checks"]["error_rate"] = f"{error_rate:.2%}"
        
        # Check response time
        if agent_metrics.average_response_time > 5.0:  # 5 second threshold
            health_status["status"] = "degraded"
            health_status["checks"]["response_time"] = f"{agent_metrics.average_response_time:.2f}s"
        
        self.health_status = health_status["status"]
        self.last_health_check = datetime.now()
        
        return health_status

# Global health checker
health_checker = HealthChecker()

def health_check_node(state: ProductionAgentState) -> ProductionAgentState:
    """Perform health check."""
    health_status = health_checker.check_health()
    
    logger.info(f"Health check performed: {health_status['status']}")
    
    return {
        **state,
        "health_status": health_status
    }
```

### Step 4: Build Production Agent
```python
def create_production_agent():
    """Create the production-ready agent."""
    workflow = StateGraph(ProductionAgentState)
    
    # Add nodes
    workflow.add_node("validate_input", validate_input)
    workflow.add_node("check_circuit_breaker", check_circuit_breaker)
    workflow.add_node("process_with_retry", process_with_retry)
    workflow.add_node("record_metrics", record_metrics)
    workflow.add_node("health_check", health_check_node)
    
    # Define flow
    workflow.set_entry_point("validate_input")
    workflow.add_edge("validate_input", "check_circuit_breaker")
    workflow.add_edge("check_circuit_breaker", "process_with_retry")
    workflow.add_edge("process_with_retry", "record_metrics")
    workflow.add_edge("record_metrics", "health_check")
    workflow.add_edge("health_check", END)
    
    return workflow.compile()

# Create production agent
production_agent = create_production_agent()

def process_production_request(user_input: str) -> Dict[str, Any]:
    """Process a request with production features."""
    request_id = f"req_{int(time.time() * 1000)}"
    start_time = time.time()
    
    logger.info(f"Processing request {request_id}: {user_input[:100]}...")
    
    result = production_agent.invoke({
        "request_id": request_id,
        "user_input": user_input,
        "response": "",
        "error_message": None,
        "processing_time": 0.0,
        "metrics": {},
        "retry_count": 0,
        "circuit_breaker_state": "CLOSED",
        "start_time": start_time
    })
    
    return {
        "request_id": result["request_id"],
        "response": result["response"],
        "error_message": result.get("error_message"),
        "processing_time": result["processing_time"],
        "metrics": result["metrics"],
        "health_status": result.get("health_status", {})
    }

# API endpoint simulation
def api_endpoint(request_data: Dict[str, str]) -> Dict[str, Any]:
    """Simulate API endpoint for the production agent."""
    try:
        user_input = request_data.get("input", "")
        result = process_production_request(user_input)
        
        return {
            "status": "success",
            "data": result
        }
    except Exception as e:
        logger.error(f"API endpoint error: {str(e)}")
        return {
            "status": "error",
            "message": str(e)
        }
```

## 🧪 Exercises

### Exercise 1: Add Rate Limiting
Implement rate limiting to prevent abuse.

### Exercise 2: Add Authentication
Implement API key authentication.

### Exercise 3: Add Caching
Implement response caching for common requests.

## 🚀 Challenges

### Challenge 1: Distributed Deployment
Design the agent for distributed deployment across multiple servers.

### Challenge 2: Database Integration
Add persistent storage for metrics and logs.

### Challenge 3: Auto-scaling
Implement auto-scaling based on load metrics.

## 📁 Project Files

- `production_agent.py` - Main implementation
- `monitoring/` - Monitoring and metrics
  - `health_checker.py`
  - `metrics_collector.py`
  - `alerting.py`
- `deployment/` - Deployment configurations
  - `docker/`
  - `kubernetes/`
- `tests/` - Comprehensive test suite
- `README.md` - Project documentation

## 🎯 Success Criteria

By the end of this project, you should be able to:
- [ ] Build production-ready agent systems
- [ ] Implement comprehensive error handling
- [ ] Add monitoring and observability
- [ ] Design for scalability and reliability
- [ ] Deploy agents in production environments

## 🔗 Next Steps

Move on to **Phase 4: Specialized Applications** where you'll build domain-specific agents.

---

**Estimated Time**: 7-8 days
**Difficulty**: Advanced
**Prerequisites**: Project 5 completion
