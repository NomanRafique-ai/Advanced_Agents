# Phase 2: Intermediate Skills - Project 4: Smart Router Agent

## 🎯 Learning Objectives
- Learn conditional workflows and routing in LangGraph
- Implement intelligent request routing
- Build error handling and recovery mechanisms
- Create dynamic agent behavior based on context

## 📚 Theory

### Routing in LangGraph
Routing allows agents to make decisions about which path to take based on the current state. This enables dynamic behavior and specialized handling for different types of requests.

### Routing Patterns:
1. **Content-based Routing**: Route based on message content
2. **Intent-based Routing**: Route based on user intent
3. **Context-based Routing**: Route based on conversation context
4. **Priority-based Routing**: Route based on urgency or importance

## 🛠️ Implementation

### Step 1: Define Router State and Intent Classification
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Optional, Literal
from langchain_openai import ChatOpenAI
import json
import re

class RouterState(TypedDict):
    user_input: str
    intent: str
    confidence: float
    context: Dict[str, str]
    route_taken: str
    response: str
    error_message: Optional[str]

# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)

def classify_intent(state: RouterState) -> RouterState:
    """Classify user intent and determine routing."""
    user_input = state["user_input"]
    
    intent_prompt = f"""
    Classify the intent of this user input: "{user_input}"
    
    Possible intents:
    - greeting: Hello, hi, good morning, etc.
    - question: Asking for information or help
    - complaint: Expressing dissatisfaction or problems
    - compliment: Positive feedback or praise
    - request: Asking for a specific action or service
    - goodbye: Farewell or ending conversation
    - unknown: Cannot determine intent
    
    Return a JSON response with:
    {{
        "intent": "classified_intent",
        "confidence": 0.0-1.0,
        "reasoning": "explanation"
    }}
    """
    
    try:
        response = llm.invoke(intent_prompt).content
        intent_data = json.loads(response)
        
        return {
            **state,
            "intent": intent_data["intent"],
            "confidence": intent_data["confidence"]
        }
    except Exception as e:
        return {
            **state,
            "intent": "unknown",
            "confidence": 0.0,
            "error_message": f"Intent classification failed: {str(e)}"
        }
```

### Step 2: Implement Specialized Handlers
```python
def handle_greeting(state: RouterState) -> RouterState:
    """Handle greeting intents."""
    greeting_responses = [
        "Hello! How can I help you today?",
        "Hi there! What can I do for you?",
        "Good to see you! How may I assist you?",
        "Welcome! I'm here to help."
    ]
    
    import random
    response = random.choice(greeting_responses)
    
    return {
        **state,
        "response": response,
        "route_taken": "greeting_handler"
    }

def handle_question(state: RouterState) -> RouterState:
    """Handle question intents."""
    user_input = state["user_input"]
    
    question_prompt = f"""
    The user asked: "{user_input}"
    
    Provide a helpful, accurate answer. If you don't know something, 
    say so and suggest how they might find the information.
    """
    
    response = llm.invoke(question_prompt).content
    
    return {
        **state,
        "response": response,
        "route_taken": "question_handler"
    }

def handle_complaint(state: RouterState) -> RouterState:
    """Handle complaint intents."""
    user_input = state["user_input"]
    
    complaint_prompt = f"""
    The user has a complaint: "{user_input}"
    
    Respond with empathy and offer to help resolve the issue.
    Be understanding and professional.
    """
    
    response = llm.invoke(complaint_prompt).content
    
    return {
        **state,
        "response": response,
        "route_taken": "complaint_handler"
    }

def handle_compliment(state: RouterState) -> RouterState:
    """Handle compliment intents."""
    compliment_responses = [
        "Thank you so much! I really appreciate your kind words.",
        "That's very kind of you to say! I'm glad I could help.",
        "Thank you! It means a lot to hear positive feedback.",
        "I'm so happy to hear that! Thank you for the encouragement."
    ]
    
    import random
    response = random.choice(compliment_responses)
    
    return {
        **state,
        "response": response,
        "route_taken": "compliment_handler"
    }

def handle_request(state: RouterState) -> RouterState:
    """Handle request intents."""
    user_input = state["user_input"]
    
    request_prompt = f"""
    The user made a request: "{user_input}"
    
    Acknowledge the request and explain what you can do to help.
    If the request is something you cannot fulfill, explain why
    and suggest alternatives.
    """
    
    response = llm.invoke(request_prompt).content
    
    return {
        **state,
        "response": response,
        "route_taken": "request_handler"
    }

def handle_goodbye(state: RouterState) -> RouterState:
    """Handle goodbye intents."""
    goodbye_responses = [
        "Goodbye! Have a great day!",
        "Take care! Feel free to come back anytime.",
        "See you later! Thanks for chatting with me.",
        "Farewell! I hope I was helpful."
    ]
    
    import random
    response = random.choice(goodbye_responses)
    
    return {
        **state,
        "response": response,
        "route_taken": "goodbye_handler"
    }

def handle_unknown(state: RouterState) -> RouterState:
    """Handle unknown intents."""
    response = "I'm not sure I understand what you're looking for. Could you please rephrase your request or ask me something specific?"
    
    return {
        **state,
        "response": response,
        "route_taken": "unknown_handler"
    }
```

### Step 3: Implement Routing Logic
```python
def route_request(state: RouterState) -> str:
    """Determine which handler to route to based on intent."""
    intent = state.get("intent", "unknown")
    confidence = state.get("confidence", 0.0)
    
    # If confidence is too low, route to unknown handler
    if confidence < 0.5:
        return "handle_unknown"
    
    # Route based on intent
    routing_map = {
        "greeting": "handle_greeting",
        "question": "handle_question", 
        "complaint": "handle_complaint",
        "compliment": "handle_compliment",
        "request": "handle_request",
        "goodbye": "handle_goodbye",
        "unknown": "handle_unknown"
    }
    
    return routing_map.get(intent, "handle_unknown")

def add_context(state: RouterState) -> RouterState:
    """Add context information for better routing."""
    user_input = state["user_input"]
    
    # Extract context clues
    context = {}
    
    # Check for urgency indicators
    urgency_words = ["urgent", "asap", "immediately", "emergency"]
    if any(word in user_input.lower() for word in urgency_words):
        context["urgency"] = "high"
    
    # Check for emotional indicators
    emotion_words = {
        "happy": ["happy", "excited", "great", "wonderful"],
        "sad": ["sad", "disappointed", "upset", "frustrated"],
        "angry": ["angry", "mad", "furious", "annoyed"]
    }
    
    for emotion, words in emotion_words.items():
        if any(word in user_input.lower() for word in words):
            context["emotion"] = emotion
            break
    
    return {
        **state,
        "context": context
    }
```

### Step 4: Build the Router Agent
```python
def create_router_agent():
    """Create the smart router agent."""
    workflow = StateGraph(RouterState)
    
    # Add nodes
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("add_context", add_context)
    workflow.add_node("handle_greeting", handle_greeting)
    workflow.add_node("handle_question", handle_question)
    workflow.add_node("handle_complaint", handle_complaint)
    workflow.add_node("handle_compliment", handle_compliment)
    workflow.add_node("handle_request", handle_request)
    workflow.add_node("handle_goodbye", handle_goodbye)
    workflow.add_node("handle_unknown", handle_unknown)
    
    # Define flow
    workflow.set_entry_point("classify_intent")
    workflow.add_edge("classify_intent", "add_context")
    
    # Add conditional routing
    workflow.add_conditional_edges(
        "add_context",
        route_request,
        {
            "handle_greeting": "handle_greeting",
            "handle_question": "handle_question",
            "handle_complaint": "handle_complaint",
            "handle_compliment": "handle_compliment",
            "handle_request": "handle_request",
            "handle_goodbye": "handle_goodbye",
            "handle_unknown": "handle_unknown"
        }
    )
    
    # All handlers lead to END
    for handler in ["handle_greeting", "handle_question", "handle_complaint", 
                    "handle_compliment", "handle_request", "handle_goodbye", "handle_unknown"]:
        workflow.add_edge(handler, END)
    
    return workflow.compile()

# Create the agent
router_agent = create_router_agent()

def process_message(message: str) -> Dict[str, str]:
    """Process a message through the router agent."""
    result = router_agent.invoke({
        "user_input": message,
        "intent": "",
        "confidence": 0.0,
        "context": {},
        "route_taken": "",
        "response": "",
        "error_message": None
    })
    
    return {
        "response": result["response"],
        "intent": result["intent"],
        "confidence": result["confidence"],
        "route_taken": result["route_taken"]
    }
```

## 🧪 Exercises

### Exercise 1: Add More Intents
Implement additional intents like:
- Appointment scheduling
- Technical support
- Sales inquiries
- Feedback collection

### Exercise 2: Confidence Thresholds
Implement different confidence thresholds for different intents.

### Exercise 3: Context-aware Routing
Enhance routing to consider conversation history and context.

## 🚀 Challenges

### Challenge 1: Multi-intent Detection
Handle messages that contain multiple intents.

### Challenge 2: Dynamic Routing Rules
Implement user-configurable routing rules.

### Challenge 3: A/B Testing
Add A/B testing capabilities for different routing strategies.

## 📁 Project Files

- `router_agent.py` - Main implementation
- `handlers/` - Specialized handler modules
- `intent_classifier.py` - Intent classification logic
- `test_router_agent.py` - Unit tests
- `README.md` - Project documentation

## 🎯 Success Criteria

By the end of this project, you should be able to:
- [ ] Implement conditional routing in LangGraph
- [ ] Build intelligent request classification
- [ ] Create specialized handlers for different intents
- [ ] Handle routing errors and edge cases
- [ ] Implement context-aware routing decisions

## 🔗 Next Steps

Move on to **Phase 3: Advanced Concepts** where you'll learn about multi-agent systems.

---

**Estimated Time**: 5-6 days
**Difficulty**: Intermediate
**Prerequisites**: Project 3 completion
