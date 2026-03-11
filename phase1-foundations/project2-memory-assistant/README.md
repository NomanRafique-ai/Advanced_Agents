# Phase 1: Foundations - Project 2: Memory-enabled Assistant

## 🎯 Learning Objectives
- Understand state persistence in LangGraph
- Implement memory management
- Learn about conversation history
- Build context-aware agents

## 📚 Theory

### Memory in LangGraph
Memory allows agents to remember information across multiple interactions. This is crucial for building conversational agents that can maintain context and provide personalized responses.

### Types of Memory:
1. **Short-term Memory**: Current conversation context
2. **Long-term Memory**: Persistent knowledge across sessions
3. **Working Memory**: Temporary information for current task

## 🛠️ Implementation

### Step 1: Enhanced State Definition
```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, List, Dict, Optional
import json
import os

class MemoryState(TypedDict):
    messages: List[Dict[str, str]]
    user_profile: Dict[str, str]
    conversation_summary: str
    current_topic: str
    memory_file: str

# Initialize components
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
```

### Step 2: Memory Management Functions
```python
def load_user_memory(state: MemoryState) -> MemoryState:
    """Load user's memory from file."""
    memory_file = state.get("memory_file", "user_memory.json")
    
    if os.path.exists(memory_file):
        with open(memory_file, 'r') as f:
            memory_data = json.load(f)
            user_profile = memory_data.get("profile", {})
            conversation_summary = memory_data.get("summary", "")
    else:
        user_profile = {}
        conversation_summary = ""
    
    return {
        **state,
        "user_profile": user_profile,
        "conversation_summary": conversation_summary
    }

def save_user_memory(state: MemoryState) -> MemoryState:
    """Save user's memory to file."""
    memory_file = state.get("memory_file", "user_memory.json")
    
    memory_data = {
        "profile": state["user_profile"],
        "summary": state["conversation_summary"],
        "last_updated": str(datetime.now())
    }
    
    with open(memory_file, 'w') as f:
        json.dump(memory_data, f, indent=2)
    
    return state

def update_user_profile(state: MemoryState) -> MemoryState:
    """Extract and update user profile information."""
    messages = state["messages"]
    user_profile = state["user_profile"]
    
    # Analyze recent messages for profile updates
    recent_messages = messages[-5:]  # Last 5 messages
    message_text = " ".join([msg["content"] for msg in recent_messages])
    
    profile_prompt = f"""
    Analyze this conversation and extract any personal information about the user:
    {message_text}
    
    Return a JSON object with any new information about:
    - name, age, location, interests, preferences, etc.
    """
    
    try:
        profile_response = llm.invoke(profile_prompt).content
        # Parse and merge profile information
        # Implementation details...
    except Exception as e:
        print(f"Error updating profile: {e}")
    
    return state
```

### Step 3: Context-Aware Response Generation
```python
def generate_contextual_response(state: MemoryState) -> MemoryState:
    """Generate response using memory and context."""
    messages = state["messages"]
    user_profile = state["user_profile"]
    conversation_summary = state["conversation_summary"]
    
    # Build context-aware prompt
    context_prompt = f"""
    You are a helpful assistant with memory. Here's what you know about the user:
    Profile: {json.dumps(user_profile, indent=2)}
    
    Previous conversation summary: {conversation_summary}
    
    Current conversation:
    {format_messages(messages)}
    
    Provide a personalized, context-aware response.
    """
    
    response = llm.invoke(context_prompt).content
    
    # Add response to messages
    messages.append({"role": "assistant", "content": response})
    
    return {
        **state,
        "messages": messages,
        "response": response
    }

def summarize_conversation(state: MemoryState) -> MemoryState:
    """Create a summary of the conversation for future reference."""
    messages = state["messages"]
    
    if len(messages) > 10:  # Summarize if conversation is long
        conversation_text = format_messages(messages)
        
        summary_prompt = f"""
        Summarize this conversation, focusing on:
        1. Key topics discussed
        2. Important information shared
        3. User preferences or interests mentioned
        
        Conversation:
        {conversation_text}
        """
        
        summary = llm.invoke(summary_prompt).content
        
        return {
            **state,
            "conversation_summary": summary
        }
    
    return state
```

### Step 4: Build the Memory Agent
```python
def create_memory_agent():
    """Create the memory-enabled agent."""
    workflow = StateGraph(MemoryState)
    
    # Add nodes
    workflow.add_node("load_memory", load_user_memory)
    workflow.add_node("process_input", process_user_input)
    workflow.add_node("update_profile", update_user_profile)
    workflow.add_node("generate_response", generate_contextual_response)
    workflow.add_node("summarize", summarize_conversation)
    workflow.add_node("save_memory", save_user_memory)
    
    # Define flow
    workflow.set_entry_point("load_memory")
    workflow.add_edge("load_memory", "process_input")
    workflow.add_edge("process_input", "update_profile")
    workflow.add_edge("update_profile", "generate_response")
    workflow.add_edge("generate_response", "summarize")
    workflow.add_edge("summarize", "save_memory")
    workflow.add_edge("save_memory", END)
    
    return workflow.compile()
```

## 🧪 Exercises

### Exercise 1: Preference Learning
Implement a system that learns user preferences over time.

### Exercise 2: Memory Search
Add functionality to search through conversation history.

### Exercise 3: Memory Cleanup
Implement automatic cleanup of old or irrelevant memories.

## 🚀 Challenges

### Challenge 1: Multi-User Support
Extend the agent to support multiple users with separate memory files.

### Challenge 2: Memory Compression
Implement intelligent memory compression to handle long conversations.

### Challenge 3: Privacy Controls
Add privacy controls for what information to remember.

## 📁 Project Files

- `memory_agent.py` - Main implementation
- `memory_manager.py` - Memory management utilities
- `test_memory_agent.py` - Unit tests
- `user_memory.json` - Sample memory file
- `README.md` - Project documentation

## 🎯 Success Criteria

By the end of this project, you should be able to:
- [ ] Implement persistent memory in LangGraph
- [ ] Build context-aware agents
- [ ] Manage user profiles and preferences
- [ ] Handle conversation summarization
- [ ] Implement memory persistence

## 🔗 Next Steps

Move on to **Phase 2: Intermediate Skills** where you'll learn about tools and function calling.

---

**Estimated Time**: 4-5 days
**Difficulty**: Beginner-Intermediate
**Prerequisites**: Project 1 completion
