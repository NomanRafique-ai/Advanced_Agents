# Phase 1: Foundations - Project 1: Simple Chat Agent

## 🎯 Learning Objectives
- Understand LangGraph basic concepts
- Build your first agent
- Learn about nodes, edges, and state
- Implement basic conversation flow

## 📚 Theory

### What is LangGraph?
LangGraph is a library for building stateful, multi-actor applications with LLMs. It's built on top of LangChain and provides a graph-based approach to building AI agents.

### Key Concepts:
1. **Nodes**: Functions that process input and return output
2. **Edges**: Connections between nodes that define the flow
3. **State**: Shared data structure that persists across nodes
4. **Graph**: The overall structure connecting nodes and edges

## 🛠️ Implementation

### Step 1: Basic Setup
```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, List

# Define the state
class AgentState(TypedDict):
    messages: List[str]
    user_input: str
    response: str

# Initialize the LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
```

### Step 2: Create Nodes
```python
def process_user_input(state: AgentState) -> AgentState:
    """Process the user input and prepare for response generation."""
    user_input = state["user_input"]
    messages = state.get("messages", [])
    messages.append(f"User: {user_input}")
    
    return {
        "messages": messages,
        "user_input": user_input,
        "response": ""
    }

def generate_response(state: AgentState) -> AgentState:
    """Generate a response using the LLM."""
    messages = state["messages"]
    conversation_history = "\n".join(messages)
    
    prompt = f"""
    You are a helpful assistant. Here's the conversation so far:
    {conversation_history}
    
    Please provide a helpful response.
    """
    
    response = llm.invoke(prompt).content
    
    return {
        "messages": messages + [f"Assistant: {response}"],
        "user_input": state["user_input"],
        "response": response
    }
```

### Step 3: Build the Graph
```python
def create_chat_agent():
    """Create and return the chat agent graph."""
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("process_input", process_user_input)
    workflow.add_node("generate_response", generate_response)
    
    # Define the flow
    workflow.set_entry_point("process_input")
    workflow.add_edge("process_input", "generate_response")
    workflow.add_edge("generate_response", END)
    
    return workflow.compile()

# Create the agent
agent = create_chat_agent()
```

### Step 4: Run the Agent
```python
def chat_with_agent():
    """Interactive chat with the agent."""
    print("Chat Agent Started! Type 'quit' to exit.")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == 'quit':
            break
            
        result = agent.invoke({
            "messages": [],
            "user_input": user_input,
            "response": ""
        })
        
        print(f"Agent: {result['response']}")

if __name__ == "__main__":
    chat_with_agent()
```

## 🧪 Exercises

### Exercise 1: Add Personality
Modify the agent to have a specific personality (e.g., friendly, professional, humorous).

### Exercise 2: Add Context Awareness
Make the agent remember previous parts of the conversation.

### Exercise 3: Add Error Handling
Implement proper error handling for API failures.

## 🚀 Challenges

### Challenge 1: Multi-turn Conversations
Extend the agent to handle multi-turn conversations with proper context.

### Challenge 2: Topic Detection
Add a node that detects the topic of conversation and adjusts responses accordingly.

### Challenge 3: Response Validation
Add a validation step to ensure responses are appropriate and helpful.

## 📁 Project Files

- `simple_chat_agent.py` - Main implementation
- `test_chat_agent.py` - Unit tests
- `requirements.txt` - Dependencies
- `README.md` - Project documentation

## 🎯 Success Criteria

By the end of this project, you should be able to:
- [ ] Build a basic LangGraph agent
- [ ] Understand node and edge concepts
- [ ] Implement state management
- [ ] Handle basic conversation flow
- [ ] Test and debug your agent

## 🔗 Next Steps

Once you complete this project, move on to **Project 2: Memory-enabled Assistant** where you'll learn about persistent state and memory management.

---

**Estimated Time**: 3-4 days
**Difficulty**: Beginner
**Prerequisites**: Basic Python knowledge
