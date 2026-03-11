# Phase 3: Advanced Concepts - Project 5: Multi-Agent Team

## 🎯 Learning Objectives
- Learn agent collaboration patterns
- Implement communication between agents
- Build coordinated multi-agent workflows
- Understand agent orchestration and management

## 📚 Theory

### Multi-Agent Systems
Multi-agent systems involve multiple specialized agents working together to solve complex problems. Each agent has specific capabilities and they coordinate through communication protocols.

### Collaboration Patterns:
1. **Sequential**: Agents work in sequence, passing results
2. **Parallel**: Agents work simultaneously on different tasks
3. **Hierarchical**: One agent coordinates others
4. **Peer-to-peer**: Agents communicate directly with each other

## 🛠️ Implementation

### Step 1: Define Agent Roles and Communication
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Optional
from langchain_openai import ChatOpenAI
import json
import asyncio
from datetime import datetime

class TeamState(TypedDict):
    task: str
    agents: List[str]
    agent_results: Dict[str, str]
    coordinator_decision: str
    final_output: str
    communication_log: List[Dict[str, str]]

# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

class Agent:
    def __init__(self, name: str, role: str, capabilities: List[str]):
        self.name = name
        self.role = role
        self.capabilities = capabilities
        self.llm = llm
    
    def process_task(self, task: str, context: Dict[str, str]) -> str:
        """Process a task based on agent's role and capabilities."""
        prompt = f"""
        You are {self.name}, a {self.role} agent.
        Your capabilities: {', '.join(self.capabilities)}
        
        Task: {task}
        Context: {json.dumps(context, indent=2)}
        
        Provide your analysis and recommendations based on your expertise.
        """
        
        return self.llm.invoke(prompt).content
```

### Step 2: Create Specialized Agents
```python
# Define specialized agents
research_agent = Agent(
    name="ResearchBot",
    role="Research Specialist",
    capabilities=["web_search", "data_analysis", "fact_checking"]
)

writing_agent = Agent(
    name="WriterBot", 
    role="Content Writer",
    capabilities=["content_creation", "editing", "proofreading"]
)

review_agent = Agent(
    name="ReviewBot",
    role="Quality Reviewer", 
    capabilities=["quality_assessment", "fact_verification", "improvement_suggestions"]
)

coordinator_agent = Agent(
    name="CoordinatorBot",
    role="Team Coordinator",
    capabilities=["task_decomposition", "coordination", "decision_making"]
)

def research_phase(state: TeamState) -> TeamState:
    """Research phase - gather information."""
    task = state["task"]
    
    research_result = research_agent.process_task(
        task, 
        {"phase": "research", "requirements": "comprehensive information gathering"}
    )
    
    communication_log = state.get("communication_log", [])
    communication_log.append({
        "timestamp": datetime.now().isoformat(),
        "from": "CoordinatorBot",
        "to": "ResearchBot", 
        "message": f"Please research: {task}",
        "phase": "research"
    })
    
    communication_log.append({
        "timestamp": datetime.now().isoformat(),
        "from": "ResearchBot",
        "to": "CoordinatorBot",
        "message": "Research completed",
        "phase": "research"
    })
    
    agent_results = state.get("agent_results", {})
    agent_results["research"] = research_result
    
    return {
        **state,
        "agent_results": agent_results,
        "communication_log": communication_log
    }

def writing_phase(state: TeamState) -> TeamState:
    """Writing phase - create content."""
    task = state["task"]
    research_result = state["agent_results"].get("research", "")
    
    writing_result = writing_agent.process_task(
        task,
        {
            "phase": "writing",
            "research_data": research_result,
            "requirements": "create comprehensive content"
        }
    )
    
    communication_log = state.get("communication_log", [])
    communication_log.append({
        "timestamp": datetime.now().isoformat(),
        "from": "CoordinatorBot",
        "to": "WriterBot",
        "message": f"Create content for: {task}",
        "phase": "writing"
    })
    
    communication_log.append({
        "timestamp": datetime.now().isoformat(),
        "from": "WriterBot", 
        "to": "CoordinatorBot",
        "message": "Content created",
        "phase": "writing"
    })
    
    agent_results = state["agent_results"]
    agent_results["writing"] = writing_result
    
    return {
        **state,
        "agent_results": agent_results,
        "communication_log": communication_log
    }

def review_phase(state: TeamState) -> TeamState:
    """Review phase - quality assessment."""
    task = state["task"]
    writing_result = state["agent_results"].get("writing", "")
    research_result = state["agent_results"].get("research", "")
    
    review_result = review_agent.process_task(
        task,
        {
            "phase": "review",
            "content": writing_result,
            "research": research_result,
            "requirements": "quality assessment and improvements"
        }
    )
    
    communication_log = state.get("communication_log", [])
    communication_log.append({
        "timestamp": datetime.now().isoformat(),
        "from": "CoordinatorBot",
        "to": "ReviewBot",
        "message": f"Review content for: {task}",
        "phase": "review"
    })
    
    communication_log.append({
        "timestamp": datetime.now().isoformat(),
        "from": "ReviewBot",
        "to": "CoordinatorBot", 
        "message": "Review completed",
        "phase": "review"
    })
    
    agent_results = state["agent_results"]
    agent_results["review"] = review_result
    
    return {
        **state,
        "agent_results": agent_results,
        "communication_log": communication_log
    }

def coordination_phase(state: TeamState) -> TeamState:
    """Coordination phase - synthesize results."""
    task = state["task"]
    agent_results = state["agent_results"]
    
    coordination_result = coordinator_agent.process_task(
        task,
        {
            "phase": "coordination",
            "research": agent_results.get("research", ""),
            "writing": agent_results.get("writing", ""),
            "review": agent_results.get("review", ""),
            "requirements": "synthesize all inputs into final output"
        }
    )
    
    communication_log = state.get("communication_log", [])
    communication_log.append({
        "timestamp": datetime.now().isoformat(),
        "from": "CoordinatorBot",
        "to": "All",
        "message": "Synthesizing final output",
        "phase": "coordination"
    })
    
    return {
        **state,
        "coordinator_decision": coordination_result,
        "final_output": coordination_result,
        "communication_log": communication_log
    }
```

### Step 3: Implement Parallel Processing
```python
def parallel_research_writing(state: TeamState) -> TeamState:
    """Run research and writing phases in parallel."""
    task = state["task"]
    
    # Simulate parallel processing
    research_result = research_agent.process_task(
        task,
        {"phase": "research", "requirements": "comprehensive information gathering"}
    )
    
    writing_result = writing_agent.process_task(
        task,
        {
            "phase": "writing", 
            "research_data": "",  # Would be updated in real parallel processing
            "requirements": "create comprehensive content"
        }
    )
    
    agent_results = state.get("agent_results", {})
    agent_results["research"] = research_result
    agent_results["writing"] = writing_result
    
    communication_log = state.get("communication_log", [])
    communication_log.extend([
        {
            "timestamp": datetime.now().isoformat(),
            "from": "CoordinatorBot",
            "to": "ResearchBot",
            "message": f"Research: {task}",
            "phase": "parallel"
        },
        {
            "timestamp": datetime.now().isoformat(),
            "from": "CoordinatorBot", 
            "to": "WriterBot",
            "message": f"Write: {task}",
            "phase": "parallel"
        }
    ])
    
    return {
        **state,
        "agent_results": agent_results,
        "communication_log": communication_log
    }
```

### Step 4: Build the Multi-Agent Team
```python
def create_multi_agent_team():
    """Create the multi-agent team workflow."""
    workflow = StateGraph(TeamState)
    
    # Add nodes
    workflow.add_node("research_phase", research_phase)
    workflow.add_node("writing_phase", writing_phase)
    workflow.add_node("review_phase", review_phase)
    workflow.add_node("coordination_phase", coordination_phase)
    workflow.add_node("parallel_research_writing", parallel_research_writing)
    
    # Define sequential flow
    workflow.set_entry_point("research_phase")
    workflow.add_edge("research_phase", "writing_phase")
    workflow.add_edge("writing_phase", "review_phase")
    workflow.add_edge("review_phase", "coordination_phase")
    workflow.add_edge("coordination_phase", END)
    
    return workflow.compile()

def create_parallel_team():
    """Create parallel processing team workflow."""
    workflow = StateGraph(TeamState)
    
    # Add nodes
    workflow.add_node("parallel_research_writing", parallel_research_writing)
    workflow.add_node("review_phase", review_phase)
    workflow.add_node("coordination_phase", coordination_phase)
    
    # Define parallel flow
    workflow.set_entry_point("parallel_research_writing")
    workflow.add_edge("parallel_research_writing", "review_phase")
    workflow.add_edge("review_phase", "coordination_phase")
    workflow.add_edge("coordination_phase", END)
    
    return workflow.compile()

# Create team instances
sequential_team = create_multi_agent_team()
parallel_team = create_parallel_team()

def run_team_task(task: str, mode: str = "sequential") -> Dict[str, str]:
    """Run a task with the multi-agent team."""
    team = sequential_team if mode == "sequential" else parallel_team
    
    result = team.invoke({
        "task": task,
        "agents": ["ResearchBot", "WriterBot", "ReviewBot", "CoordinatorBot"],
        "agent_results": {},
        "coordinator_decision": "",
        "final_output": "",
        "communication_log": []
    })
    
    return {
        "final_output": result["final_output"],
        "agent_results": result["agent_results"],
        "communication_log": result["communication_log"]
    }
```

## 🧪 Exercises

### Exercise 1: Add More Agents
Implement additional specialized agents:
- Data Analyst Agent
- Designer Agent
- Translator Agent
- Security Agent

### Exercise 2: Agent Communication Protocols
Implement formal communication protocols between agents.

### Exercise 3: Conflict Resolution
Add mechanisms for resolving conflicts between agents.

## 🚀 Challenges

### Challenge 1: Dynamic Agent Selection
Implement dynamic selection of agents based on task requirements.

### Challenge 2: Agent Learning
Add learning capabilities so agents improve over time.

### Challenge 3: Scalability
Design the system to handle large numbers of agents efficiently.

## 📁 Project Files

- `multi_agent_team.py` - Main implementation
- `agents/` - Individual agent implementations
  - `research_agent.py`
  - `writing_agent.py`
  - `review_agent.py`
  - `coordinator_agent.py`
- `communication/` - Communication protocols
- `test_multi_agent.py` - Unit tests
- `README.md` - Project documentation

## 🎯 Success Criteria

By the end of this project, you should be able to:
- [ ] Design multi-agent architectures
- [ ] Implement agent collaboration patterns
- [ ] Build communication protocols between agents
- [ ] Handle parallel and sequential agent workflows
- [ ] Manage agent coordination and orchestration

## 🔗 Next Steps

Move on to **Project 6: Production-Ready Agent** where you'll learn about deployment and monitoring.

---

**Estimated Time**: 6-7 days
**Difficulty**: Advanced
**Prerequisites**: Project 4 completion
