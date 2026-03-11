# Phase 2: Intermediate Skills - Project 3: Research Assistant Agent

## 🎯 Learning Objectives
- Learn to create custom tools for LangGraph
- Implement function calling patterns
- Build agents that can perform research tasks
- Understand tool integration and error handling

## 📚 Theory

### Tools in LangGraph
Tools are functions that agents can call to perform specific tasks. They extend the agent's capabilities beyond just text generation.

### Tool Categories:
1. **Information Retrieval**: Web search, database queries
2. **Data Processing**: Calculations, transformations
3. **External APIs**: Weather, news, social media
4. **File Operations**: Reading, writing, processing files

## 🛠️ Implementation

### Step 1: Define Custom Tools
```python
from langchain.tools import BaseTool
from typing import Optional, Type
from pydantic import BaseModel, Field
import requests
import json
from datetime import datetime

class WebSearchInput(BaseModel):
    query: str = Field(description="The search query")

class WebSearchTool(BaseTool):
    name = "web_search"
    description = "Search the web for information"
    args_schema: Type[BaseModel] = WebSearchInput
    
    def _run(self, query: str) -> str:
        """Perform web search and return results."""
        try:
            # Using a mock search API (replace with real API)
            search_results = self.mock_web_search(query)
            return search_results
        except Exception as e:
            return f"Search failed: {str(e)}"
    
    def mock_web_search(self, query: str) -> str:
        """Mock web search implementation."""
        # In real implementation, use Google Search API, Bing API, etc.
        return f"Search results for '{query}': Found 5 relevant articles about {query}."

class CalculatorInput(BaseModel):
    expression: str = Field(description="Mathematical expression to evaluate")

class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Perform mathematical calculations"
    args_schema: Type[BaseModel] = CalculatorInput
    
    def _run(self, expression: str) -> str:
        """Evaluate mathematical expression safely."""
        try:
            # Simple safe evaluation (in production, use a proper math parser)
            allowed_chars = set('0123456789+-*/.() ')
            if not all(c in allowed_chars for c in expression):
                return "Invalid characters in expression"
            
            result = eval(expression)
            return f"Result: {result}"
        except Exception as e:
            return f"Calculation error: {str(e)}"

class NewsSearchInput(BaseModel):
    topic: str = Field(description="News topic to search for")

class NewsSearchTool(BaseTool):
    name = "news_search"
    description = "Search for recent news about a topic"
    args_schema: Type[BaseModel] = NewsSearchInput
    
    def _run(self, topic: str) -> str:
        """Search for news about a topic."""
        try:
            # Mock news search (replace with real news API)
            news_results = self.mock_news_search(topic)
            return news_results
        except Exception as e:
            return f"News search failed: {str(e)}"
    
    def mock_news_search(self, topic: str) -> str:
        """Mock news search implementation."""
        return f"Latest news about '{topic}': Found 3 recent articles with updates on {topic}."
```

### Step 2: Research Agent State and Nodes
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Optional
from langchain_openai import ChatOpenAI

class ResearchState(TypedDict):
    research_query: str
    search_results: List[Dict[str, str]]
    analysis: str
    final_report: str
    tools_used: List[str]

def analyze_query(state: ResearchState) -> ResearchState:
    """Analyze the research query and determine which tools to use."""
    query = state["research_query"]
    
    analysis_prompt = f"""
    Analyze this research query: "{query}"
    
    Determine:
    1. What type of information is needed
    2. Which tools would be most helpful
    3. What the expected output format should be
    
    Return a JSON response with your analysis.
    """
    
    analysis = llm.invoke(analysis_prompt).content
    
    return {
        **state,
        "analysis": analysis
    }

def execute_research(state: ResearchState) -> ResearchState:
    """Execute research using appropriate tools."""
    query = state["research_query"]
    search_results = []
    tools_used = []
    
    # Use web search tool
    web_tool = WebSearchTool()
    web_results = web_tool.run(query)
    search_results.append({
        "source": "web_search",
        "content": web_results,
        "timestamp": datetime.now().isoformat()
    })
    tools_used.append("web_search")
    
    # Use news search tool
    news_tool = NewsSearchTool()
    news_results = news_tool.run(query)
    search_results.append({
        "source": "news_search", 
        "content": news_results,
        "timestamp": datetime.now().isoformat()
    })
    tools_used.append("news_search")
    
    return {
        **state,
        "search_results": search_results,
        "tools_used": tools_used
    }

def synthesize_report(state: ResearchState) -> ResearchState:
    """Synthesize research results into a comprehensive report."""
    query = state["research_query"]
    search_results = state["search_results"]
    analysis = state["analysis"]
    
    synthesis_prompt = f"""
    Research Query: {query}
    
    Analysis: {analysis}
    
    Search Results:
    {json.dumps(search_results, indent=2)}
    
    Create a comprehensive research report that:
    1. Answers the original query
    2. Synthesizes information from all sources
    3. Provides key insights and findings
    4. Includes relevant details and context
    5. Cites sources appropriately
    
    Format the report in a clear, professional manner.
    """
    
    report = llm.invoke(synthesis_prompt).content
    
    return {
        **state,
        "final_report": report
    }
```

### Step 3: Build the Research Agent
```python
def create_research_agent():
    """Create the research assistant agent."""
    workflow = StateGraph(ResearchState)
    
    # Add nodes
    workflow.add_node("analyze_query", analyze_query)
    workflow.add_node("execute_research", execute_research)
    workflow.add_node("synthesize_report", synthesize_report)
    
    # Define flow
    workflow.set_entry_point("analyze_query")
    workflow.add_edge("analyze_query", "execute_research")
    workflow.add_edge("execute_research", "synthesize_report")
    workflow.add_edge("synthesize_report", END)
    
    return workflow.compile()

# Create the agent
research_agent = create_research_agent()

def run_research(query: str) -> str:
    """Run research on a given query."""
    result = research_agent.invoke({
        "research_query": query,
        "search_results": [],
        "analysis": "",
        "final_report": "",
        "tools_used": []
    })
    
    return result["final_report"]
```

## 🧪 Exercises

### Exercise 1: Add More Tools
Implement additional tools like:
- Weather information
- Stock prices
- Academic paper search
- Social media sentiment

### Exercise 2: Tool Selection Logic
Implement intelligent tool selection based on query analysis.

### Exercise 3: Result Validation
Add validation to ensure research results are accurate and relevant.

## 🚀 Challenges

### Challenge 1: Real API Integration
Replace mock tools with real API integrations (Google Search, News APIs, etc.).

### Challenge 2: Multi-source Verification
Implement cross-verification of information from multiple sources.

### Challenge 3: Citation Management
Build a proper citation system with source tracking and verification.

## 📁 Project Files

- `research_agent.py` - Main implementation
- `tools/` - Custom tool implementations
  - `web_search_tool.py`
  - `calculator_tool.py`
  - `news_search_tool.py`
- `test_research_agent.py` - Unit tests
- `README.md` - Project documentation

## 🎯 Success Criteria

By the end of this project, you should be able to:
- [ ] Create custom tools for LangGraph
- [ ] Implement function calling patterns
- [ ] Build research-capable agents
- [ ] Handle tool integration and errors
- [ ] Synthesize information from multiple sources

## 🔗 Next Steps

Move on to **Project 4: Smart Router Agent** where you'll learn about conditional logic and routing.

---

**Estimated Time**: 5-6 days
**Difficulty**: Intermediate
**Prerequisites**: Project 2 completion
