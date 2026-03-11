# Phase 4: Specialized Applications - Project 7: Business Intelligence Agent

## 🎯 Learning Objectives
- Build domain-specific agents for business intelligence
- Implement data analysis and visualization capabilities
- Create automated reporting and insights generation
- Learn to integrate with business systems and databases

## 📚 Theory

### Business Intelligence Agents
BI agents specialize in analyzing business data, generating insights, and creating reports. They combine data processing capabilities with natural language understanding to provide actionable business intelligence.

### Key BI Capabilities:
1. **Data Analysis**: Statistical analysis, trend identification
2. **Report Generation**: Automated report creation
3. **Insight Discovery**: Pattern recognition and anomaly detection
4. **Visualization**: Chart and graph generation
5. **Predictive Analytics**: Forecasting and trend prediction

## 🛠️ Implementation

### Step 1: BI Agent Architecture and Data Models
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Optional, Any
from langchain_openai import ChatOpenAI
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
import sqlite3
import logging

logger = logging.getLogger(__name__)

@dataclass
class BusinessMetric:
    """Represents a business metric."""
    name: str
    value: float
    unit: str
    trend: str  # "up", "down", "stable"
    change_percent: float
    period: str

@dataclass
class Insight:
    """Represents a business insight."""
    title: str
    description: str
    impact: str  # "high", "medium", "low"
    confidence: float
    recommendations: List[str]

class BIState(TypedDict):
    query: str
    data_source: str
    raw_data: pd.DataFrame
    processed_data: pd.DataFrame
    metrics: List[BusinessMetric]
    insights: List[Insight]
    visualizations: List[str]
    report: str
    recommendations: List[str]

# Initialize LLM
llm = ChatOpenAI(model="gpt-4", temperature=0.3)

class DataConnector:
    """Handles data connections and retrieval."""
    
    def __init__(self):
        self.connections = {}
    
    def connect_to_database(self, connection_string: str):
        """Connect to a database."""
        try:
            conn = sqlite3.connect(connection_string)
            self.connections["database"] = conn
            logger.info("Database connection established")
        except Exception as e:
            logger.error(f"Database connection failed: {str(e)}")
            raise
    
    def query_data(self, query: str) -> pd.DataFrame:
        """Execute a data query."""
        if "database" not in self.connections:
            raise Exception("No database connection available")
        
        try:
            df = pd.read_sql_query(query, self.connections["database"])
            logger.info(f"Query executed successfully, returned {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Query execution failed: {str(e)}")
            raise
    
    def load_sample_data(self) -> pd.DataFrame:
        """Load sample business data for demonstration."""
        # Generate sample sales data
        np.random.seed(42)
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        
        data = []
        for date in dates:
            # Simulate seasonal patterns
            seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * date.dayofyear / 365)
            base_sales = 1000 * seasonal_factor
            
            # Add some randomness
            daily_sales = np.random.normal(base_sales, base_sales * 0.2)
            
            data.append({
                'date': date,
                'sales': max(0, daily_sales),
                'customers': int(daily_sales / 50),
                'region': np.random.choice(['North', 'South', 'East', 'West']),
                'product_category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home']),
                'promotion': np.random.choice([True, False], p=[0.2, 0.8])
            })
        
        return pd.DataFrame(data)

# Global data connector
data_connector = DataConnector()
```

### Step 2: Data Analysis Nodes
```python
def parse_business_query(state: BIState) -> BIState:
    """Parse and understand the business query."""
    query = state["query"]
    
    analysis_prompt = f"""
    Analyze this business intelligence query: "{query}"
    
    Determine:
    1. What type of analysis is needed (sales, customer, product, etc.)
    2. What time period is relevant
    3. What metrics should be calculated
    4. What data sources are needed
    
    Return a JSON response with your analysis.
    """
    
    try:
        analysis = llm.invoke(analysis_prompt).content
        analysis_data = json.loads(analysis)
        
        logger.info(f"Query analysis completed: {analysis_data}")
        
        return {
            **state,
            "analysis": analysis_data
        }
    except Exception as e:
        logger.error(f"Query analysis failed: {str(e)}")
        return {
            **state,
            "error": f"Query analysis failed: {str(e)}"
        }

def retrieve_data(state: BIState) -> BIState:
    """Retrieve relevant data based on the query."""
    try:
        # For demonstration, use sample data
        # In production, this would query actual business systems
        raw_data = data_connector.load_sample_data()
        
        logger.info(f"Data retrieved: {len(raw_data)} rows")
        
        return {
            **state,
            "raw_data": raw_data,
            "data_source": "sample_database"
        }
    except Exception as e:
        logger.error(f"Data retrieval failed: {str(e)}")
        return {
            **state,
            "error": f"Data retrieval failed: {str(e)}"
        }

def analyze_data(state: BIState) -> BIState:
    """Perform statistical analysis on the data."""
    raw_data = state["raw_data"]
    query = state["query"]
    
    try:
        # Basic statistical analysis
        analysis_results = {}
        
        # Sales analysis
        if "sales" in query.lower():
            sales_metrics = {
                "total_sales": raw_data['sales'].sum(),
                "average_daily_sales": raw_data['sales'].mean(),
                "sales_trend": calculate_trend(raw_data['sales']),
                "best_day": raw_data.loc[raw_data['sales'].idxmax(), 'date'],
                "worst_day": raw_data.loc[raw_data['sales'].idxmin(), 'date']
            }
            analysis_results["sales"] = sales_metrics
        
        # Customer analysis
        if "customer" in query.lower():
            customer_metrics = {
                "total_customers": raw_data['customers'].sum(),
                "average_daily_customers": raw_data['customers'].mean(),
                "customer_trend": calculate_trend(raw_data['customers']),
                "customer_per_sale": raw_data['customers'].sum() / raw_data['sales'].sum()
            }
            analysis_results["customers"] = customer_metrics
        
        # Regional analysis
        regional_analysis = raw_data.groupby('region').agg({
            'sales': ['sum', 'mean'],
            'customers': ['sum', 'mean']
        }).round(2)
        analysis_results["regional"] = regional_analysis.to_dict()
        
        # Product category analysis
        product_analysis = raw_data.groupby('product_category').agg({
            'sales': ['sum', 'mean'],
            'customers': ['sum', 'mean']
        }).round(2)
        analysis_results["products"] = product_analysis.to_dict()
        
        logger.info("Data analysis completed successfully")
        
        return {
            **state,
            "analysis_results": analysis_results
        }
        
    except Exception as e:
        logger.error(f"Data analysis failed: {str(e)}")
        return {
            **state,
            "error": f"Data analysis failed: {str(e)}"
        }

def calculate_trend(data: pd.Series) -> str:
    """Calculate trend direction for a time series."""
    if len(data) < 2:
        return "insufficient_data"
    
    # Simple linear trend calculation
    x = np.arange(len(data))
    y = data.values
    
    # Calculate slope
    slope = np.polyfit(x, y, 1)[0]
    
    if slope > 0.1:
        return "increasing"
    elif slope < -0.1:
        return "decreasing"
    else:
        return "stable"
```

### Step 3: Insight Generation and Visualization
```python
def generate_insights(state: BIState) -> BIState:
    """Generate business insights from analysis results."""
    analysis_results = state["analysis_results"]
    query = state["query"]
    
    insights_prompt = f"""
    Based on this business data analysis, generate key insights:
    
    Analysis Results: {json.dumps(analysis_results, indent=2)}
    Original Query: {query}
    
    Generate 3-5 key insights that would be valuable for business decision-making.
    For each insight, provide:
    1. A clear title
    2. A detailed description
    3. The business impact (high/medium/low)
    4. Confidence level (0-1)
    5. Specific recommendations
    
    Return as JSON array of insights.
    """
    
    try:
        insights_response = llm.invoke(insights_prompt).content
        insights_data = json.loads(insights_response)
        
        insights = []
        for insight_data in insights_data:
            insight = Insight(
                title=insight_data["title"],
                description=insight_data["description"],
                impact=insight_data["impact"],
                confidence=insight_data["confidence"],
                recommendations=insight_data["recommendations"]
            )
            insights.append(insight)
        
        logger.info(f"Generated {len(insights)} insights")
        
        return {
            **state,
            "insights": insights
        }
        
    except Exception as e:
        logger.error(f"Insight generation failed: {str(e)}")
        return {
            **state,
            "error": f"Insight generation failed: {str(e)}"
        }

def create_visualizations(state: BIState) -> BIState:
    """Create data visualizations."""
    raw_data = state["raw_data"]
    analysis_results = state["analysis_results"]
    
    try:
        visualizations = []
        
        # Sales trend chart
        plt.figure(figsize=(12, 6))
        plt.plot(raw_data['date'], raw_data['sales'])
        plt.title('Sales Trend Over Time')
        plt.xlabel('Date')
        plt.ylabel('Sales')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('sales_trend.png', dpi=300, bbox_inches='tight')
        plt.close()
        visualizations.append('sales_trend.png')
        
        # Regional sales comparison
        plt.figure(figsize=(10, 6))
        regional_sales = raw_data.groupby('region')['sales'].sum()
        plt.bar(regional_sales.index, regional_sales.values)
        plt.title('Total Sales by Region')
        plt.xlabel('Region')
        plt.ylabel('Total Sales')
        plt.tight_layout()
        plt.savefig('regional_sales.png', dpi=300, bbox_inches='tight')
        plt.close()
        visualizations.append('regional_sales.png')
        
        # Product category analysis
        plt.figure(figsize=(10, 6))
        product_sales = raw_data.groupby('product_category')['sales'].sum()
        plt.pie(product_sales.values, labels=product_sales.index, autopct='%1.1f%%')
        plt.title('Sales Distribution by Product Category')
        plt.tight_layout()
        plt.savefig('product_sales.png', dpi=300, bbox_inches='tight')
        plt.close()
        visualizations.append('product_sales.png')
        
        logger.info(f"Created {len(visualizations)} visualizations")
        
        return {
            **state,
            "visualizations": visualizations
        }
        
    except Exception as e:
        logger.error(f"Visualization creation failed: {str(e)}")
        return {
            **state,
            "error": f"Visualization creation failed: {str(e)}"
        }
```

### Step 4: Report Generation
```python
def generate_report(state: BIState) -> BIState:
    """Generate a comprehensive business intelligence report."""
    query = state["query"]
    analysis_results = state["analysis_results"]
    insights = state["insights"]
    visualizations = state["visualizations"]
    
    report_prompt = f"""
    Create a comprehensive business intelligence report based on:
    
    Original Query: {query}
    Analysis Results: {json.dumps(analysis_results, indent=2)}
    Key Insights: {[insight.__dict__ for insight in insights]}
    Visualizations: {visualizations}
    
    The report should include:
    1. Executive Summary
    2. Key Findings
    3. Detailed Analysis
    4. Insights and Recommendations
    5. Next Steps
    
    Format it as a professional business report.
    """
    
    try:
        report = llm.invoke(report_prompt).content
        
        logger.info("Business intelligence report generated")
        
        return {
            **state,
            "report": report
        }
        
    except Exception as e:
        logger.error(f"Report generation failed: {str(e)}")
        return {
            **state,
            "error": f"Report generation failed: {str(e)}"
        }

def create_bi_agent():
    """Create the business intelligence agent."""
    workflow = StateGraph(BIState)
    
    # Add nodes
    workflow.add_node("parse_query", parse_business_query)
    workflow.add_node("retrieve_data", retrieve_data)
    workflow.add_node("analyze_data", analyze_data)
    workflow.add_node("generate_insights", generate_insights)
    workflow.add_node("create_visualizations", create_visualizations)
    workflow.add_node("generate_report", generate_report)
    
    # Define flow
    workflow.set_entry_point("parse_query")
    workflow.add_edge("parse_query", "retrieve_data")
    workflow.add_edge("retrieve_data", "analyze_data")
    workflow.add_edge("analyze_data", "generate_insights")
    workflow.add_edge("generate_insights", "create_visualizations")
    workflow.add_edge("create_visualizations", "generate_report")
    workflow.add_edge("generate_report", END)
    
    return workflow.compile()

# Create BI agent
bi_agent = create_bi_agent()

def run_bi_analysis(query: str) -> Dict[str, Any]:
    """Run business intelligence analysis."""
    result = bi_agent.invoke({
        "query": query,
        "data_source": "",
        "raw_data": pd.DataFrame(),
        "processed_data": pd.DataFrame(),
        "metrics": [],
        "insights": [],
        "visualizations": [],
        "report": "",
        "recommendations": []
    })
    
    return {
        "query": result["query"],
        "insights": [insight.__dict__ for insight in result["insights"]],
        "visualizations": result["visualizations"],
        "report": result["report"],
        "analysis_results": result.get("analysis_results", {})
    }
```

## 🧪 Exercises

### Exercise 1: Add More Data Sources
Integrate with additional data sources like CRM, ERP, or external APIs.

### Exercise 2: Advanced Analytics
Implement more sophisticated analytics like forecasting and anomaly detection.

### Exercise 3: Real-time Dashboards
Create real-time dashboard capabilities.

## 🚀 Challenges

### Challenge 1: Multi-dimensional Analysis
Implement OLAP-style multi-dimensional analysis.

### Challenge 2: Predictive Analytics
Add machine learning capabilities for forecasting.

### Challenge 3: Natural Language Queries
Enable natural language querying of business data.

## 📁 Project Files

- `bi_agent.py` - Main implementation
- `data_connectors/` - Data source integrations
- `analytics/` - Analysis modules
- `visualizations/` - Chart generation
- `reports/` - Report templates
- `test_bi_agent.py` - Unit tests
- `README.md` - Project documentation

## 🎯 Success Criteria

By the end of this project, you should be able to:
- [ ] Build domain-specific BI agents
- [ ] Implement data analysis and visualization
- [ ] Generate automated business insights
- [ ] Create comprehensive reports
- [ ] Integrate with business systems

## 🔗 Next Steps

Move on to **Project 8: Capstone Project** where you'll build a complete agent system.

---

**Estimated Time**: 8-10 days
**Difficulty**: Advanced
**Prerequisites**: Project 6 completion
