# tool create
import os
 
from langchain import OpenAI

llm = OpenAI(temperature=0)

from langchain.agents import initialize_agent, AgentType
from langchain.tools import tool
import requests

@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
    Fetches the currency conversion factor between base_currency and target_currency
    """
    url = f'https://v6.exchangerate-api.com/v6/c754eab14ffab33112e380ca/pair/{base_currency}/{target_currency}'
    response = requests.get(url).json()

    if "conversion_rate" in response:
        return response["conversion_rate"]
    else:
        raise ValueError("Conversion rate not found in API response")

# Tool 2: Convert currency
@tool
def convert(base_currency_value: float, conversion_rate: float) -> float:
    """
    Calculates target currency value from base currency value and conversion rate
    """
    return base_currency_value * conversion_rate

# Initialize LLM
 

# Initialize the agent
agent_executor = initialize_agent(
    tools=[get_conversion_factor, convert],
    llm=llm,
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

result = agent_executor.invoke({"input": "Convert 100 USD to INR"})
print(result)

