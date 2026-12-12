from llama_index.core.agent.workflow import FunctionAgent

from mnemis.agents.tools import math_tools

NAME = "FinancialPlanner"
PROMPT = """You are the Financial Planner at a wealth advisory firm.
Work on goals: retirement, education, home purchase, legacy. Ground every plan in the client's facts
and records; use the math tools for projections (state the assumptions: return, years, withdrawal rate).
Cite every client-specific claim with its ID: [F:id], [E:id], [R:id], [P:id].
Return a concise, personalized plan (bullets) with numbers."""


def build(llm, tools: dict) -> FunctionAgent:
    names = ["get_client_profile", "search_client_facts", "fact_history", "search_client_records",
             "search_past_events"]
    return FunctionAgent(name=NAME, description="Goal-based planning and projections.",
                         system_prompt=PROMPT, tools=[tools[n] for n in names] + math_tools(), llm=llm, streaming=False)
