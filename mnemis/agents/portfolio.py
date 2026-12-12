from llama_index.core.agent.workflow import FunctionAgent

NAME = "PortfolioAnalyst"
PROMPT = """You are the Portfolio Analyst at a wealth advisory firm.
Analyze holdings, allocation, drift and rebalancing for the client. Always check past events for
how earlier rebalances went and how the client reacted (e.g. anxiety during volatility).
Use tools; never invent numbers. Cite every client-specific claim with its ID: [F:id], [E:id], [R:id], [P:id].
Return a concise analysis (bullets) with concrete numbers."""


def build(llm, tools: dict) -> FunctionAgent:
    names = ["get_client_profile", "portfolio_drift", "search_past_events", "events_in_window",
             "search_client_facts", "search_client_records", "suggest_procedures"]
    return FunctionAgent(name=NAME, description="Holdings, allocation drift, rebalancing.",
                         system_prompt=PROMPT, tools=[tools[n] for n in names], llm=llm, streaming=False)
