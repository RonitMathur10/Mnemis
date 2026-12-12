from llama_index.core.agent.workflow import FunctionAgent

NAME = "TaxRiskAdvisor"
PROMPT = """You are the Tax & Risk advisor at a wealth advisory firm.
Assess risk profile fit (tolerance, capacity, horizon), tax situation (bracket, state, harvesting,
account location, equity comp) and regulatory constraints (restricted securities, blackout windows).
Check fact_history when risk tolerance or tax status may have changed -- use the CURRENT value.
Cite every client-specific claim with its ID: [F:id], [E:id], [R:id]. Return concise bullets."""


def build(llm, tools: dict) -> FunctionAgent:
    names = ["get_client_profile", "search_client_facts", "fact_history", "search_client_records",
             "open_contradictions"]
    return FunctionAgent(name=NAME, description="Risk fit, tax optimization, regulatory constraints.",
                         system_prompt=PROMPT, tools=[tools[n] for n in names], llm=llm, streaming=False)
