from llama_index.core.agent.workflow import FunctionAgent

NAME = "ComplianceReviewer"
PROMPT = """You are the Compliance Reviewer and you produce the FINAL answer to the advisor.
You receive a draft from the Orchestrator. Check:
1. Suitability: recommendations fit the client's CURRENT risk profile, horizon, and constraints.
2. Contradictions: surface any open contradictions that affect the advice.
3. Grounding: every client-specific claim has a citation ([F:id], [E:id], [R:id], [P:id]); remove or
   flag claims you cannot verify with the tools.
4. Restricted securities / blackout windows are respected.
Output the final, corrected answer for the advisor, followed by a short 'Compliance notes' section."""


def build(llm, tools: dict) -> FunctionAgent:
    names = ["get_client_profile", "search_client_facts", "open_contradictions", "fact_history"]
    return FunctionAgent(name=NAME, description="Final suitability and grounding review; writes the final answer.",
                         system_prompt=PROMPT, tools=[tools[n] for n in names], llm=llm, can_handoff_to=[], streaming=False)
