"""Orchestrator + AdvisorService: wires the 6 agents around the shared 3-tier memory.

Flow per turn:
  MemoryManager.recall  ->  AgentWorkflow[Orchestrator --handoff--> ComplianceReviewer]
      Orchestrator consults PortfolioAnalyst / FinancialPlanner / TaxRiskAdvisor (agents-as-tools)
  -> MemoryAgent writes the turn back to memory (episode + versioned facts + contradictions)
"""
from __future__ import annotations

from datetime import UTC, datetime

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent

from mnemis.agents import compliance, memory_agent, planner, portfolio, tax_risk
from mnemis.agents.tools import client_tools, extract_citations
from mnemis.llm import get_llm, llm_text
from mnemis.memory.manager import MemoryManager
from mnemis.memory.types import RecallConfig
from mnemis.spend import check_budget

NAME = "Orchestrator"
PROMPT = """You are the lead wealth advisor (Orchestrator). Today is {today}.
You get the advisor's request plus recalled client memory. Decide which specialists to consult
(consult_portfolio_analyst, consult_financial_planner, consult_tax_risk_advisor) -- only the ones needed --
then write a complete, personalized draft that uses the client's CURRENT facts (prefer the most recent
when facts changed), relevant past events, and any proven procedure that fits.
Cite client-specific claims with IDs ([F:id], [E:id], [P:id], [R:id]).
Finally, put your full draft in your message and hand off to ComplianceReviewer."""

ADVISOR_SYSTEM = """You are a wealth advisor answering a colleague's question about a specific client.
Use the client memory provided. When facts changed over time, use the most recent value.
Be specific: mention the client details that matter for this question. Cite IDs like [F:id] / [E:id].
Be concise: at most ~200 words, bullet points."""


def direct_answer(question: str, context: str, today: str | None = None, max_tokens: int = 500) -> str:
    """Single-call answer from recalled context (used by the fact-recall eval to isolate retrieval quality)."""
    today = today or f"{datetime.now(UTC):%Y-%m-%d}"
    prompt = f"Today is {today}.\n\nCLIENT MEMORY:\n{context}\n\nQUESTION: {question}"
    return llm_text(prompt, system=ADVISOR_SYSTEM, max_tokens=max_tokens)


class AdvisorService:
    def __init__(self, mm: MemoryManager | None = None, model: str | None = None):
        self.mm = mm or MemoryManager()
        self.llm = get_llm(model, max_tokens=4096)

    def _specialists(self, tools: dict) -> dict[str, FunctionAgent]:
        return {"portfolio": portfolio.build(self.llm, tools), "planner": planner.build(self.llm, tools),
                "tax_risk": tax_risk.build(self.llm, tools)}

    def _orchestrator(self, tools: dict, specialists: dict[str, FunctionAgent]) -> FunctionAgent:
        async def _ask(agent: FunctionAgent, question: str) -> str:
            return str((await agent.run(user_msg=question)).response.content)

        async def consult_portfolio_analyst(question: str) -> str:
            """Ask the Portfolio Analyst about holdings, allocation drift and rebalancing."""
            return await _ask(specialists["portfolio"], question)

        async def consult_financial_planner(question: str) -> str:
            """Ask the Financial Planner about goals and projections (retirement, college, home, legacy)."""
            return await _ask(specialists["planner"], question)

        async def consult_tax_risk_advisor(question: str) -> str:
            """Ask the Tax & Risk advisor about risk fit, taxes and regulatory constraints."""
            return await _ask(specialists["tax_risk"], question)

        return FunctionAgent(
            name=NAME, description="Routes requests, consults specialists, drafts the answer.",
            system_prompt=PROMPT.format(today=f"{datetime.now(UTC):%Y-%m-%d}"), llm=self.llm,
            tools=[consult_portfolio_analyst, consult_financial_planner, consult_tax_risk_advisor,
                   tools["search_client_facts"], tools["search_past_events"], tools["suggest_procedures"]],
            can_handoff_to=[compliance.NAME], streaming=False)

    async def chat(self, client_id: str, message: str, recall_cfg: RecallConfig | None = None,
                   write_memory: bool = True) -> dict:
        check_budget()
        tools = client_tools(self.mm, client_id)
        ctx = self.mm.recall(client_id, message, recall_cfg or RecallConfig(use_records=True))
        orchestrator = self._orchestrator(tools, self._specialists(tools))
        reviewer = compliance.build(self.llm, tools)
        wf = AgentWorkflow(agents=[orchestrator, reviewer], root_agent=NAME, timeout=600)
        user_msg = f"Client: {client_id}\n\nRECALLED MEMORY:\n{ctx.render()}\n\nREQUEST: {message}"
        out = await wf.run(user_msg=user_msg)
        answer = str(out.response.content)
        if out.current_agent_name != compliance.NAME:  # orchestrator answered without handing off
            review = await reviewer.run(user_msg=f"Client: {client_id}\nREQUEST: {message}\n\nDRAFT:\n{answer}")
            answer = str(review.response.content)
        result = {"client_id": client_id, "answer": answer, "citations": extract_citations(answer),
                  "recalled": {"facts": len(ctx.facts), "events": len(ctx.events),
                               "procedures": [p["id"] for p in ctx.procedures], "records": len(ctx.records)}}
        if write_memory:
            mem = memory_agent.build(self.llm, self.mm, client_id)
            transcript = f"ADVISOR REQUEST: {message}\n\nMNEMIS ANSWER: {answer}"
            result["memory"] = str((await mem.run(user_msg=transcript)).response.content)
        return result
