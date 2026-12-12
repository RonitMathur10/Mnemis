# Mnemis: Wealth Advisor

Multi-agent wealth advisor. Six LlamaIndex agents share a **3-tier MongoDB memory layer** (episodic, semantic and procedural) and are served by a FastAPI backend. Retrieval quality is measured, not asserted:

| Claim | Measured by |
|---|---|
| 6 agents, 3-tier MongoDB memory, FastAPI | `mnemis/agents/*`, `mnemis/memory/*`, `mnemis/api/main.py` |
| LLM-as-judge eval used to tune context retrieval (client-fact recall, baseline vs tuned) | `python -m evals.fact_recall --all` / `--sweep` |
| LlamaIndex + VoyageAI retrieval over 10K+ client records, recall@5 | `python -m evals.retrieval_recall --k 5` |

## Results (run 2026-11-12, Claude Sonnet 4.5, total LLM spend $12.22)

**Client-fact recall (LLM-as-judge).** 60 synthetic clients, 447 episodes. Each probe needs 4 facts, at least one of which changed over time, so a stale value counts as a miss.

| config | facts graded | recall | changed-fact recall | stale rate |
|---|---|---|---|---|
| baseline (top-3 raw transcripts, no memory tiers) | 240 | **72.5%** | 72.3% | 7.5% |
| +memory (semantic facts, current versions only, recency decay) | 240 | **92.9%** | 97.0% | 0.4% |
| tuned (+ rerank, graph expansion, profile snapshot) | 240 | 91.7% | 94.1% | 1.7% |
| Held-out test split: baseline → sweep-tuned config | 120 | **76.7% → 96.7%** | 68.5% → 94.4% | 9.2% → 1.7% |

The sweep tuned on 30 dev probes and reported on the other 30 test probes. Most of the gain comes from versioned semantic memory: stale facts drop from about 8% to under 2%. On top of that, rerank and graph expansion added nothing measurable at this scale.

**Retrieval over 11,036 client records** (500 clients × ~22 documents each, with repeated document types such as several statements and trades per client; 191 held-out LLM-paraphrased queries):

| embeddings | rerank | recall@5 | recall@1 (= MRR@1) | MRR@5 | p50 latency |
|---|---|---|---|---|---|
| voyage-finance-2 | – | 0.984 | 0.613 | 0.781 | 161 ms |
| voyage-finance-2 | rerank-2.5 | **0.995** | **0.691** | 0.828 | 338 ms |
| voyage-3.5 | – | 0.969 | 0.602 | 0.773 | 108 ms |
| voyage-3.5 | rerank-2.5 | 1.000 | 0.691 | 0.830 | 276 ms |

An easier first version of the data (2,500 clients × 3–6 records, all different topics) scored recall@5 = 1.000 even without rerank. It's kept in `data/generated/easy/` but isn't a useful benchmark. recall@1 is the more informative number here.

**Supporting checks**

| check | result |
|---|---|
| Procedural learning: planted strategies recovered | 5/5, all reached `proven` (76–86% success rates) |
| Contradiction detection (50 labeled pairs) | precision 1.00, recall 1.00 (the pairs are clear-cut) |
| Judge vs. labels (60 cases) | agreement 1.00, κ = 1.00 (labels are set by construction; review by hand) |

Every report is in `evals/reports/` and in the `eval_runs` collection.

## Stack (everything existed by Sept 2025)
| Piece | Choice |
|---|---|
| Language / API | Python 3.12, FastAPI 0.118 |
| Agents | LlamaIndex 0.14 `FunctionAgent` + `AgentWorkflow` |
| LLM | Claude Sonnet 4.5 (`claude-sonnet-4-5-20250929`, released 2025-09-29) via `llama-index-llms-anthropic`. It also runs the consistency checks by default (`CONSISTENCY_PROVIDER=fireworks` switches those to Fireworks AI `deepseek-v3`) |
| Embeddings / rerank | VoyageAI `voyage-finance-2`, `rerank-2.5` |
| Database / vectors | MongoDB Atlas Vector Search (local: `mongodb/mongodb-atlas-local:8.0`) |

> ⚠️ Anthropic has deprecated Claude Sonnet 4.5 and **retires it on 2026-11-30**. Finish every LLM step before then. Afterwards, re-running anything needs a newer model in `.env`.

Direct dependencies are pinned to their newest release on or before 2025‑09‑30. `[tool.uv] exclude-newer` applies the same cutoff to transitive dependencies.

## Architecture
```mermaid
flowchart LR
  API[FastAPI] --> ORCH
  subgraph Agents [AgentWorkflow]
    ORCH[Orchestrator] -->|tool| PA[Portfolio Analyst]
    ORCH -->|tool| FP[Financial Planner]
    ORCH -->|tool| TR[Tax & Risk]
    ORCH -->|handoff| CR[Compliance Reviewer]
  end
  CR --> MEM[Memory Agent]
  subgraph MM [MemoryManager]
    EP[(episodes<br/>decay-weighted)]
    SE[(facts + fact_relations<br/>versioned graph)]
    PR[(procedures<br/>+ executions)]
    RC[(client_records<br/>10K+ docs)]
  end
  ORCH & PA & FP & TR & CR -. recall/tools .-> MM
  MEM -. ingest .-> EP & SE
  EP -. learn .-> PR
```

### Memory tiers
- **Episodic** (`memory/episodic.py`): every interaction, analysis, tax review and market event is stored with transcript, summary, embedding, importance, emotional valence, tags, situation, actions, outcome and access counts. Retrieval is a `$vectorSearch` whose results are re-scored inside the same aggregation pipeline by `similarity × e^(-days_old/τ)`. Also supports temporal queries (`"last 3 months"`) and a full timeline.
  - **Decay note:** the default is `DECAY_MODE=half_life`, so relevance halves every 30 days (τ = 30/ln 2). `DECAY_MODE=literal` gives exactly `e^(-days/30)`, which loses about 63% per 30 days.
- **Semantic** (`memory/semantic.py`): typed facts (`client_profile`, `financial_goal`, `risk_profile`, `investment_philosophy`, `tax_situation`, `communication_preference`, `regulatory_constraints`) with confidence and auto-generated descriptions.
  - **Versioning:** a changed value archives the old version and links the new one.
  - **Knowledge graph:** `fact_relations` (belongs_to / depends_on / supports / conflicts_with / supersedes), traversed with `$graphLookup`.
  - **Contradictions:** an LLM consistency check on every write. Conflicts are stored in `contradictions` and surfaced to the Compliance agent.
- **Procedural** (`memory/procedural.py`): the learning loop runs extract → generalize → test → refine. It clusters successful episodes by situation and has the LLM turn each cluster into a trigger plus steps.
  - **Backfill:** matching past episodes that followed the steps are logged as executions.
  - **Confidence:** Beta posterior mean.
  - **Status:** candidate → testing → proven (≥15 successes, ≥70% success rate) or retired.
  - **Refinement:** repeated failures trigger an LLM rewrite. The new version keeps the old ones in `history`.
- **MemoryManager** (`memory/manager.py`): `recall(client_id, query, RecallConfig)` merges all tiers, with optional Voyage rerank and graph expansion. `ingest(...)` makes one LLM call per episode for enrichment and fact extraction, then runs versioning and consistency checks.

## Budget
Every LLM response is priced from its token usage and added to `.cache/spend.json`. This includes the agents' calls. Cached responses cost nothing. Once the total reaches `BUDGET_USD` (default **$20**), runs stop with `BudgetExceeded`.

Check spend at any time:

```bash
uv run python -m mnemis.spend
```

The default sizes are chosen to fit in about $20 at Sonnet 4.5 prices ($3 per million input tokens, $15 per million output):

| Step | LLM calls | ≈ Cost |
|---|---|---|
| Fact-recall transcripts (60 clients) + 200 retrieval queries | ~80 | $3 |
| `fact_recall --prepare` (~400 episodes, no consistency checks) | ~400 | $6 |
| `fact_recall --all` (3 configs × 60 probes, answer + judge) | ~360 | $5 |
| `fact_recall --sweep` (≤5 dev runs × 30 probes, then 2 test runs) | ~420 | $4 |
| Contradiction check, judge calibration, a few `/chat` calls | ~130 | $2 |

Free steps: client/record generation, strategy loading (uses the generator's labels), unit tests, Voyage embeddings (pennies).

## Setup
1. Install dependencies:

```bash
uv sync
```

2. Create your env file, then set ANTHROPIC_API_KEY and VOYAGE_API_KEY:

```bash
cp .env.example .env
```

3. Start MongoDB (the first run downloads the image, about 1 GB):

```bash
docker compose up -d
```

4. Create the collections and vector indexes:

```bash
uv run python -m mnemis.db
```

5. Run the tests (no API calls; the Mongo tests run only when MongoDB is up):

```bash
uv run pytest
```

## Run order
Free: generate 2,500 clients, about 11K records, the strategy episodes and the contradiction pairs, then load clients.

```bash
uv run python -m data.gen.clients && uv run python -m data.gen.records --limit-clients 500 --min 18 --max 26 --repeat-topics && uv run python -m data.gen.strategies && uv run python -m data.gen.contradictions && uv run python -m data.gen.load clients
```

**Metric: recall@5 over 10K+ records**

1. Generate 200 held-out queries (about 20 LLM calls, ~$0.50):

```bash
uv run python -m data.gen.queries
```

2. Embed and index the records (Voyage only):

```bash
uv run python -m mnemis.retrieval.index
```

3. Run the eval:

```bash
uv run python -m evals.retrieval_recall --k 5
```

**Metric: client-fact recall (LLM-as-judge)**

1. Generate 60 client timelines (about $2.50):

```bash
uv run python -m data.gen.episodes
```

2. Smoke test first: ingest 3 clients and grade 3 probes (about $0.30):

```bash
uv run python -m evals.fact_recall --prepare --limit 3
```

```bash
uv run python -m evals.fact_recall --config baseline --config tuned --limit 3
```

3. The full run. Prepare skips already-ingested episodes:

```bash
uv run python -m evals.fact_recall --prepare
```

```bash
uv run python -m evals.fact_recall --all
```

```bash
uv run python -m evals.fact_recall --sweep
```

Recall is the share of gold facts the answer uses with the **current** value. A stale value presented as current counts as a miss. Each probe needs 4 facts, at least one of which changed over time. 60 probes give 240 graded facts; the sweep tunes on 30 dev probes and reports on the other 30 test probes (120 facts, roughly ±5 points of error at 90%).

Optional flags, each costing more:
- `--judge-context` adds a hallucination-rate column (judge input grows about 2.5×).
- `--with-consistency` on `--prepare` also runs relation and contradiction checks during ingest.
- `--mode full` runs the 6-agent workflow per probe instead of one answer call (several times the cost).

**Supporting checks**

1. Contradiction precision and recall (50 calls):

```bash
uv run python -m evals.contradiction_check
```

2. Judge vs. human labels (60 calls). Review `evals/fixtures/judge_calibration.jsonl` by hand first:

```bash
uv run python -m evals.judge_agreement
```

3. Load the strategy episodes (free), then check procedural learning (about 5 calls):

```bash
uv run python -m data.gen.load strategies
```

```bash
uv run python -m evals.procedural_check
```

Reports are written to `evals/reports/*.md` and the `eval_runs` collection. LLM outputs are cached in `.cache/llm`, so re-running an unchanged step is free.

## API
Start the server, then use `/docs` in the browser:

```bash
uv run uvicorn mnemis.api.main:app --reload
```

| Area | Endpoints |
|---|---|
| Chat | `POST /clients/{id}/chat` |
| Episodic | `POST /clients/{id}/events`, `GET /clients/{id}/timeline`, `GET /clients/{id}/events?since=3m`, `POST /episodes/{id}/outcome` |
| Semantic | `GET /clients/{id}/facts`, `GET /facts/{id}/history`, `GET /facts/{id}/related`, `GET /clients/{id}/contradictions` |
| Procedural | `GET /procedures`, `POST /procedures/learn`, `GET /procedures/suggest`, `POST /procedures/{id}/executions` |
| Retrieval and evals | `POST /retrieve`, `POST /eval/run`, `GET /eval/runs` |
