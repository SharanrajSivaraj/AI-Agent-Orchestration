# AI Agent Orchestration (Local, from Scratch)

A Python project that grows, one stage at a time, from a local LLM chat client into
a **multi-agent orchestration engine**: a local Qwen model proposes a task graph,
Python validates it, a registry routes each task to a specialised agent, an
execution engine runs independent tasks in parallel and dependent ones in order,
and every step is written to a structured log.

No agent framework is used. Every part (planner, validator, registry, router,
scheduler, aggregator, logger) is plain Python you can read in an afternoon. The
model runs locally through Ollama; the only third-party package is Streamlit for
the optional web UI.

> Built for learning and experimentation, not for production. See
> [section 10](#10-limitations) for what it does not do.

---

## Contents

1. [The core idea](#1-the-core-idea)
2. [The four stages](#2-the-four-stages)
3. [Agents and tools](#3-agents-and-tools)
4. [Stage 4 architecture](#4-stage-4-architecture)
5. [What happens during one request](#5-what-happens-during-one-request)
6. [Safety checks between the model and the tools](#6-safety-checks-between-the-model-and-the-tools)
7. [Quick start](#7-quick-start)
8. [Using the CLI and the web UI](#8-using-the-cli-and-the-web-ui)
9. [Project structure, tests and logs](#9-project-structure-tests-and-logs)
10. [Limitations](#10-limitations)
11. [Future work](#11-future-work)

---

## 1. The core idea

**The LLM proposes; Python decides.**

Language models are good at turning a messy request into a list of steps, and bad
at being trusted with execution. So in this project the model's only job in
orchestration is to return a JSON plan. Everything after that is deterministic
code:

| Step | Done by | Can the model's mistake get through? |
|---|---|---|
| Split the request into tasks, pick agents, set dependencies | **Qwen** (JSON plan) | This is where mistakes happen |
| Check the JSON, task IDs, dependency graph, cycles, plan size | Python (`task_planner.py`) | No: invalid plans are repaired once or rejected |
| Remove invented prices and placeholder inputs | Python (`task_planner.py`) | No: such tasks are dropped with a note |
| Map agent names to real implementations | Python (`agent_router.py` + registry) | No: unknown agents stop the run before anything executes |
| Run tools, in parallel where possible | Python (`execution_engine.py`) | No: the model never runs code or calls a tool directly |
| Write the final answer | Qwen, from the recorded results only (or a deterministic report) | Possible, so the prompt forbids facts absent from the results |

## 2. The four stages

Each stage is runnable on its own, so you can see the system grow.

| Stage | What it adds | Entry point | Core code |
|---|---|---|---|
| **1. Local LLM** | A reusable Qwen client for Ollama's HTTP API, with connection and model checks | `stages/stage1/stage1.py` | `src/llm/qwen_client.py` |
| **2. Single agent** | Qwen decides whether a calculator is needed and extracts the expression; a safe AST calculator computes it; Qwen phrases the answer | `stages/stage2/stage2.py` | `src/orchestrator/single_agent.py` |
| **3. Multiple agents** | Five agents; Qwen picks a strategy (`direct`, `single`, `parallel`, `sequential`); independent agents run concurrently; dependent agents receive upstream results | `stages/stage3/stage3.py` | `src/orchestrator/multi_agent.py` |
| **4. Orchestrator + UI** | Agent registry, validated task DAG, router, dependency-aware execution engine with time-outs and retries, result aggregator, structured JSONL logs, CLI and Streamlit UI | `stages/stage4/orchestrator.py`, `stages/stage4/ui.py` | `src/orchestrator/` (Stage 4 modules), `src/registry/`, `src/monitoring/` |

Stage 3 and Stage 4 overlap on purpose: Stage 3 keeps a simple in-code agent catalog
and executor so the jump to Stage 4's registry and engine is easy to compare.

## 3. Agents and tools

| Agent | Responsibility | Tool / data source | Needs network |
|---|---|---|---|
| `calculator` | Exact arithmetic on an expression | Restricted AST evaluator (`src/tools/calculator.py`) | No |
| `weather` | Current conditions for a city | Open-Meteo geocoding + current weather API (no key) | Yes |
| `research` | One relevant article: title, summary, URL | Wikipedia search + page summary REST APIs | Yes |
| `data_analysis` | Word count, sentence count, top 5 terms | Local Python (regex + `Counter`) | No |
| `report` | Format research (and optional analysis) into a sourced report | Upstream task results only | No |

All agents share one contract (`src/agents/base_agent.py`):

```python
class Agent(ABC):
    name: str
    description: str
    def run(self, task_input: dict) -> AgentResult: ...

@dataclass(frozen=True)
class AgentResult:
    agent_name: str
    success: bool
    output: dict
    error: str | None = None
```

Agents never raise for expected problems (bad input, city not found, HTTP error);
they return `success=False` with a readable error, so the orchestrator can report
it and carry on with independent work.

**The calculator is safe by construction.** It parses the expression with Python's
`ast` module and evaluates only numeric literals, parentheses, unary `+`/`-` and
`+ - * / // % **`. Names, calls, attributes and everything else are rejected, and
`eval` is never used. It also limits expression length (256 characters), syntax-tree
size (64 nodes), exponents (±100), literal size and result magnitude (1e100).

## 4. Stage 4 architecture

```mermaid
flowchart TD
    U[User request<br/>CLI or Streamlit] --> O[Stage4Orchestrator.run]
    O --> P[TaskPlanner<br/>Qwen proposes JSON plan]
    P --> V{Valid DAG?}
    V -- no, first time --> P
    V -- still no --> F[Rule-based travel fallback<br/>or planning_error]
    V -- yes --> S[Safety passes<br/>drop invented prices, add notes]
    S --> R[AgentRouter<br/>names resolved via AgentRegistry]
    R -- unknown agent --> RE[routing_error<br/>nothing executed]
    R --> E[ExecutionEngine<br/>waves of ready tasks, max 4 in parallel,<br/>45 s time-out, 1 retry]
    E --> A1[calculator] & A2[weather] & A3[research] & A4[data_analysis] & A5[report]
    A1 & A2 & A3 & A4 & A5 --> G[ResultAggregator<br/>validate and count records]
    G --> Q{Report produced?}
    Q -- yes --> D[Deterministic report<br/>+ sources + limitations]
    Q -- no --> L[Qwen writes the answer<br/>from records only]
    D & L --> OUT[OrchestrationResult<br/>plan, records, counts, answer, status]
    O -. every step .-> LOG[(logs/stage4.jsonl)]
```

| Component | File | Responsibility |
|---|---|---|
| `QwenClient` | `src/llm/qwen_client.py` | Ollama `/api/chat` and `/api/tags`; time-outs; clear errors |
| Prompts | `src/llm/prompts.py` | Every system prompt, in one reviewable place |
| `AgentRegistry` | `src/registry/agent_registry.py` | Register agents with description, responsibility, capabilities and tools; look up by exact name; discover by capability or keywords |
| Default registry | `src/registry/default_agents.py` | The five agents and their metadata |
| `TaskPlanner` | `src/orchestrator/task_planner.py` | Ask Qwen for a plan, validate it, repair once, apply safety passes |
| `AgentRouter` | `src/orchestrator/agent_router.py` | Resolve each task's agent through the registry; reject unknown names with suggestions |
| `ExecutionEngine` | `src/orchestrator/execution_engine.py` | Async, dependency-aware scheduling; concurrency limit; time-outs; retries; skip on failed prerequisites |
| `ResultAggregator` | `src/orchestrator/result_aggregator.py` | Check record consistency, count outcomes, build the final-answer payload |
| `Stage4Orchestrator` | `src/orchestrator/stage4_orchestrator.py` | Run the lifecycle and handle every early exit |
| Factory | `src/orchestrator/stage4_factory.py` | Wire everything with one shared client, registry and logger |
| `StructuredLogger` | `src/monitoring/structured_logger.py` | Thread-safe JSON Lines events with basic secret redaction |
| Data models | `src/orchestrator/models.py` | Frozen dataclasses passed between components |

## 5. What happens during one request

Take: *"Get the current weather in Chennai, research tourist attractions in Chennai,
analyse that article and write a short report."*

**1. Plan.** The planner sends the request and the registry's capability list to
Qwen, which replies with something like:

```json
{"tasks": [
  {"id": "weather",  "agent": "weather",       "input": {"city": "Chennai", "country_code": "IN"}, "depends_on": []},
  {"id": "research", "agent": "research",      "input": {"topic": "tourist attractions in Chennai"}, "depends_on": []},
  {"id": "analysis", "agent": "data_analysis", "input": {}, "depends_on": ["research"]},
  {"id": "report",   "agent": "report",        "input": {}, "depends_on": ["research", "analysis"]}
]}
```

**2. Validate.** IDs are unique and safe, every dependency exists, there is no cycle,
inputs are objects, there are at most 8 tasks. Placeholder strings such as
`"dependencies.research.summary"` are removed from inputs. If anything fails, the
error goes back to Qwen for **one** correction.

**3. Route.** Each agent name is looked up in the registry. An unknown name (say
`hotel_search`) stops the run with `routing_error` before any tool runs, and the
answer suggests similar registered capabilities.

**4. Execute in waves.**

| Wave | Ready tasks | Runs |
|---|---|---|
| 1 | `weather`, `research` (no prerequisites) | in parallel, each in a worker thread |
| 2 | `analysis` (needs `research`) | receives `research`'s output under `dependencies` |
| 3 | `report` (needs `research`, `analysis`) | receives both, plus any transitive ancestors |

If `research` failed, `analysis` would be marked **skipped** (not failed), while
`weather` would still complete. A task is retried once only for transient errors
(time-outs, connection problems, HTTP 429/5xx).

**5. Aggregate.** Records are checked (no duplicates, valid statuses, a successful
record must carry a successful result) and counted.

**6. Answer.** When the `report` agent succeeded, its text is returned **as is**, with
source URLs, planning notes and any failed or skipped tasks listed underneath. No
model rewrites it, so it cannot gain invented attraction names. Otherwise Qwen
writes the answer from the JSON records, with a prompt that forbids facts not in
them.

**7. Status.** One of:

| Status | Meaning |
|---|---|
| `succeeded` | Every task succeeded (or a direct answer needed no task) |
| `partial_failure` | Some tasks succeeded and some failed/skipped, or a planning note limited the answer |
| `failed` | No task succeeded |
| `planning_error` | No valid plan after the repair attempt; nothing ran |
| `routing_error` | The plan named an unregistered agent; nothing ran |
| `llm_error` | Ollama could not be reached during planning |

## 6. Safety checks between the model and the tools

| Check | Where | What it prevents |
|---|---|---|
| JSON extraction from the first object with a `tasks` list | `_find_plan_object` | Prose or code fences around the plan breaking the run |
| Task schema, ID pattern, max 8 tasks, known dependencies, cycle detection (DFS) | `_validate_plan`, `_ensure_acyclic` | Malformed or unbounded plans, deadlocks |
| One repair attempt with the exact validation error | `TaskPlanner.plan` | Failing a whole request over one formatting slip |
| Placeholder stripping (`dependencies.x`, `${x}`, `[[x]]`, `[research summary]`) | `_sanitize_input` | The model pretending a string is upstream data |
| Calculator operands must appear in the user's request | `_remove_unsupported_calculations` | Precise-looking totals built from invented prices |
| Notes when a budget or future-date weather is requested but no source exists | `_annotate_missing_trip_evidence`, `_attach_requested_weather_window` | Answers implying data the run never retrieved |
| Registry lookup by exact name | `AgentRouter.route` | Calls to agents that do not exist |
| Restricted AST calculator | `src/tools/calculator.py` | Code execution through "maths" |
| Concurrency limit, per-agent time-out, bounded retries | `ExecutionEngine` | One slow API holding up or overloading the run |
| Skip tasks whose prerequisites failed | `ExecutionEngine.execute` | Agents working on missing or failed input |
| Deterministic report rendering | `_render_report_output` | The final model pass adding unsupported facts |
| Secret redaction in logs (keys named like `token`/`password`, `Bearer ...`) | `StructuredLogger` | Credentials ending up in log files |

## 7. Quick start

**Prerequisites**

- Python **3.13** (the code uses 3.12+ f-string syntax; `pyproject.toml` pins 3.13)
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/download), running, with `qwen3:8b` (about 5 GB)
- Internet access for the weather and research agents

```bash
git clone <this repository's URL>
cd <repository folder>
uv sync                                             # Python 3.13 environment + Streamlit
ollama pull qwen3:8b

uv run python -m unittest discover -s tests -v      # 71 offline tests, no model or network
uv run streamlit run stages/stage4/ui.py --server.address 127.0.0.1
```

### Configuration

Read from environment variables (the app does not load `.env` files; export them in
your shell). `.env.example` lists them.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server (must start with `http://` or `https://`) |
| `OLLAMA_MODEL` | `qwen3:8b` | Model for planning and answers (`name` and `name:latest` are treated as equal) |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Time-out for each model request |

Engine limits are arguments of `create_stage4_orchestrator()`:
`max_parallel_agents=4`, `agent_timeout_seconds=45`, `max_retries_per_task=1`.
External API calls have their own 15-second time-out.

### Troubleshooting

| Message | Fix |
|---|---|
| `Could not reach Ollama at ...` | Open the Ollama app or run `ollama serve`. |
| `Model 'qwen3:8b' is not available in Ollama` | `ollama pull qwen3:8b`, or set `OLLAMA_MODEL` to a model from the list shown. |
| Weather or research tasks fail with `Could not reach the public API` | Check your internet connection; Open-Meteo or Wikipedia may be briefly unavailable (one automatic retry is made). |
| `planning_error` | The model did not return a usable plan twice. Rephrase the request more explicitly. |

## 8. Using the CLI and the web UI

### Stage 4 CLI

```bash
uv run python stages/stage4/orchestrator.py                         # interactive; :quit to exit
uv run python stages/stage4/orchestrator.py --prompt "Calculate (18473 * 926 + 7315 ** 2 - 48291) / 17"
uv run python stages/stage4/orchestrator.py --log-file /tmp/run.jsonl
```

It checks Ollama, lists the registered agents, then for each request prints the
execution ID, overall status, the validated plan, every task record (status,
attempts, tools, result or error), the counts and the final response.

### Streamlit UI

```bash
uv run streamlit run stages/stage4/ui.py --server.address 127.0.0.1    # http://127.0.0.1:8501
```

- **Sidebar:** every registered agent with its responsibility, capabilities and
  tools; the log path; a button to clear the visible conversation.
- **Chat:** type a request. A status box shows progress and the final status.
- **Execution details** (under each answer): execution ID, overall status, the
  validated plan as JSON, success/failure/skip counts, and every agent's full record.

Each message is an independent run. The visible history is **not** sent back to the
model as memory.

### Earlier stages

```bash
uv run python stages/stage1/stage1.py     # chat with Qwen
uv run python stages/stage2/stage2.py     # calculator agent chosen by Qwen
uv run python stages/stage3/stage3.py     # five agents, Stage 3 coordinator
```

Each accepts `--prompt "..."` for a single request.

### Requests to try

| Request | What it shows |
|---|---|
| `Calculate (18473 * 926 + 7315 ** 2 - 48291) / 17` | Single task; exact arithmetic from the AST calculator |
| `What is the weather in Chennai and what is the Eiffel Tower?` | Two independent tasks in one parallel wave |
| `Research solar energy, analyse the summary and write a report` | Three dependent waves and a deterministic report with its source |
| `Plan a trip to Kochi and estimate the hotel budget` | No invented prices: a planning note says no price source exists |
| `Explain what an API is` | Empty plan; Qwen answers directly |

**Capability check using all five agents:**

```text
Run a capability check using all five registered agents for Chennai, India.

1. Weather: retrieve current conditions for Chennai, India now. Do not make a future forecast.
2. Research: use Wikipedia to retrieve one source about tourist attractions in Chennai and return its title, summary, and URL.
3. Data Analysis: analyze only the successful Research Agent summary. Return its word count, sentence count, and top terms.
4. Calculator: evaluate exactly ((2000 * 2) + (800 * 2 * 2) + (500 * 2 * 2)). These are sample prices I supplied: one room at 2000 per night for 2 nights, food at 800 per person per day for 2 people for 2 days, and local transport at 500 per person per day for 2 people for 2 days.
5. Report: create a sourced report from the research result and its analysis. Keep the Weather and Calculator results as separate task results.
```

The calculation should equal **9,200**. Because Qwen writes the plan, task choice
can vary from run to run: check the validated plan and the records, not only the
final text. The report contains research and analysis; weather and calculator
results appear in their own task records.

## 9. Project structure, tests and logs

```text
ai-agent-orchestration/
├── src/
│   ├── llm/
│   │   ├── qwen_client.py          Ollama client (standard library only)
│   │   └── prompts.py              All system prompts and planner prompt builders
│   ├── agents/
│   │   ├── base_agent.py           Agent ABC + AgentResult
│   │   ├── calculator_agent.py     ┐
│   │   ├── weather_agent.py        │ the five specialised agents
│   │   ├── research_agent.py       │
│   │   ├── data_analysis_agent.py  │
│   │   └── report_agent.py         ┘
│   ├── tools/
│   │   ├── calculator.py           Restricted AST arithmetic
│   │   ├── weather.py              Open-Meteo geocoding + current conditions
│   │   ├── wikipedia_search.py     Wikipedia search, relevance ranking, summary
│   │   └── json_api.py             Bounded JSON GET helper
│   ├── registry/
│   │   ├── agent_registry.py       Registration, lookup, discovery, planner descriptions
│   │   └── default_agents.py       The five registered agents
│   ├── orchestrator/
│   │   ├── single_agent.py         Stage 2 flow
│   │   ├── multi_agent.py          Stage 3 coordinator
│   │   ├── models.py               Stage 4 data classes
│   │   ├── task_planner.py         Stage 4 planning, validation and safety passes
│   │   ├── agent_router.py         Stage 4 routing
│   │   ├── execution_engine.py     Stage 4 scheduling, time-outs, retries
│   │   ├── result_aggregator.py    Stage 4 record checks and final payload
│   │   ├── stage4_orchestrator.py  Stage 4 lifecycle
│   │   └── stage4_factory.py       Stage 4 wiring
│   └── monitoring/
│       └── structured_logger.py    JSON Lines logger with redaction
├── stages/                         Runnable entry points for stages 1-4 (CLI + Streamlit)
├── tests/                          71 offline tests (fake LLM, mocked HTTP)
├── logs/                           Run logs (ignored by Git except .gitkeep)
├── pyproject.toml, uv.lock         Python 3.13, Streamlit
├── .env.example
└── LICENSE                         MIT
```

### Tests

```bash
uv run python -m unittest discover -s tests -v
```

| Test file | Covers |
|---|---|
| `test_qwen_client.py` | Reachability and model checks, chat requests, separate system message, empty prompts, unreachable runtime, incomplete responses |
| `test_calculator_agent.py` | Precedence, bounded exponents, code-like input rejected, division by zero, complex results |
| `test_stage2_orchestrator.py` | Calculator selection, direct path for general questions, tool failures passed through honestly, invalid plans rejected before execution |
| `test_stage3_agents.py` | Each agent's inputs, aliases (Cochin/Kochin), refusal to forecast, climate-relevance check, dependency text selection, report requirements |
| `test_stage3_tools.py` | Weather geocoding and country filtering, Wikipedia search, relevance ranking and errors (mocked HTTP) |
| `test_stage3_coordinator.py` | Single, parallel and dependent execution; failure isolation and skipped dependents; unknown agents; plan repair; placeholder removal |
| `test_stage4_registry.py` | Registration rules, duplicates, unknown names, discovery, default registry |
| `test_stage4_planner.py` | Placeholder removal, invented-price removal, weather date windows, travel fallback, plan repair, direct answers |
| `test_stage4_execution_and_logging.py` | Retry of transient errors, transitive ancestor results, partial dependencies for reports, log redaction, deterministic report output |

Tests use a fake LLM and mocked HTTP, so they check orchestration logic, not model
quality or live API availability.

### Execution logs

Stage 4 appends one JSON object per event to `logs/stage4.jsonl` (change it with
`--log-file`). All events of one request share an `execution_id`:

```text
orchestrator.started → llm.request / llm.response (task_planning)
  → [planning.task_omitted | planning.fallback_used | planning.failed]
  → task.decomposition.completed → agent.selected (per task) | routing.rejected
  → agent.execution_started → tool.invocation → [agent.retry] → agent.execution_completed
  → [task.skipped] → results.aggregated
  → response.rendered_from_report | llm.request / llm.response (final_response)
  → execution.completed
```

Logs include prompts, system prompts, model replies and tool outputs. They are
ignored by Git; read them before sharing.

### Where to make changes

| To... | Start in |
|---|---|
| Change the model connection | `src/llm/qwen_client.py` |
| Change planner or answer instructions | `src/llm/prompts.py` |
| Add an agent | a new class in `src/agents/`, a tool in `src/tools/`, an `AgentDefinition` in `src/registry/default_agents.py`, and a test |
| Change plan validation or safety passes | `src/orchestrator/task_planner.py` |
| Change concurrency, time-outs or retries | `src/orchestrator/execution_engine.py` or `create_stage4_orchestrator()` arguments |
| Change the final answer or status rules | `src/orchestrator/stage4_orchestrator.py`, `result_aggregator.py` |
| Change the UI or CLI | `stages/stage4/ui.py`, `stages/stage4/orchestrator.py` |

## 10. Limitations

### Planning and the model

| # | Limitation | Why it matters |
|---|---|---|
| P1 | **Plans vary between runs.** Qwen chooses tasks, inputs and dependencies; the same request can produce different plans. | Results are not reproducible. Always inspect the validated plan. |
| P2 | **Validation checks structure, not intent.** A plan that is valid JSON but picks the wrong agent, or the wrong city, passes. | The system can do the wrong thing correctly. |
| P3 | **One repair attempt only.** After two invalid replies the run stops with `planning_error` (or the narrow travel fallback). | Smaller models or vague requests fail more often. |
| P4 | **Hand-tuned heuristics for travel requests.** The tourism research rule, weather-window detection, travel fallback and the Kochi/Cochin alias were written for the demo prompts used during development. They are English-only regexes. | Like any rule tuned on a few examples, they may not generalise and may misfire on other phrasings. |
| P5 | **Number matching for the calculator guard is literal.** Operands must appear as written in the request. `2,000` in the text is read as `2` and `000`, so a plan using `2000` is dropped; derived values (for example a total of 4 people from "2 adults and 2 children") are rejected too. | Some legitimate calculations are omitted as "unsupported". |
| P6 | **No conversation memory.** Each request is independent, in the CLI and the UI. | Follow-up questions ("and tomorrow?") lack context. |
| P7 | **The final answer can still drift.** When there is no report, Qwen writes the answer; the prompt forbids facts absent from the records, but compliance is not verified. | Read the task records, not only the answer. |
| P8 | **Prompt injection from tool output.** Wikipedia summaries are passed to the model unfiltered when it writes the final answer. | Crafted page text could steer the answer. |

### Agents and data sources

| # | Limitation | Why it matters |
|---|---|---|
| A1 | **Weather is current conditions only.** No forecast, history or climate averages; requests with dates are explicitly refused by the agent. | Trip planning for future dates cannot be answered. |
| A2 | **Geocoding takes the first match** (or the first in the given country). | Ambiguous names (Paris, Texas vs Paris, France) can resolve to the wrong place without a `country_code`. |
| A3 | **Research returns one Wikipedia summary.** No full article, no second source, no fact checking, English Wikipedia only. | Answers are as broad as one lead paragraph; detailed lists are often missing. |
| A4 | **Data analysis is basic text statistics.** Word/sentence counts and top terms with a small stop-word list. No sentiment, no entities, no numbers. | It demonstrates dependency passing more than real analysis. |
| A5 | **Report is a template.** It concatenates research summaries and analysis; it does not synthesise or compare sources. | Output is safe but plain. |
| A6 | **No prices, bookings or reviews.** There is no hotel, flight, food or transport data source. | Budgets can only use numbers the user supplies. |
| A7 | **Public APIs are external dependencies** with their own availability and rate limits; there is no caching. | Repeated runs re-fetch everything and can fail when a service is down. |

### Execution engine

| # | Limitation | Why it matters |
|---|---|---|
| E1 | **Time-outs do not kill work.** `asyncio.wait_for` stops waiting after 45 s, but the agent's worker thread keeps running until its own HTTP time-out. A retry can overlap the abandoned attempt. | Slow tools can still consume threads and network after "timing out". |
| E2 | **Waves, not a full DAG scheduler.** A task starts only when a whole wave finishes, even if its own prerequisite finished early. | Some plans take longer than necessary. |
| E3 | **Single process, in-memory.** No job queue, no persistence of runs, no resume after a crash. | Long or many concurrent runs are not supported. |
| E4 | **Retries are message-based.** Whether an error is transient is decided by matching text such as "timed out" or "HTTP 503". | New error wording may not be retried, or may be retried needlessly. |
| E5 | **Max 8 tasks per plan, 4 in parallel** (5 tasks in Stage 3). | Larger decompositions are rejected rather than split. |

### Operations and security

| # | Limitation | Why it matters |
|---|---|---|
| O1 | **No authentication or multi-user isolation.** The Streamlit app shares one orchestrator and one log file. | Run it on `127.0.0.1` only. |
| O2 | **Logs contain full prompts and outputs**, are not encrypted, and are never rotated or trimmed. Redaction only covers common credential patterns. | Personal data in requests ends up on disk; the file grows without limit. |
| O3 | **No metrics or tracing back end.** Monitoring is a JSONL file. | Latency, error rates and costs must be computed by hand. |
| O4 | **Python 3.13 only** (as pinned), and tested on macOS. | Other versions or platforms may need small changes. |
| O5 | **Tests use fakes.** 71 tests cover the logic; there is no automated test against a live model or live APIs, and no evaluation of plan quality. | Model and API behaviour can change without any test failing. |

## 11. Future work

- An evaluation set of requests with expected plans, to measure planning accuracy
  across models and prompts.
- A true DAG scheduler that starts each task as soon as its own prerequisites finish.
- Cancellable agents (async HTTP) so time-outs actually stop work.
- Multi-source research, a forecast-capable weather agent, and caching of API calls.
- Conversation memory with explicit, inspectable state.
- Log rotation and an OpenTelemetry exporter.

## License

Released under the [MIT License](LICENSE). Weather data comes from
[Open-Meteo](https://open-meteo.com/) (free for non-commercial use) and research
text from [Wikipedia](https://www.wikipedia.org/) (CC BY-SA); both remain under
their own terms.
