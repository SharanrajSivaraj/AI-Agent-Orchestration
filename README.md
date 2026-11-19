# AI Agent Orchestration System

An incremental, locally hosted Python project for learning how language models, tools, specialized agents, and an orchestration engine fit together. All four stages are implemented. Stage 4 adds a registry-backed orchestrator, dependency-aware execution, structured logs, and an optional Streamlit web interface.

## A. Project Introduction

### Objective and problem

A plain chatbot produces text, but it does not by itself discover capabilities, select tools, coordinate agents, track execution, or combine the results of separate tasks. This project will grow from a local Qwen connection into a custom orchestration system that can route requests to the right specialized agents and explain what happened.

Agent orchestration is useful when a request requires capabilities with different responsibilities, or when work must happen in parallel or in a defined sequence. The intended final system will make those decisions visible and testable instead of hiding all behavior in a single prompt.

### Expected final capabilities

- A replaceable local LLM client for Qwen.
- Independent agents with dedicated tools and structured outputs.
- Agent registration, capability discovery, planning, and routing.
- Sequential and concurrent execution with dependency-aware error handling.
- Result aggregation, useful execution logs, deterministic tests, and a local browser UI.

## B. System Architecture

### Planned architecture

```mermaid
flowchart TD
    User[User request] --> CLI[Stage command line]
    CLI --> LLM[Reusable local LLM client]
    LLM --> Planner[Task planner]
    Planner --> Registry[Agent registry]
    Registry --> Router[Agent router]
    Router --> Engine[Execution engine]
    Engine --> Agents[Selected specialized agents]
    Agents --> Tools[Restricted tools and APIs]
    Agents --> Results[Structured results]
    Results --> Aggregator[Result aggregator]
    Aggregator --> LLM
    LLM --> Final[Final user response]
```

### Stage 1 architecture in place

```mermaid
sequenceDiagram
    actor User
    participant CLI as stages/stage1/stage1.py
    participant Client as QwenClient
    participant Ollama as Local Ollama HTTP API
    User->>CLI: prompt
    CLI->>Client: check_connection()
    Client->>Ollama: GET /api/tags
    Ollama-->>Client: local model names
    CLI->>Client: generate(prompt)
    Client->>Ollama: POST /api/chat (stream=false)
    Ollama-->>Client: JSON assistant message
    Client-->>CLI: response text
    CLI-->>User: display response
```

The `QwenClient` is the LLM boundary: stage scripts use a small Python interface rather than constructing HTTP requests themselves. The later registry, planner, router, execution engine, and aggregator will be added in their matching `src/` packages rather than placed into one large script.

### Stage 2 architecture in place

```mermaid
flowchart LR
    User[User request] --> Planner[Qwen structured selection]
    Planner -->|arithmetic needed| Agent[Calculator Agent]
    Planner -->|general request| Direct[Qwen direct answer]
    Agent --> Tool[Restricted arithmetic tool]
    Tool --> Result[Structured agent result]
    Result --> Final[Qwen grounded response]
    Direct --> FinalUser[User response]
    Final --> FinalUser
```

Qwen decides whether the calculator is needed by returning a small JSON plan. The orchestrator validates that plan before invoking the agent. A successful or failed calculator result is then passed back to Qwen, whose final answer is constrained to the actual result. General requests skip the agent. Stage 2 uses synchronous execution because it has one local tool and no independent I/O to run concurrently.

### Stage 3 architecture in place

```mermaid
flowchart TD
    User[User request] --> Planner[Qwen structured multi-agent plan]
    Planner --> Validate[Validate task IDs, agents, strategy, dependencies]
    Validate -->|single| One[One selected agent]
    Validate -->|parallel| Ready[Ready independent agents]
    Validate -->|sequential| Ordered[Dependency order]
    Ready --> Tools[Weather / Wikipedia / local tools]
    Ordered --> Tools
    One --> Tools
    Tools --> Results[Structured AgentResult values]
    Results -->|dependencies| Ordered
    Results --> Final[Qwen final response]
    Final --> User
```

The Stage 3 coordinator has a small catalog of five agents. It validates a Qwen-generated plan, runs only its selected agents, and uses `asyncio.to_thread` to run blocking API tools concurrently when tasks are independent. For sequential work it waits for each dependency to succeed, passes the structured result to the next agent, and skips dependents after a failure.

## C. Development Environment

### Mac environment inspected for Stage 1

- Operating system: macOS (Apple Silicon, inferred from the installed Python and uv runtime paths).
- Python available: Python 3.15.2 system installation and Python 3.13.18 managed by uv. The project pins its supported minor series to Python 3.13 for a stable dependency baseline.
- `uv`: installed, version 0.13.7.
- Ollama CLI: installed, client version 0.40.16.
- Local Ollama model metadata: `qwen3:8b` (Qwen3, 8B, Apache-2.0) and `nomic-embed-text:latest` are present under the user's Ollama model store. The project does not copy, modify, or download model weights.
- Runtime state: the initial sandboxed inspection could not reach the Ollama API, but subsequent live checks and the user's own terminal run confirmed that Ollama is running and `qwen3:8b` responds at `http://localhost:11434`.

### Environment and dependencies

Stage 1 uses Python's standard library only: `urllib` for HTTP, `json` for the API payload, `dataclasses` for immutable settings, and `unittest` with mocks for offline tests. No LangChain, LangGraph, or external API credentials are required. `uv` manages the project's virtual environment; use the commands below from this directory:

```bash
uv venv --python 3.13
uv run python --version
```

The project has one third-party runtime dependency: Streamlit, used only by the Stage 4 browser UI. The agent runtime and tests otherwise use the Python standard library. `uv sync` installs the declared dependency into `.venv`; no global Python packages are changed.

### Configuration

Copy `.env.example` to `.env` only if you want to change the defaults. The application reads `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `OLLAMA_TIMEOUT_SECONDS` directly from the process environment; it does not automatically parse `.env`, so shell exports or a future explicit dotenv dependency are needed for custom values. Defaults target the installed `qwen3:8b` through Ollama on `localhost:11434`. No authentication is expected for the local Ollama endpoint.

## D. Stage-by-Stage Development

### Stage 1: Local LLM integration

#### Objective and functionality

Create a standalone LLM client for the local Qwen runtime. The stage checks that Ollama responds and advertises the configured model, then accepts multiple interactive prompts or a single `--prompt` and displays the generated answer. Connection failures, invalid prompts, malformed responses, and timeouts are reported as understandable errors.

#### Architecture and data flow

The command line builds a `QwenClient`, calls `check_connection()`, then calls `generate(prompt)` for each question. The client sends JSON over HTTP to the local Ollama API. `generate` sends a user message to `/api/chat` with `stream` disabled and returns the assistant message text. This separates inference transport from the script, allowing the LLM backend to be replaced later.

#### Files and folder structure

```text
ai-agent-orchestration/
├── .env.example
├── .gitignore
├── README.md
├── pyproject.toml
├── logs/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   └── __init__.py
│   ├── llm/
│   │   ├── __init__.py
│   │   └── qwen_client.py
│   ├── tools/
│   │   └── __init__.py
│   ├── registry/
│   │   └── __init__.py
│   ├── orchestrator/
│   │   └── __init__.py
│   └── monitoring/
│       └── __init__.py
├── stages/
│   ├── stage1/
│   │   └── stage1.py
│   ├── stage2/
│   │   └── __init__.py
│   ├── stage3/
│   │   └── __init__.py
│   └── stage4/
│       └── __init__.py
└── tests/
    └── test_qwen_client.py
```

The empty stage folders are reserved for later approved work. `qwen_client.py` defines configuration, typed client errors, model reachability checks, JSON request/response handling, and a reusable generation method. `stage1.py` is the independent command line and supports both interactive and one-shot use. `test_qwen_client.py` substitutes fake HTTP responses so basic behavior can be checked without loading a model.

#### Important Python syntax and decisions

- `@dataclass(frozen=True)` defines a small configuration object whose values cannot accidentally change during a run.
- `raise ... from exc` preserves the lower-level cause while presenting a clearer project-level error.
- `with urlopen(...) as response` closes the HTTP response reliably, including when JSON parsing fails.
- `timeout=...` bounds each wait for the local runtime.
- The script's `main()` returns an exit code, and `raise SystemExit(main())` exposes failures to the shell in the normal way.
- The interactive loop reuses one client for multiple prompts. It does not maintain chat history; each prompt is an independent request in this stage.
- HTTP requests are constructed directly with Python's standard library to teach the underlying integration and avoid unnecessary packages.

#### API and external resources

- **Ollama local API** — official API reference: [Ollama API documentation](https://docs.ollama.com/api). The project uses `GET /api/tags` to list local models and `POST /api/chat` to send `{model, messages}` with `stream: false`. The integration is in `src/llm/qwen_client.py`, specifically `QwenClient.check_connection`, `QwenClient.generate`, and `_request`. It sends the selected model name and user prompt and receives JSON containing model names or an assistant message. A local server does not require an API key; the endpoint must be reachable and the selected model must already exist. Requests have a configurable timeout. There are no external API calls.
- **Python standard library** — [urllib.request](https://docs.python.org/3/library/urllib.request.html), [dataclasses](https://docs.python.org/3/library/dataclasses.html), and [unittest.mock](https://docs.python.org/3/library/unittest.mock.html). Used for HTTP transport, configuration, and deterministic test doubles. No source code has been copied from external examples; the API shape follows the official Ollama documentation.

#### Technology and framework decisions

- **Qwen3 8B** is selected because its local Ollama model metadata was found on this Mac; using the existing model avoids a second download.
- **Ollama** is the communication path because its installed CLI and local model store are present. Ollama runs the model and exposes a simple local HTTP interface; this project owns its client boundary.
- **Python 3.13 with uv** provides a project-specific environment without changing global Python packages.
- **No LangChain or LangGraph in Stage 1.** There is only one model request path, so a custom client is easier to inspect and teaches the API boundary directly. Framework choices can be revisited if later stages demonstrate a concrete need.
- **Synchronous HTTP** is appropriate for this initial command-line loop. Async execution will be considered when independent agents need real concurrent I/O.

#### Dependencies, commands, and expected output

No third-party Python packages are introduced. From the project folder:

```bash
uv venv --python 3.13
uv run python -m unittest discover -s tests -v
uv run python stages/stage1/stage1.py
uv run python stages/stage1/stage1.py --prompt "Explain what an AI agent is in two sentences."
```

When Ollama is running and the configured model is available, the script first prints `Connected to Ollama. Available models: ...`, then prints `You:` and `Qwen:` prompts in interactive mode. The one-shot mode prints a `Qwen:` answer and exits. If the runtime is down, it exits with status 1 and explains that Ollama needs to be started.

#### Tests and actual results

Automated tests cover model reachability, successful response parsing, repeated prompts, missing models, unreachable runtime handling, empty prompts, and incomplete response handling. These tests use mocked HTTP results and do not depend on network access or model output.

The deterministic test suite was executed with Python 3.13.18: **6 tests passed**. The Stage 1 help command ran successfully. A one-shot script call connected to `qwen3:8b` and returned `Stage 1 live check passed.` The user then independently ran all six tests successfully and used the interactive script for several prompts; Qwen responded, and `Ctrl-C` exited the prompt loop cleanly. The initial sandboxed attempt could not access `localhost:11434`; rerunning the checks with local service access allowed verified actual inference.

#### Problems, investigation, and solution

1. **uv could not create its default cache temporary file during initial inspection.** The cache directory was outside the writable workspace. Environment inspection succeeded after directing the read-only Python discovery command to `/private/tmp/uv-cache`; no global environment was changed.
2. **The Ollama API could not be contacted in the initial sandboxed run.** The CLI is installed and model metadata is present, but that execution environment denied access to `localhost:11434`. The client reports this as `LLMUnavailableError`. Re-running the script with access to the local service succeeded, confirming the model responds.

#### Changes to earlier code, limitations, and status

This was the first stage, so there was no earlier project code to change. Current limitations: prompts are stateless; there is no streaming, conversation history, retry logic, or runtime launch management. Stage status: offline tests and live Qwen inference passed, and the user approved Stage 1 before Stage 2 began.

### Stage 2: Single AI agent integration

#### Objective and agent selection

Stage 2 introduces one independent agent and demonstrates the LLM deciding when to use it. The **Calculator Agent** was selected because it needs no credentials or network service, returns exact and easily checked results, and gives us a practical opportunity to restrict model-generated tool input safely. A weather or research agent would add external-service reliability and credentials before the core agent/tool flow has been learned.

#### Architecture and data flow

1. `stage2.py` initializes the shared `QwenClient`, verifies Ollama is reachable, and accepts a natural-language request.
2. `SingleAgentOrchestrator` sends Qwen the planner system instructions and user request. It asks for JSON containing `requires_calculator` and `expression`.
3. The orchestrator validates the JSON before invoking anything. A general request goes directly to Qwen; an arithmetic request is sent to `CalculatorAgent`.
4. `CalculatorAgent` passes the expression to the restricted `calculate` tool and returns an `AgentResult` with either a numeric output or a clear error.
5. The orchestrator sends that structured result and the original request back to Qwen. The final-response instructions tell Qwen to use only that result and to explain a tool failure without inventing a value.

The system prompt is sent as a distinct Ollama `system` message; the user's request is sent as a `user` message. The planner's JSON is parsed before execution. If Qwen replies in natural language instead of JSON for an apparently general question, the orchestrator asks it for a direct answer. If the request appears arithmetic and planning JSON is missing or invalid, it fails closed and does not invent an answer or execute an unvalidated expression.

#### Exact code call path when Stage 2 runs

Running `python stages/stage2/stage2.py` starts at the bottom of `stages/stage2/stage2.py`, where the `if __name__ == "__main__"` block calls `main()`. Here is the full call chain for an arithmetic prompt:

```mermaid
sequenceDiagram
    actor User
    participant Script as stages/stage2/stage2.py
    participant Client as src/llm/qwen_client.py
    participant Flow as src/orchestrator/single_agent.py
    participant Agent as src/agents/calculator_agent.py
    participant Tool as src/tools/calculator.py
    participant Ollama
    User->>Script: enter arithmetic request
    Script->>Script: main() creates QwenClient and CalculatorAgent
    Script->>Client: check_connection()
    Client->>Ollama: GET /api/tags
    Ollama-->>Client: available model list
    Script->>Flow: handle(user_request)
    Flow->>Client: generate(request, PLANNER_SYSTEM_PROMPT)
    Client->>Ollama: POST /api/chat (system + user messages)
    Ollama-->>Client: JSON plan text
    Flow->>Flow: _find_plan_object() and _plan() validate JSON
    Flow->>Agent: run({"expression": ...})
    Agent->>Tool: calculate(expression)
    Tool-->>Agent: numeric result or CalculatorInputError
    Agent-->>Flow: AgentResult(success, output, error)
    Flow->>Client: generate(synthesis_prompt, FINAL_ANSWER_SYSTEM_PROMPT)
    Client->>Ollama: POST /api/chat with structured tool result
    Ollama-->>Client: final answer text
    Flow-->>Script: Stage2Result
    Script-->>User: selected agent, tool result, final answer
```

In more detail:

1. **Python loads the script.** The path setup in `stage2.py` puts the project root on `sys.path`; the imports then load `CalculatorAgent`, `QwenClient`, and `SingleAgentOrchestrator`. Importing defines classes and functions but does not yet call the model.
2. **`main()` starts the run.** `argparse` reads `--prompt` if present. `QwenClient()` calls `QwenConfig.from_environment()` to choose the local URL, model, and timeout. `client.check_connection()` calls `_request("GET", "/api/tags")` to confirm Ollama is reachable and that the configured Qwen model is listed.
3. **The script builds the components.** `CalculatorAgent()` describes the specialized responsibility. `SingleAgentOrchestrator(llm, calculator)` stores the shared LLM client and agent. For a one-shot request, `main()` calls `_handle_one`; interactive mode calls `_handle_one` for each non-empty user entry.
4. **`_handle_one()` starts orchestration.** It calls `orchestrator.handle(user_request)`. This is the boundary where the command-line layer hands off task logic; the CLI does not decide which agent to use.
5. **`handle()` plans first.** It calls its private `_plan()`, which calls `llm.generate(user_request, system_prompt=PLANNER_SYSTEM_PROMPT)`. `QwenClient.generate()` builds a chat payload with separate system and user messages, then delegates HTTP work to `_request("POST", "/api/chat", request_body)`. `_request()` encodes JSON, applies the timeout, parses JSON, and translates network or response failures into `LLMError` subclasses.
6. **The model's plan is checked.** `_find_plan_object()` scans the response for a JSON object containing `requires_calculator`. `_plan()` verifies that this field is a boolean and that a selected calculator has a non-empty expression. Invalid plans cannot invoke the tool. For a general request with a non-JSON response, the flow uses the direct-answer path; likely arithmetic requests fail closed instead.
7. **The selected agent calls its tool.** For `requires_calculator: true`, `handle()` calls `self.calculator.run({"expression": expression})`. `CalculatorAgent.run()` calls `calculate(expression)` and catches `CalculatorInputError`. It returns an `AgentResult` either way, so normal user input errors do not crash the CLI.
8. **The calculator evaluates only approved syntax.** `calculate()` calls `ast.parse(..., mode="eval")`, checks expression and tree size, and passes the parsed expression node to `_evaluate_node()`. `_evaluate_node()` recursively handles numeric constants and the allow-listed arithmetic operators. It rejects other AST node types instead of running Python code.
9. **The result goes back through Qwen.** `handle()` serializes the `AgentResult` with `json.dumps()` and constructs a synthesis prompt containing the original request and the actual tool output or error. It calls `llm.generate(..., system_prompt=FINAL_ANSWER_SYSTEM_PROMPT)`. The final prompt tells Qwen to use only the agent's result.
10. **The CLI displays the outcome.** `handle()` returns a `Stage2Result`. `_handle_one()` prints either the selected calculator and tool result/error or that no agent was selected, then prints Qwen's final response. In interactive mode, `main()` returns to `input()` for the next request.

For a general question, step 6 validates `requires_calculator: false`; `handle()` skips `CalculatorAgent.run()` and calls `QwenClient.generate()` with `DIRECT_ANSWER_SYSTEM_PROMPT`. Thus the agent is not needlessly executed.

#### Purpose of each Stage 2 code file

| File | Main code elements | Why it exists and who calls it |
|---|---|---|
| `stages/stage2/stage2.py` | `main()`, `_handle_one()` | User-facing entry point. It builds the client/agent/orchestrator, handles command-line or interactive input, and prints the outcome. It does not contain the planning or math implementation. |
| `src/llm/qwen_client.py` | `QwenConfig`, `QwenClient.generate()`, `check_connection()`, `_request()` | Shared model communication. Stage 2 calls `generate()` with system instructions; it constructs Ollama messages and performs HTTP. Stage 1 keeps working because `system_prompt` is optional. |
| `src/llm/prompts.py` | Three prompt constants | Defines planner, direct-answer, and final-answer roles in one place. The orchestrator selects which instructions accompany each LLM request. |
| `src/orchestrator/single_agent.py` | `SingleAgentOrchestrator.handle()`, `_plan()`, `_find_plan_object()` | Coordinates model selection, plan validation, agent invocation, and final synthesis. It contains no HTTP details and does not implement arithmetic. |
| `src/agents/base_agent.py` | `Agent`, `AgentResult` | Establishes the common agent method and result shape. The calculator agent implements `run()`; later agents can use the same return contract. |
| `src/agents/calculator_agent.py` | `CalculatorAgent.run()` | Checks the input shape, calls the calculator tool, catches expected calculation errors, and packages success or failure as `AgentResult`. |
| `src/tools/calculator.py` | `calculate()`, `_evaluate_node()` | Safely evaluates a restricted arithmetic expression. It is called only by the agent, keeping tool policy separate from model routing. |
| `tests/test_qwen_client.py` | mocked HTTP client tests | Checks model listing, response parsing, multiple requests, errors, and system-message placement without requiring Ollama. |
| `tests/test_calculator_agent.py` | calculator and agent tests | Checks arithmetic, limits, unsafe expression rejection, and structured failures. |
| `tests/test_stage2_orchestrator.py` | fake LLM and routing tests | Checks that the right path runs, and confirms when the calculator is or is not called. |

The main design boundary is: **the script handles the user interface; the LLM client handles model transport; the orchestrator chooses and coordinates; the agent owns a responsibility; the tool performs the restricted operation.** This lets us change one part without turning the CLI into a monolithic program.

#### Files created or changed

- `src/agents/base_agent.py` — shared abstract agent interface and structured `AgentResult`.
- `src/agents/calculator_agent.py` — calculator responsibility, input validation, tool call, and success/failure result.
- `src/tools/calculator.py` — AST-based arithmetic evaluator with an explicit operator allow-list; it never calls `eval`.
- `src/llm/prompts.py` — separate planner, direct-answer, and final-synthesis instructions.
- `src/llm/qwen_client.py` — extended `generate` to accept an optional system prompt while preserving the Stage 1 call form.
- `src/orchestrator/single_agent.py` — JSON plan validation, calculator selection, safe fallback, and final response coordination.
- `stages/stage2/stage2.py` — independently runnable Stage 2 CLI with visible agent selection and tool output.
- `tests/test_calculator_agent.py` — tool arithmetic, unsafe syntax, limits, and agent result tests.
- `tests/test_stage2_orchestrator.py` — deterministic routing, tool result, direct answer, and malformed-plan tests.
- `tests/test_qwen_client.py` — added verification that system instructions are sent as a separate message.

#### Folder structure after Stage 2

```text
ai-agent-orchestration/
├── .env.example
├── .gitignore
├── README.md
├── pyproject.toml
├── logs/.gitkeep
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py
│   │   └── calculator_agent.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── prompts.py
│   │   └── qwen_client.py
│   ├── monitoring/__init__.py
│   ├── orchestrator/
│   │   ├── __init__.py
│   │   └── single_agent.py
│   ├── registry/__init__.py
│   └── tools/
│       ├── __init__.py
│       └── calculator.py
├── stages/
│   ├── stage1/stage1.py
│   ├── stage2/
│   │   ├── __init__.py
│   │   └── stage2.py
│   ├── stage3/__init__.py
│   └── stage4/__init__.py
└── tests/
    ├── test_calculator_agent.py
    ├── test_qwen_client.py
    └── test_stage2_orchestrator.py
```

#### Important implementation details

- The base `Agent` class defines a consistent `run(task_input)` interface. `AgentResult` stores the agent name, success flag, output mapping, and optional error so later agents can share a common return shape.
- Each Stage 3 specialization sets its own `name`, `description`, and `instructions`. `build_default_agents()` exposes those descriptions and instructions to the planner so Qwen can distinguish capabilities before selecting tasks; the deterministic agent code still enforces input and output rules.
- The calculator parses input with Python's `ast` module and recursively visits only numeric constants, parentheses, unary signs, and `+`, `-`, `*`, `/`, `//`, `%`, and `**`. Names, function calls, attributes, and other syntax are rejected. Expression length, AST size, exponent, literal size, and result magnitude are bounded. Complex results and division by zero produce structured errors.
- Planner JSON is validated before use. Markdown code fences and surrounding model text are tolerated by locating a JSON object with the required `requires_calculator` field. No arbitrary LLM-generated code is evaluated.
- `TextGenerator` is a Python `Protocol`, which allows the orchestrator to use either `QwenClient` or a deterministic fake in tests without installing a testing framework.
- The system uses ordinary functions rather than `async` because Stage 2 performs one local calculation. Parallelism becomes useful only when later stages add independent I/O tasks.

#### Dependencies and external resources

No third-party Python packages were introduced. Stage 2 uses the Python standard library's [ast](https://docs.python.org/3/library/ast.html), [operator](https://docs.python.org/3/library/operator.html), [json](https://docs.python.org/3/library/json.html), [re](https://docs.python.org/3/library/re.html), `dataclasses`, and `typing`. The AST is used to inspect a restricted expression tree; the operator module provides direct arithmetic functions. There are no credentials and no new external APIs. Ollama remains the local model interface documented under Stage 1.

#### Commands and expected output

From the project root, with Ollama running and `qwen3:8b` available:

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python stages/stage2/stage2.py
python stages/stage2/stage2.py --prompt "What is 23 times 47?"
python stages/stage2/stage2.py --prompt "Explain in one sentence what an AI agent is."
```

For arithmetic, expect `Selected agent: calculator`, a structured tool result such as `{'expression': '23 * 47', 'value': 1081}`, and a Qwen response based on that value. For a general question, expect `Selected agents: none (Qwen will answer directly)` and a direct Qwen response. In interactive mode, type `:quit` or press `Ctrl-C` to exit.

#### Tests performed and actual results

The complete offline suite now has **19 passing tests**. It verifies safe arithmetic, rejected code-like expressions, division by zero, exponent and complex-result limits, structured agent success/failure, Qwen system-message construction, one-agent selection, no-agent selection, successful result synthesis, malformed-plan rejection, and direct-answer fallback. All model and tool behavior in unit tests is deterministic; tests do not contact Ollama or depend on model output.

Live checks against the existing local Qwen3 8B model also passed:

- `What is 23 times 47?` selected the Calculator Agent; the tool returned `1081`, and Qwen reported the result.
- `Explain in one sentence what an AI agent is.` selected no specialized agent and received a direct Qwen answer.
- `Calculate 2 / 0 and report what the calculator returns.` selected the Calculator Agent; the tool reported division by zero, and Qwen explained that exact tool error without inventing a value.
- The user ran `Calculate ((18473 * 926) + (7315 ** 2) - 48291) / 17`. Qwen selected the Calculator Agent and the tool returned `4,150,996.0`, which is correct. A preliminary expected result I gave before the user's run was incorrect; the actual tool calculation and user transcript establish the correct result.

#### Problems encountered and debugging

1. One initial test assertion expected the phrase `AI agent`, while the mocked response used `An agent`. The implementation was correct; the assertion was changed to check the intended concept, and the suite passed.
2. Qwen sometimes answered a general question in natural language instead of following the planner's JSON-only instruction. The raw response was inspected. The orchestrator now routes non-arithmetic requests to a direct-answer call if the planner response is not valid JSON. For arithmetic-looking requests, it fails closed and refuses to bypass the calculator.
3. A negative fractional power can produce a complex number in Python. The tool now rejects complex results so the structured result remains JSON-compatible.

#### Architectural decisions, changes, and limitations

The calculator was implemented with a small AST allow-list instead of `eval`, ensuring Qwen can request arithmetic but cannot cause general Python execution. No agent framework was added because the purpose of this stage is to make the selection and invocation flow visible. The LLM client gained an optional system prompt parameter; existing Stage 1 calls remain valid.

Known limits: the calculator supports arithmetic only, not variables, units, symbolic algebra, or complex numbers. The planner uses a compact JSON schema and a conservative keyword/pattern check if Qwen fails to produce it; this is not a general-purpose language planner. Prompts remain stateless. Stage 2 does not add parallel execution, a registry, retries, or persistent execution logs.

**Stage status:** implementation complete; all 19 offline tests and four live examples passed. The user approved Stage 2 before Stage 3 began.

### Stage 3: Multiple AI agents

#### Objective and agents selected

Stage 3 adds multiple reusable agents and lets Qwen select only the ones needed for a request. The catalog contains:

- **Calculator Agent** — reused from Stage 2 for exact arithmetic.
- **Weather Agent** — geocodes a city and retrieves current weather fields from Open-Meteo.
- **Research Agent** — searches Wikipedia and returns one article summary and source URL.
- **Data Analysis Agent** — computes simple word/sentence counts and frequent terms from a research summary.
- **Report Agent** — formats existing research and analysis outputs into a concise report.

Open-Meteo and Wikipedia are public services that avoid paid credentials. Data Analysis and Report are local agents that demonstrate dependencies without sending their inputs to an additional service.

#### Architecture and execution flow

1. `stages/stage3/stage3.py` loads the shared Qwen client and builds the five-agent catalog with `build_default_agents()`.
2. `MultiAgentCoordinator.handle()` asks Qwen for one JSON plan with `strategy` and a list of `tasks`. Each task has an ID, agent name, literal input object, and `depends_on` task IDs.
3. `_find_plan_object()` extracts JSON, and `_validate_plan()` checks the strategy, task shape, safe IDs, available agent names, and dependency order before any agent runs. A malformed plan gets one correction attempt. An invalid or unavailable agent is never invoked.
4. `_execute()` finds tasks whose dependencies are complete. For independent parallel tasks, it creates concurrent coroutines with `asyncio.gather()`. For a sequential plan, it runs one ready task at a time.
5. `_execute_one()` passes real serialized dependency results under `task_input["dependencies"]`, then calls the agent's synchronous `run()` method in a worker thread with `asyncio.to_thread()`. A semaphore caps concurrent agents. An agent crash becomes a structured failure, independent tasks continue, and dependent tasks are marked skipped.
6. Weather and Research agents call their tools. Data Analysis reads the successful research summary; Report reads both research and analysis outputs. Each returns the shared `AgentResult` structure.
7. `_build_final_prompt()` includes the original request, validated plan, and actual outcomes. Qwen writes the user-facing answer. The prompt directs Qwen to disclose failed tasks and not add unsupported details.

The planner supports `direct`, `single`, `parallel`, and `sequential` plans. Stage 3 uses a simple in-code dictionary as its agent catalog; discovery and routing move into the dedicated registry and router in Stage 4. A sequential plan is currently ordered one task at a time, even when some tasks in that sequence are independent. Stage 4 can improve this into a general mixed dependency scheduler.

#### Python async/await in this stage

`MultiAgentCoordinator.handle()` is declared with `async def` because it coordinates potentially slow network tools. The CLI calls it with `asyncio.run()`, which creates and closes an event loop for the current request. `_execute()` uses `asyncio.gather()` to wait for several independent `_execute_one()` coroutines together. Each coroutine uses `asyncio.to_thread(agent.run, ...)`: the API clients use ordinary blocking `urllib`, so a worker thread keeps one HTTP wait from blocking the event loop and lets another independent tool run. The `asyncio.Semaphore` limits the number of active agent calls. In sequential mode, the scheduler awaits one task before checking which dependent task can run next. No `async` code is added to Stage 1 or Stage 2 flows.

#### Files created or changed

- `src/llm/prompts.py` — adds the Stage 3 planner prompt builder and final-answer instructions while retaining the Stage 2 prompts.
- `src/tools/json_api.py` — shared bounded JSON GET helper with timeout, user agent, and HTTP/JSON error conversion.
- `src/tools/weather.py` — Open-Meteo city geocoding and current observation retrieval.
- `src/tools/wikipedia_search.py` — Wikipedia page search, summary retrieval, and location-interest query normalization.
- `src/agents/weather_agent.py` — validates city input and returns weather data as an `AgentResult`.
- `src/agents/research_agent.py` — accepts `topic` or `query`, invokes Wikipedia, and returns a sourced summary.
- `src/agents/data_analysis_agent.py` — analyzes supplied or dependency-provided source text.
- `src/agents/report_agent.py` — formats only successful research and analysis data.
- `src/agents/__init__.py`, `src/tools/__init__.py` — export the Stage 3 implementations for shared imports.
- `src/orchestrator/multi_agent.py` — available-agent catalog, plan models and validation, async dependency runner, failure handling, and result aggregation for this stage.
- `stages/stage3/stage3.py` — independent Stage 3 command line with agent list, selected strategy, start/finish logs, outputs, and final response.
- `tests/test_stage3_agents.py` — agent input/output behavior tests.
- `tests/test_stage3_coordinator.py` — deterministic tests for one agent, parallel tasks, sequential dependencies, direct requests, invalid plans, malformed-plan repair, and failure handling.
- `tests/test_stage3_tools.py` — deterministic mocked API response tests for weather and Wikipedia tools.

#### Folder structure after Stage 3

```text
ai-agent-orchestration/
├── .env.example
├── .gitignore
├── README.md
├── pyproject.toml
├── logs/.gitkeep
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py
│   │   ├── calculator_agent.py
│   │   ├── data_analysis_agent.py
│   │   ├── report_agent.py
│   │   ├── research_agent.py
│   │   └── weather_agent.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── prompts.py
│   │   └── qwen_client.py
│   ├── monitoring/
│   │   └── __init__.py
│   ├── orchestrator/
│   │   ├── __init__.py
│   │   ├── multi_agent.py
│   │   └── single_agent.py
│   ├── registry/
│   │   └── __init__.py
│   └── tools/
│       ├── __init__.py
│       ├── calculator.py
│       ├── json_api.py
│       ├── weather.py
│       └── wikipedia_search.py
├── stages/
│   ├── stage1/
│   │   └── stage1.py
│   ├── stage2/
│   │   ├── __init__.py
│   │   └── stage2.py
│   ├── stage3/
│   │   ├── __init__.py
│   │   └── stage3.py
│   └── stage4/
│       └── __init__.py
└── tests/
    ├── test_calculator_agent.py
    ├── test_qwen_client.py
    ├── test_stage2_orchestrator.py
    ├── test_stage3_agents.py
    ├── test_stage3_coordinator.py
    └── test_stage3_tools.py
```

#### API and external resource details

- **Open-Meteo Geocoding API** — [official geocoding docs](https://open-meteo.com/en/docs/geocoding-api). `fetch_current_weather()` in `src/tools/weather.py` sends a city name, language, and one-result limit to `https://geocoding-api.open-meteo.com/v1/search`; it receives location name, country, latitude, and longitude.
- **Open-Meteo Forecast API** — [official forecast docs](https://open-meteo.com/en/docs). The same function sends the coordinates, requested current fields, and `timezone=auto` to `https://api.open-meteo.com/v1/forecast`; it receives modelled current temperature, apparent temperature, humidity, precipitation, wind, weather code, time, and timezone. Non-commercial use of the public endpoints needs no API key. Forecast fields are model output and may differ from a nearby ground weather station; request timeouts and service availability limit retrieval.
- **Wikimedia REST API** — [official REST API documentation](https://www.mediawiki.org/wiki/Wikimedia_REST_API/en) and [REST API getting started guide](https://www.mediawiki.org/wiki/API:REST_API/Get_started). `search_wikipedia()` in `src/tools/wikipedia_search.py` sends a search phrase to `https://en.wikipedia.org/w/rest.php/v1/search/page` and then requests the selected title's summary from `https://en.wikipedia.org/api/rest_v1/page/summary/{title}`. Responses include article title, description, extract, and source URL. Public read access does not require credentials; the client sends a descriptive User-Agent and applies a timeout. It selects one Wikipedia result, which is useful for a demo but is not broad multi-source research. Wikipedia content can change and should be checked at its source for high-stakes use.
- **Python standard library** — [asyncio](https://docs.python.org/3/library/asyncio.html), [urllib.request](https://docs.python.org/3/library/urllib.request.html), and [concurrent.futures / threads](https://docs.python.org/3/library/asyncio-task.html#running-in-threads) provide asynchronous coordination and HTTP transport without additional packages.

No external code was copied. The endpoint shapes and parameters follow the official API documentation linked above.

#### Commands and expected output

From the project root, with Ollama and network access available:

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python stages/stage3/stage3.py
python stages/stage3/stage3.py --prompt "What is the current weather in Chennai?"
python stages/stage3/stage3.py --prompt "Find the current weather in Chennai and research interesting places in Chennai."
python stages/stage3/stage3.py --prompt "Research solar energy using Wikipedia, analyze the retrieved summary, then prepare a concise report."
```

The script first lists all available agents. Then logs show the selected agents and strategy, followed by each agent's start and finish. Results and Qwen's final answer appear after the run. For parallel weather and research, the two `started` log lines appear before either `finished` line. For the solar-energy request, the log order is Research → Data Analysis → Report.

#### Tests performed and actual results

The complete deterministic suite has **37 passing tests**. It covers all four individual Stage 3 agents, mocked weather and Wikipedia tool responses, a thread-barrier proof that independent tasks overlap, single-agent selection, a three-agent sequential dependency chain, no-agent direct answers, malformed-plan repair, unknown agent rejection, dependency placeholder cleanup, and failure propagation. The test suite does not require Ollama or make external API requests.

Live runs with the local Qwen3 8B model and real APIs verified:

- **Single agent:** Qwen chose Weather Agent for Chennai; Open-Meteo returned the temperature, apparent temperature, humidity, wind, condition, and local time.
- **Single agent:** Qwen chose Research Agent for an Eiffel Tower question; Wikipedia returned an article summary and URL.
- **Parallel:** Qwen selected Weather and Research for independent Chennai questions; both logged start before completion and both returned results.
- **Sequential:** Qwen selected Research → Data Analysis → Report for solar energy. Research returned a 113-word Wikipedia summary; analysis counted 113 words and 4 sentences; Report used those results and the source URL.
- **No specialized agent:** Qwen returned a direct answer to “Explain in one sentence what an AI agent is,” with strategy `direct` and no selected agents.
- **Calculator:** Qwen selected the reused Calculator Agent for `65 * 78`; its tool returned `5070`.

#### Problems encountered, debugging, and solutions

1. **A vague tourism query selected an unrelated Wikipedia result.** A search for “interesting places in Chennai” first returned the Chennai Express film. We checked the official search API with tourism-oriented query phrases, then added prompt guidance and normalized “interesting places in <city>” to “tourist attractions in <city>.” A live rerun returned the Wikipedia list of tourist attractions in Chennai.
2. **The local model occasionally produced malformed task JSON or pseudo dependency paths.** One plan omitted a list field and an earlier plan inserted strings like `dependencies.research_summary` into task input. The coordinator now permits one correction attempt, validates the corrected plan, strips pseudo paths from literal inputs, and passes actual successful results as structured `dependencies`. Tests confirm that a failed dependency prevents the next agent from running.
3. **A simulated agent crash printed a stack trace during an initial unit test run.** The coordinator correctly isolated the failure, but the test output was noisy. The test now captures and checks the expected error log while still verifying that independent work completes and dependents are skipped.

#### Technology decisions, changes, and limitations

- Public APIs were selected to avoid paid credentials and keep the tool layer understandable. Open-Meteo provides location coordinates and weather fields; Wikimedia provides one article summary.
- The project continues to use custom agent/coordinator code. No LangChain, LangGraph, CrewAI, AutoGen, or other orchestration framework was added.
- Existing Stage 1 and Stage 2 clients and Calculator Agent are reused. `QwenClient.generate()` already supports system prompts, so no duplicate model initialization is added.
- Stage 3 uses an in-code agent catalog. Stage 4 later moved discovery and metadata into `AgentRegistry` while reusing the same five agent implementations.
- Current limits: Wikipedia retrieval returns one article, planner output can still fail after one correction, a plan uses one overall execution strategy rather than a mixed parallel/dependent graph, and tool calls have no retry policy. The free Open-Meteo endpoints are for non-commercial use; network access is required for Weather and Research agents.

**Stage status:** implementation complete; all 37 stage-level offline tests passed, and live single, parallel, sequential, calculator, and direct-answer examples were verified. Stage 4 now reuses these agents and adds its own orchestration layer.

### Stage 4: Registry-backed orchestration engine and web interface

#### Objective and behavior

Stage 4 combines the Stage 1–3 components into one reusable orchestration service. Qwen proposes a task graph using the five registered agents; Python validates the graph, resolves each name through the registry, runs ready tasks concurrently, waits for dependencies, records every outcome, and asks Qwen to explain the results. A general question can take a direct-answer path with no specialized agent. Invalid plans get one repair attempt. Unknown agent names are rejected before tools run. A failed prerequisite causes dependent tasks to be marked skipped while independent work can continue.

The terminal entry point is `stages/stage4/orchestrator.py`. The browser entry point is `stages/stage4/ui.py`, which calls the same factory and orchestrator; the UI does not implement a second planner or execution path.

#### Exact Stage 4 call sequence

```mermaid
sequenceDiagram
    actor User
    participant Entry as Stage 4 CLI or Streamlit UI
    participant Factory as create_stage4_orchestrator()
    participant Core as Stage4Orchestrator.run()
    participant Planner as TaskPlanner.plan()
    participant Qwen as QwenClient.generate()
    participant Router as AgentRouter.route()
    participant Registry as AgentRegistry
    participant Engine as ExecutionEngine.execute()
    participant Agent as Selected Agent and Tool
    participant Aggregator as ResultAggregator
    Entry->>Factory: construct shared application
    Factory-->>Entry: orchestrator with five agents
    Entry->>Core: run(user_request)
    Core->>Planner: request a validated task graph
    Planner->>Registry: describe_for_planner()
    Planner->>Qwen: generate(JSON planning prompt)
    Qwen-->>Planner: proposed JSON plan
    Planner-->>Core: TaskPlan (or empty direct-answer plan)
    Core->>Router: route(TaskPlan)
    Router->>Registry: get(agent_name) for every task
    Registry-->>Router: AgentDefinition handles
    Router-->>Core: RoutedPlan
    Core->>Engine: execute(RoutedPlan)
    Engine->>Agent: run(input plus successful dependency results)
    Agent-->>Engine: AgentResult
    Engine-->>Core: ordered TaskExecutionRecord values
    Core->>Aggregator: aggregate(records)
    Aggregator-->>Core: counts and validated records
    alt report agent returned a report
        Core-->>Entry: report artifact plus source links and limitations
    else no report artifact
        Core->>Qwen: generate(final prompt with recorded results)
        Qwen-->>Core: final response
    end
    Core-->>Entry: OrchestrationResult; CLI/UI displays it
```

The first Python code called by a terminal run is `main()` in `stages/stage4/orchestrator.py`; it asks `create_stage4_orchestrator()` to construct the application before it accepts or runs the prompt. In the browser case, Streamlit imports and calls `main()` in `stages/stage4/ui.py`; the cached `get_orchestrator()` calls the same factory. The factory creates a `QwenClient`, five registered Stage 1–3 agents, `TaskPlanner`, `AgentRouter`, `ExecutionEngine`, `ResultAggregator`, and `StructuredLogger`. During each request, `Stage4Orchestrator.run()` calls these components in the order shown above. So the LLM is initialized first, but it is the planner component that invokes Qwen to choose the agents; the registry is consulted to describe agents before that planning call and again to verify the model's choices.

#### Stage 4 files and code responsibilities

| File | Main code and why it exists |
|---|---|
| `src/registry/agent_registry.py` | `AgentDefinition` stores a stable name, description, responsibility, capabilities, tool names, and an agent object. `AgentRegistry.register()` validates entries and prevents duplicate names; `get()` raises an actionable error for unknown names; `list_agents()` returns a stable snapshot; `discover_by_capability()` and `discover()` support exact and text-ranked discovery; `describe_for_planner()` turns registry data into prompt text. This removes agent-selection `if/elif` branches from the orchestrator. |
| `src/registry/default_agents.py` | `create_default_registry()` constructs Calculator, Weather, Research, Data Analysis, and Report agents from earlier stages, adds their metadata, and registers each one. It marks Report as able to run with partial dependencies so one failed travel-data branch does not discard successful research. This is the single inventory used by both CLI and UI. |
| `src/orchestrator/models.py` | Frozen dataclasses define the information passed across boundaries: `PlannedTask` and `TaskPlan` represent model output after validation; `RoutedTask` and `RoutedPlan` pair tasks with registered implementations; `TaskExecutionRecord` captures status, attempts, times, dependencies, tools, result, and error; `AggregatedResults` and `OrchestrationResult` are complete return values for the UI and terminal. Explicit types make each handoff inspectable. |
| `src/llm/prompts.py` | Stage 4 planner and response system prompts describe the JSON task schema, registered agent choices, evidence-grounded answers, direct answers, and safe planning/routing errors. Final wording instructions prohibit unsupported locations, climate claims, prices, and dates. Keeping prompts here prevents CLI, UI, and engine code from duplicating model instructions. |
| `src/orchestrator/task_planner.py` | `TaskPlanner.plan()` formats the agent catalog into the planning prompt, calls the shared LLM, extracts JSON (including fenced JSON), validates task IDs, inputs, dependencies, task limits, and cycles, and allows one correction request if invalid. It strips symbolic dependency placeholders because Python injects actual upstream results at execution time. `_ensure_tourism_research()` adds a focused attractions query when a trip plan omitted it. `_attach_requested_weather_window()` marks a requested week/date range so current conditions cannot be mistaken for a forecast. `_remove_unsupported_calculations()` removes expressions with unprovided prices or unresolved variables. `_annotate_missing_trip_evidence()` records missing price and forecast sources. If Qwen still returns invalid JSON for a recognizable travel request, `_build_safe_trip_fallback()` creates a bounded research/weather/report plan. |
| `src/orchestrator/agent_router.py` | `AgentRouter.route()` looks up every planned agent by exact registry name and returns a `RoutedPlan`. It rejects unknown names before execution and reports available names or similar capabilities. Routing is separate from planning so a model-generated name never becomes an arbitrary Python import or command. |
| `src/orchestrator/execution_engine.py` | `ExecutionEngine.execute()` repeatedly finds tasks whose dependencies have finished, marks children of failed tasks as skipped, and runs each ready wave with `asyncio.gather`. A semaphore caps parallel agent calls. `_run_one()` inserts successful direct and transitive dependency outputs, calls synchronous agents through `asyncio.to_thread`, enforces a timeout, validates `AgentResult`, retries likely transient failures within the configured bound, and records the final state. A registered agent such as Report can opt into partial dependencies and use the successful branches of a plan. Results return in plan order even if parallel tasks finish in another order. |
| `src/orchestrator/result_aggregator.py` | `ResultAggregator.aggregate()` checks the execution record set and counts success, failure, and skipped outcomes. `build_final_prompt()` passes the original request, planning notes, and structured outcomes to Qwen when there is no Report artifact. |
| `src/orchestrator/stage4_orchestrator.py` | `Stage4Orchestrator.run()` is the top-level coordinator. It creates an execution ID, logs the request, calls planner → router → execution engine → aggregator, and returns an `OrchestrationResult`. If Report produced a source-grounded artifact, `_render_report_output()` returns it with source links and known limitations instead of asking Qwen to add unsupported details; otherwise the orchestrator asks Qwen to compose a response. It also handles direct answers and planning/routing/model errors. `_overall_status()` reports `partial_failure` when planning notes or tool failures leave part of the request unanswered. |
| `src/agents/research_agent.py` | `ResearchAgent.run()` accepts `topic`, `query`, `search_term`, `location`, or `city`; normalizes the common Cochin alias to Kochi; and rejects a result for climate queries when the returned article contains no climate/weather evidence. |
| `src/agents/weather_agent.py` and `src/tools/weather.py` | WeatherAgent maps bare Cochin to Kochi, India, rejects future date-range tasks because the tool only fetches current conditions, and forwards optional country codes. The tool uses Open-Meteo's `countryCode` filter and confirms the returned country before requesting coordinates, preventing a same-name city in another country from silently winning. |
| `src/agents/report_agent.py` | `ReportAgent.run()` combines all successful research dependencies and any available text analysis into one report. It can produce a research-only report and ignores failed branches, so a forecast failure does not erase successful attraction research. |
| `src/tools/wikipedia_search.py` | Research queries normalize travel wording, request up to ten candidates, rank titles/descriptions against the requested place, then retrieve the selected article summary and source URL. The output still represents one article, not a complete travel guide. |
| `src/orchestrator/stage4_factory.py` | `create_stage4_orchestrator()` wires all components together and ensures one Qwen client and one registry are shared. Optional parameters let tests inject a fake model, log path, timeout, parallel limit, or retry count. |
| `src/monitoring/structured_logger.py` | `StructuredLogger.log()` writes one JSON object per line with a UTC timestamp and execution ID. A thread lock keeps concurrent writes intact. `_redact()` recursively masks common credential keys and bearer/token patterns before user prompts, model plans, tool calls, and outcomes are logged. |
| `stages/stage4/orchestrator.py` | The CLI `main()` parses `--prompt` and `--log-file`, initializes and checks Ollama, prints available agents, supports interactive requests or one-shot execution, and formats plan/task/final response information. It delegates actual coordination to the shared orchestrator. |
| `stages/stage4/ui.py` | Streamlit `main()` renders available agent descriptions, a chat input, conversation history, run status, final response, and expandable plan/results. `get_orchestrator()` caches the shared application across Streamlit reruns. `asyncio.run()` bridges the async engine into the synchronous Streamlit script. |
| `tests/test_stage4_registry.py` | Covers registration, duplicate names, name lookup, capability discovery, and default catalog population. |
| `tests/test_stage4_planner.py` | Tests cover valid JSON plans, dependency placeholder cleanup, one repair, fail-closed cycles, direct-answer plans, future-window and missing-attractions completion, unsupported number and variable filtering, and the safe trip fallback after malformed JSON. |
| `tests/test_stage4_execution_and_logging.py` | Confirms transient retry, transitive dependency handoffs, partial report execution, and secret redaction in valid JSONL events. Stage 3 coordinator tests additionally exercise single, parallel, sequential, direct, malformed, unknown-agent, and partial-failure orchestration scenarios that Stage 4 reuses. |

#### How tasks are executed and failures handled

The planner returns a directed acyclic graph: each task has an ID, registered agent name, JSON input object, and zero or more `depends_on` IDs. Validation catches duplicate/unsafe IDs, wrong field types, self-links, unknown dependency IDs, cycles, and excessive task count before execution. The router then checks all agent names. The execution engine runs independent tasks from the same ready wave concurrently; a dependent task becomes ready after each prerequisite has a record. By default every prerequisite must succeed, while Report may opt into partial dependencies and inspect successful branches. Tasks receive direct and ancestor results under `task_input["dependencies"]`. The final status is `succeeded`, `partial_failure`, or `failed`; a `partial_failure` also marks a request with planning notes that identify unsupported sub-questions.

The default runtime limits are four concurrent agents, a 45-second timeout per agent call, and one retry for likely transient connection, timeout, HTTP 429, or HTTP 5xx errors. Domain errors such as invalid arithmetic are not retried. The tool implementations themselves have shorter network request timeouts. Python cannot stop an already-running worker thread when `asyncio.wait_for` reports a timeout; the request is marked timed out, but that underlying thread may finish later. This is recorded as a limitation. The Weather Agent returns current conditions only; if a request names a future travel window, the planner attaches that window to the weather task and the agent reports that it cannot forecast it. The Report Agent may continue with other successful sources.

#### Install and run Stage 4

From the repository root:

```bash
uv sync
source .venv/bin/activate
python -m unittest discover -s tests -v
python stages/stage4/orchestrator.py
python stages/stage4/orchestrator.py --prompt "Find the current weather in Chennai and research tourist attractions in Chennai."
```

To launch the browser UI:

```bash
cd "/Users/raj/Documents/Projects/Agent Orchestrator/ai-agent-orchestration"
source .venv/bin/activate
python -m streamlit run stages/stage4/ui.py --server.address 127.0.0.1
```

Streamlit prints the local URL, normally `http://127.0.0.1:8501`, and opens a browser tab when possible. The address setting binds it to this Mac's loopback interface. Keep Ollama running with the configured `qwen3:8b` model; Weather and Research also need internet access. The UI lists each agent and its capabilities in the sidebar. Submissions run independently: displayed chat history is review context, not a multi-turn memory sent to Qwen. Expand **Execution details** to inspect the validated plan and per-agent outcomes. JSONL events are appended to `logs/stage4.jsonl`; this file is ignored by Git.

#### Five-agent capability-check prompt

Run `python orchestrator.py` from `stages/stage4/` (or submit the prompt in the Streamlit page), then paste this request:

```text
Run a capability check using all five registered agents for Chennai, India.

1. Weather: retrieve current conditions for Chennai, India now. Do not make a future forecast.
2. Research: use Wikipedia to retrieve one source about tourist attractions in Chennai and return its title, summary, and URL.
3. Data Analysis: analyze only the successful Research Agent summary. Return its word count, sentence count, and top terms. Do not analyze this instruction or invent hotel-review data.
4. Calculator: evaluate exactly ((2000 * 2) + (800 * 2 * 2) + (500 * 2 * 2)). These are sample prices I supplied, not researched market prices: one room at ₹2,000 per night for 2 nights, food at ₹800 per person per day for 2 people for 2 days, and local transport at ₹500 per person per day for 2 people for 2 days.
5. Report: create a sourced report from the research result and its analysis. Keep the Weather and Calculator results as separate task results in the execution records; do not claim the report includes data it did not receive.

Show the selected agent tasks and their outputs. Do not search for hotels, analyze reviews, recommend future dates, or estimate real market prices.
```

The expected calculator result is **₹9,200** under the sample assumptions. In the terminal, check that Weather, Research, Data Analysis, Calculator, and Report each have a task record; Data Analysis should use the retrieved article summary rather than the instruction text. In Streamlit, expand **Execution details** to inspect each task. Report's formatted artifact contains the research summary and analysis; Weather and Calculator results are listed separately because those values are not inputs to the Report Agent's template.

#### Automated test results and success rate

The complete deterministic suite was run from the project virtual environment with `python -m unittest discover -s tests -v`: **71 of 71 tests passed (100% pass rate)**. Regression tests cover alias normalization, irrelevant climate-source rejection, place-specific search ranking, omitted or invented budget inputs, future date-range handling, safe travel-plan fallback, transitive dependencies, partial reports, grounded report rendering, and Data Analysis input selection. Tests use fakes/mocks and do not require a live model or external network. This percentage describes the finite automated suite only; it does not guarantee model accuracy or external API uptime.

Live Stage 4 checks are separate from the deterministic test percentage. Earlier runs verified a large calculation, concurrent Chennai weather/research, solar Research → Data Analysis → Report, and a general direct answer. Varkala research selected Varkala Beach rather than the generic Kerala page. The latest Cochin trip run returned the Kochi tourist-attractions article, marked first-week-of-December weather as unsupported by the current-conditions tool, and omitted a budget total because no price source was available. It finished as `partial_failure`, returned a deterministic report with source links and explicit limitations, and did not add a Canada observation or invented prices. A previous Qwen plan used unresolved variables like `hotel_cost_per_day`; the planner now omits those calculator tasks. Malformed planner JSON gets one repair and, for recognizable travel requests, a limited rule-based fallback. The Streamlit server started at `127.0.0.1:8501` and returned `ok` from `/_stcore/health`. The browser page was not interactively exercised because the browser tool denied access to this local app origin.

#### Problems addressed and remaining limitations

| Issue or limitation | Handling in Stage 4 | Still pending |
|---|---|---|
| Qwen may return malformed JSON or invalid dependencies. | Validate before routing and request one correction; reject cycles and unknown task dependencies. Remove common model-written dependency placeholders such as `dependencies.research`, `${...}`, `[[RESEARCH_SUMMARY]]`, and `[research summary]`; Python injects the actual upstream result. | A second invalid response ends in a planning error; there is no schema-constrained decoding, and unrecognized placeholder styles may still need normalization. |
| Qwen may name an agent that does not exist. | The router rejects it before any agent executes and gives the available agent list. | Plans are not automatically rewritten from the capability suggestions. |
| Qwen may use the wrong input key or omit information required by an agent. | Research accepts topic, query, or location keys; reports need research but can run without text-analysis results; the registry can permit partial report dependencies. | Other agents still need their own required fields, and model plans can select an irrelevant but registered source. |
| An ambiguous city may resolve to a different country. | The common Cochin alias is normalized to Kochi, India; geocoding accepts an ISO country filter and verifies the selected result. | Other ambiguous city names require a country hint or a future user clarification step. |
| A current observation may be presented as a future forecast. | The current-weather agent rejects tasks with a requested date window; the planner attaches explicit travel windows when needed. | Forecast/climate normals and recommended travel dates are not implemented; the answer must identify this gap. |
| A model may invent lodging prices and calculate a precise-looking trip total. | Calculator tasks are removed when they use unprovided numeric operands or unresolved variables such as `hotel_cost_per_day`; final reports state when no price source is configured. | There is no lodging/transport pricing API; a budget can be calculated only after numeric prices are supplied or sourced. |
| Users may ask for hotel reviews, review sentiment, cheaper hotel areas, or current room prices. | The README and final response identify these as unsupported instead of treating a Wikipedia page or short phrase as review data. Data Analysis now prefers a successful research summary over a planner-written placeholder; explicit text analysis requires `analyze_provided_text=True`. | No hotel-search, booking, price-comparison, or review API is connected. The current Research Agent returns one Wikipedia summary and cannot compare ratings, review sentiment, or live accommodation prices. |
| One prompt may mention multiple destinations and Qwen may merge them into one unsearchable query. | Common `Cochin`/`Kochin` spellings normalize to Kochi, and focused travel search is encouraged in the acceptance prompt. | Multiple destinations in one request are not reliably split into separate research tasks; test or ask about each destination separately. |
| A tourism search can return a general tourism-industry overview instead of named attractions. | Search ranks up to ten Wikipedia results and the final report links the chosen source. | Search still returns a single article summary; Malaysia's “Tourism in Malaysia” result, for example, did not list specific attractions. A dedicated travel guide source is pending. |
| A search may return a broad parent-region page or an irrelevant article. | Wikipedia search ranks up to ten candidates; climate queries are rejected when the selected summary contains no climate evidence; missing attractions searches are added for recognized trip requests. | The research tool still returns one selected article per query; the Kochi attractions article's summary is short and does not provide a complete attraction list. |
| One tool may fail while other independent tasks can succeed. | Preserve independent work, mark dependent tasks skipped, aggregate partial results. | No durable resume/replay or operator approval checkpoints. |
| Transient APIs can fail. | One bounded retry for known transient errors and per-agent timeout. | No exponential backoff, provider-specific retry policy, cancellation of already-running worker threads, or circuit breaker. |
| Logs may include user prompts and tool outputs. | Local JSONL log and recursive masking of common credential patterns. | Logs are not encrypted, rotated, access controlled, or guaranteed to detect every possible secret format; review before sharing logs. |
| UI sessions can run concurrently. | Streamlit caches shared stateless components; logger serializes file writes; each request gets a unique ID. | There is no user authentication, persistent conversation memory, job queue, or multi-user quota control. Bind only to a trusted local environment for this learning project. |
| Research and weather data depend on public services. | Existing agents return source or observation details and explicit tool errors. | Wikipedia returns one page, weather is a modelled current estimate, and public APIs may change or be unavailable. |
| The user plans a later final project pass. | Outstanding items are listed here so they can be revisited in that final pass. | Broader evaluations, stronger schemas, resumable execution, audit/log policy, and UI deployment hardening remain future work. |

#### Stage 4 verification record

- Deterministic suite: 71/71 tests passed (100%), including the Data Analysis input-priority and Cochin/Kochin alias regression tests.
- Live Qwen and public API checks: calculation succeeded with `4,150,996.0`; independent Chennai weather and Wikipedia tasks both succeeded; solar analysis returned 113 words and 4 sentences; and a general question took the direct path. Varkala research selected Varkala Beach. The latest Cochin trip run returned a Kochi research summary and stated that future climate dates and a trip budget were unavailable from configured sources. The run was marked `partial_failure` because those sub-questions could not be supported.
- UI service check: Streamlit 1.67.0 started at `127.0.0.1:8501` and `/_stcore/health` returned `ok`. Browser access to the local origin was denied by the browser tool, so the user-facing page still needs hands-on review.

**Stage status:** implementation, automated verification, live CLI checks, and Streamlit service smoke check are complete. The Streamlit page has not yet been exercised interactively in a browser; user hands-on review is the remaining check for this handoff.

## E. API and External Resources

Stage 1 uses the local Ollama HTTP API described above. Stage 3 adds the Open-Meteo Geocoding and Forecast APIs plus the Wikimedia REST search and summary endpoints. Stage 4 adds Streamlit for the local browser UI; its installation and run instructions follow the official [Streamlit installation documentation](https://docs.streamlit.io/get-started/installation). The public weather and research integrations require internet access but no API keys for the described use. No implementation code was copied from external sources.

## F. Technology and Framework Decisions

The model, runtime, agent interface, and execution choices made across the four stages are recorded in their stage sections. The registry and central orchestration engine remain custom Python: this exposes the planning, routing, dependency handling, and failure path for learning and testing. Streamlit was chosen for a small local interface because it provides chat input and status components without requiring a separate frontend build. It is an optional presentation layer around the same orchestrator. No LangChain, LangGraph, CrewAI, or AutoGen dependency was introduced.

## G. Troubleshooting and Debugging Journal

| Date | Issue | Investigation and root cause | Solution or status |
|---|---|---|---|
| 2026-11-19 | `uv python list` could not create a cache temporary file. | The default cache path was not writable from the execution sandbox. | Directed the inspection command to a temporary cache under `/private/tmp`; project setup uses its own workspace virtual environment. |
| 2026-11-19 | Ollama API unavailable at `localhost:11434` in the first sandboxed inspection. | The local service was not reachable from that execution environment even though the Ollama CLI and Qwen model metadata exist. | Later live checks and the user's own Stage 1 run confirmed successful Qwen access. |
| 2026-11-19 | A direct Python command failed to open a source file. | The file path had extra quote characters inside an already quoted shell argument, and the prompt was initially in a nested source folder. | Changed to the project root and invoked the executable stage by its relative path; the user then ran all six Stage 1 tests and interacted with Qwen successfully. |
| 2026-11-19 | A mocked Stage 2 test failed on an overly specific phrase assertion. | The expected wording did not match the test fixture even though the direct-answer route worked. | Relaxed the assertion to check the general-answer concept; all tests passed. |
| 2026-11-19 | Qwen returned natural language instead of planner JSON for a general question. | The local model did not always follow the structured-output request. | Added a direct-answer fallback for non-arithmetic requests and fail-closed behavior for likely calculations; verified both paths live. |
| 2026-11-19 | The preliminary expected answer for the user's large Stage 2 calculation was wrong. | The expression `((18473 * 926) + (7315 ** 2) - 48291) / 17` had been mentally evaluated incorrectly before the calculator was run. | The agent output was `4,150,996.0`; recomputing the numerator gives `70,566,932`, and dividing by 17 confirms `4,150,996`. README records the verified output and correction. |
| 2026-11-19 | Wikipedia returned an unrelated result for “interesting places in Chennai.” | The general phrase matched the Chennai Express article in the first search result. | Added tourism wording to the planner guidance and normalized the search to “tourist attractions in Chennai”; live retrieval then returned the Chennai tourist-attractions list. |
| 2026-11-19 | The planner used `query` instead of `topic` for a Research Agent input. | The model selected a different but reasonable field name than the agent expected. | ResearchAgent now accepts either field and passes the text to the same research tool. |
| 2026-11-19 | A multi-agent plan had malformed JSON and symbolic dependency paths. | Qwen occasionally emitted a malformed task list or wrote references such as `dependencies.research_summary` into literal inputs. | Added one repair attempt, plan validation, placeholder cleanup, and explicit structured dependency injection. The live sequential run completed Research → Data Analysis → Report. |
| 2026-11-19 | Varkala attractions research returned a generic Kerala overview. | A single-result Wikipedia search selected a broad parent-region page for the phrase “best tourist places.” | Search now evaluates up to ten results and prefers page titles/descriptions matching the requested destination. The live rerun selected Varkala Beach; the source still provides only a short summary. |
| 2026-11-19 | Research failed when Qwen used `location` instead of `topic`, and one report required an analysis task that was not necessary. | Agent input contracts were too narrow for natural planner variations and the report always required text statistics. | Research accepts `topic`, `query`, `search_term`, `location`, or `city`; Report can produce a sourced research-only report and consume successful transitive ancestors. |
| 2026-11-19 | Weather for “Cochin” first resolved to Cochin, Canada. | The geocoder returned the first same-name match and the agent did not validate country context. | Normalize the common Cochin alias to Kochi, India; support Open-Meteo country-code filtering and validate the selected result. |
| 2026-11-19 | Current weather was used as if it described the first week of December. | The configured weather tool only requests current observations; it does not compute forecasts or climatology. | Mark requested travel windows as unsupported by the current-conditions tool, show the limitation, and preserve the independently researched attraction report. Future forecasts and climate normals remain pending. |
| 2026-11-19 | Qwen invented numeric lodging/transport assumptions and passed them to the calculator. | The calculator correctly evaluated arithmetic but could not know whether the operands reflected real prices. | Planner removes expressions with unprovided prices or unresolved variables; the final report states that a budget cannot be supported without sourced or user-supplied costs. |
| 2026-11-19 | Final Qwen prose added attraction names that were absent from the selected source. | Prompt instructions alone did not reliably prevent unsupported details in the final rewrite. | When Report returns a report artifact, Stage 4 now displays that artifact and adds source links/known limitations deterministically instead of asking Qwen to rephrase it. |
| 2026-11-19 | A trip request received malformed planner JSON even after one correction. | Local Qwen may not follow the requested schema consistently. | Added a narrow rule-based fallback for recognizable travel requests; unrelated malformed plans still fail safely. |
| 2026-11-19 | A Malaysia trip plan asked Data Analysis to count “hotel reviews and cost data,” although that text came from Qwen and no reviews had been retrieved. | DataAnalysisAgent accepted any string in its `text` input before checking the successful research dependency. | It now analyzes a successful research summary by default when one is available. Callers must set `analyze_provided_text=True` to prioritize literal text. Added a regression test. |
| 2026-11-19 | A Varkala/Kochi request generated a combined search that Wikipedia could not find; hotel research also failed. | The planner combined two destinations and sent current hotel-review requests to the Wikipedia-only research tool. | Documented the multi-destination and hotel/review-source limitations and added a five-agent capability-check prompt that uses one city and user-supplied calculator inputs. |
| 2026-11-19 | A Malaysia search returned the broad “Tourism in Malaysia” article rather than an attraction list. | The current research integration retrieves one Wikipedia summary and has no dedicated travel-content provider. | Documented the result-quality limit; a travel guide source and broader article extraction remain future work. |

## H. Final Project Summary

The project now contains all four requested stages: local Qwen client; calculator-only orchestration; five reusable agents and dependency-aware coordination; and a registry-backed orchestration engine with CLI, logs, and Streamlit UI. The complete deterministic suite currently passes 71/71 tests (100%). Live service checks and remaining limitations are recorded above. The next project action is user review and hands-on testing; no later project stage is started here.
