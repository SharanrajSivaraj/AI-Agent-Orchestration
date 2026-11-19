"""Local Streamlit chat interface for trying the Stage 4 orchestrator."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Streamlit executes this file as a script, so add the project root before
# importing the shared registry-backed application code.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.orchestrator.stage4_factory import create_stage4_orchestrator  # noqa: E402
from src.orchestrator.stage4_orchestrator import Stage4Orchestrator  # noqa: E402


@st.cache_resource(show_spinner=False)
def get_orchestrator() -> Stage4Orchestrator:
    """Reuse stateless application components across Streamlit script reruns."""
    return create_stage4_orchestrator()


def main() -> None:
    """Render the chat page, run submitted prompts, and show execution evidence."""
    st.set_page_config(page_title="Local Agent Orchestrator", page_icon="🧭", layout="wide")
    st.title("Local AI Agent Orchestrator")
    st.caption(
        "Qwen plans work across registered local agents. Each submission is a "
        "standalone run; the visible chat history is for review only."
    )

    with st.sidebar:
        st.header("Available agents")
        orchestrator = get_orchestrator()
        for definition in orchestrator.registry.list_agents():
            with st.expander(definition.name):
                st.write(definition.responsibility)
                st.caption("Capabilities: " + ", ".join(definition.capabilities))
                st.caption("Tools: " + ", ".join(definition.tools))
        st.caption("Execution log: logs/stage4.jsonl")
        if st.button("Clear visible conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("details"):
                _show_result_details(message["details"])

    user_request = st.chat_input("Ask for a calculation, weather, research, or a multi-step report")
    if not user_request:
        return

    st.session_state.messages.append({"role": "user", "content": user_request})
    with st.chat_message("user"):
        st.markdown(user_request)
    with st.chat_message("assistant"):
        try:
            with st.status("Planning and running selected agents…", expanded=True) as status:
                result = asyncio.run(orchestrator.run(user_request))
                state = (
                    "error"
                    if result.overall_status in {"failed", "routing_error", "planning_error", "llm_error"}
                    else "complete"
                )
                status.update(
                    label=f"Execution finished: {result.overall_status}",
                    state=state,
                    expanded=False,
                )
            st.markdown(result.final_response)
            details = asdict(result)
            _show_result_details(details)
            st.session_state.messages.append(
                {"role": "assistant", "content": result.final_response, "details": details}
            )
        except Exception as exc:
            # Keep UI errors visible and actionable without losing the page.
            message = f"The orchestration run could not finish: {type(exc).__name__}: {exc}"
            st.error(message)
            st.session_state.messages.append({"role": "assistant", "content": message})


def _show_result_details(details: dict[str, Any]) -> None:
    """Show the plan, status, and per-agent result in an expandable panel."""
    with st.expander("Execution details", expanded=False):
        st.write("Execution ID:", details.get("execution_id"))
        st.write("Overall status:", details.get("overall_status"))
        plan = details.get("plan", {})
        tasks = plan.get("tasks", []) if isinstance(plan, dict) else []
        if tasks:
            st.subheader("Validated plan")
            st.json(tasks)
        aggregate = details.get("aggregate", {})
        if aggregate:
            st.write(
                f"Results: {aggregate.get('succeeded', 0)} succeeded, "
                f"{aggregate.get('failed', 0)} failed, {aggregate.get('skipped', 0)} skipped"
            )
        records = details.get("records", [])
        if records:
            st.subheader("Agent execution records")
            st.json(records)


if __name__ == "__main__":
    main()
