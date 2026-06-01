"""Chainlit frontend.

Launch with:  chainlit run app.py

Responsibilities:
  - Hold the conversation history for the session (cl.user_session).
  - For each user message, drive the agent loop.
  - Show each tool call as a Chainlit Step (name + arguments + result), so the
    grader can see the agent's reasoning.
  - Stream the final answer token by token.
  - Surface the retrieved source chunks as expandable elements.
"""
import json

import chainlit as cl

# app.py lives at the repo root; the package code is in src/.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent import run_agent  # noqa: E402


@cl.on_chat_start
async def on_chat_start():
    # Fresh, empty history per session. The system prompt is added inside the
    # agent, so we store only user/assistant turns here.
    cl.user_session.set("history", [])
    await cl.Message(
        content=(
            "Ask me anything about the history and science of space "
            "exploration. I answer only from a fixed Wikipedia corpus and "
            "cite my sources."
        )
    ).send()


def _format_sources(result_json: str) -> list:
    """Turn a search/filter tool result into Chainlit Text elements (one per
    chunk) so the user can expand and read the retrieved evidence."""
    try:
        data = json.loads(result_json)
    except json.JSONDecodeError:
        return []
    results = data.get("results") or data.get("neighbors") or []
    elements = []
    for r in results:
        label = f"{r['source']} (chunk {r['id']})"
        body = r["text"]
        if "distance" in r:
            body = f"_distance: {r['distance']}_\n\n{body}"
        elements.append(cl.Text(name=label, content=body, display="inline"))
    return elements


@cl.on_message
async def on_message(message: cl.Message):
    history = cl.user_session.get("history")
    history.append({"role": "user", "content": message.content})

    # The message we will stream the final answer into.
    answer_msg = cl.Message(content="")
    collected_sources = []

    # run_agent is a synchronous generator. Iterating it makes blocking API
    # calls; for this assignment's scale that is acceptable. (A production
    # version would run it in a thread / use the async OpenAI client.)
    for event_type, payload in run_agent(history):
        if event_type == "tool_call":
            # Show the tool call as a Step so the reasoning is visible.
            async with cl.Step(name=f"tool: {payload['name']}") as step:
                step.input = json.dumps(payload["arguments"], indent=2)

        elif event_type == "tool_result":
            # Attach the result to a Step, and collect source chunks for display.
            async with cl.Step(name=f"result: {payload['name']}") as step:
                step.output = payload["result"][:1500]
            collected_sources.extend(_format_sources(payload["result"]))

        elif event_type == "token":
            await answer_msg.stream_token(payload)

        elif event_type == "final":
            history.append({"role": "assistant", "content": payload})
            cl.user_session.set("history", history)

    # Attach retrieved chunks (deduped by label) as expandable elements.
    seen = set()
    unique = []
    for el in collected_sources:
        if el.name not in seen:
            seen.add(el.name)
            unique.append(el)
    if unique:
        answer_msg.elements = unique
    await answer_msg.update()
