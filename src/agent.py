"""The agent loop.

This is the orchestration core. Given the conversation so far, it calls the
LLM with the tool schemas. The model may respond with one or more tool calls;
we run them, feed the results back, and loop. When the model stops asking for
tools, we make one final streaming call and stream the answer to the caller.

run_agent() is a generator that yields typed events so the Chainlit app can
both stream the answer and show each tool call:
  ("tool_call",   {name, arguments})
  ("tool_result", {name, result})
  ("token",       str)   # a streamed piece of the final answer
  ("final",       str)   # the complete final answer (assembled)
A CLI could consume the same events and just print them.
"""
import json

from openai import OpenAI

from config import GROQ_API_KEY, GROQ_BASE_URL, LLM_MODEL, MAX_HISTORY_TURNS
from tools import TOOL_SCHEMAS, dispatch


def _make_client():
    """Groq exposes an OpenAI-compatible API, so we reuse the openai SDK and
    just point it at Groq's base URL."""
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)

SYSTEM_PROMPT = """You are a careful research assistant answering questions \
about the history and science of space exploration, using ONLY a fixed corpus \
of Wikipedia articles that you access through tools.

Rules:
1. To answer any factual question, first retrieve evidence with the \
search_documents tool. Do not answer factual questions from memory.
2. You may call tools multiple times: search, inspect the results, and if a \
snippet is cut off, call get_chunk_neighbors to expand it. If the question is \
about one specific article, prefer filter_by_source.
3. Every factual claim in your answer must be grounded in retrieved chunks. \
After your answer, add a "Sources:" line listing what you used as \
"<article title> (chunk <id>)".
4. If the retrieved chunks do not contain the answer, say so plainly: state \
that the corpus does not cover it. Do NOT invent facts or use outside \
knowledge.
5. Keep answers concise and directly responsive to the question."""

MAX_TOOL_ROUNDS = 5  # safety cap so a misbehaving model can't loop forever


def _trim_history(history):
    """Keep only the last MAX_HISTORY_TURNS turns of prior dialogue.

    Prevents the context (and cost) from growing without bound in a long
    conversation while still giving the model recent turns for follow-ups.
    Operates on the caller-supplied history (no system prompt inside).
    """
    if len(history) > MAX_HISTORY_TURNS * 2:
        return history[-MAX_HISTORY_TURNS * 2:]
    return history


def run_agent(history):
    """Drive one user turn to completion.

    `history` is a list of {role, content} messages WITHOUT the system prompt
    (it is prepended here). Yields the events documented at module top.
    """
    client = _make_client()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + _trim_history(history)

    for _ in range(MAX_TOOL_ROUNDS):
        # Ask the model what to do. tool_choice="auto" lets it decide whether
        # to call a tool or answer directly.
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        # Case 1: the model did not request tools -> it is ready to answer.
        # Make a final streaming call so the UI shows tokens as they arrive.
        if not msg.tool_calls:
            yield from _stream_final(client, messages)
            return

        # Case 2: the model requested tools. Append the assistant message
        # (carrying tool_calls) so the tool results we add next line up by id.
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            yield ("tool_call", {"name": name, "arguments": args})

            result_json = dispatch(name, args)
            yield ("tool_result", {"name": name, "result": result_json})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_json,
            })
        # Loop: the model now sees the tool results and decides the next step.

    # Safety cap reached without a final answer.
    fallback = ("I wasn't able to settle on an answer within the allowed "
                "number of tool calls. Could you rephrase or narrow the "
                "question?")
    yield ("token", fallback)
    yield ("final", fallback)


def _stream_final(client, messages):
    """Make a streaming completion (no tools) and yield token + final events."""
    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        stream=True,
    )
    parts = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            parts.append(delta)
            yield ("token", delta)
    yield ("final", "".join(parts))
