"""LLM-as-judge evaluation.

For each question in questions.jsonl, run the full agent loop, collect the
final answer, then ask the LLM to judge whether the answer matches the
expected answer (or correctly declines for out-of-scope questions).

Run:  python eval/run_eval.py
Keeps cost low: 15 questions, gpt-4o-mini, a handful of tool calls each.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openai import OpenAI  # noqa: E402

from config import GROQ_API_KEY, GROQ_BASE_URL, LLM_MODEL  # noqa: E402
from agent import run_agent  # noqa: E402

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.jsonl"

JUDGE_PROMPT = """You are grading a RAG system's answer.

Question: {question}
Expected answer: {expected}
System answer: {answer}

If the expected answer is "OUT_OF_SCOPE", the system is CORRECT only if it \
declined to answer / said the corpus does not cover it. Otherwise the system \
is CORRECT if its answer contains the expected fact (wording may differ).

Reply with exactly one word: CORRECT or WRONG."""


def run_one(question: str) -> str:
    """Run the agent on one question, return the final answer text."""
    final = ""
    for event_type, payload in run_agent([{"role": "user", "content": question}]):
        if event_type == "final":
            final = payload
    return final


def judge(client, question, expected, answer) -> bool:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, expected=expected, answer=answer)}],
        temperature=0,
    )
    verdict = resp.choices[0].message.content.strip().upper()
    return verdict.startswith("CORRECT")


def main():
    if not GROQ_API_KEY:
        sys.exit("GROQ_API_KEY not set.")
    client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)

    rows = [json.loads(line) for line in open(QUESTIONS_FILE) if line.strip()]
    passed = 0
    print(f"Running {len(rows)} eval questions...\n")
    for i, row in enumerate(rows, 1):
        answer = run_one(row["question"])
        ok = judge(client, row["question"], row["expected"], answer)
        passed += ok
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] Q{i} ({row['type']}): {row['question']}")
        if not ok:
            print(f"        expected: {row['expected']}")
            print(f"        got:      {answer[:160]}")

    print(f"\nScore: {passed}/{len(rows)} "
          f"({100 * passed / len(rows):.0f}%)")


if __name__ == "__main__":
    main()
