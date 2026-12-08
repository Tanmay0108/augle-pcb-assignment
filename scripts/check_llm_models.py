"""Check which Groq / OpenRouter models call the auditor tools correctly.

Run from the project root: ``python scripts/check_llm_models.py``.
For each candidate model it asks the two demo tool questions (small boxes,
class imbalance in the train split) with the two real tool definitions,
then sends the real ``class_distribution`` result back and checks that the
answer uses its numbers. Prints one JSON line per model, plus the rate
limits the providers report. Keys come from .env and are never printed.
About 3 requests per model; OpenRouter free models allow 50 per day.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auditor_tools as at  # noqa: E402

BASE = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
KEY_NAME = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
CANDIDATES = [
    ("groq", "openai/gpt-oss-120b"),
    ("groq", "qwen/qwen3.8-27b"),
    ("groq", "openai/gpt-oss-20b"),
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
    ("openrouter", "google/gemma-4-31b-it:free"),
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
    ("openrouter", "google/gemma-4-26b-a4b-it:free"),
]
SYSTEM = (
    "You audit a PCB object-detection dataset stored as COCO JSON. When a "
    "question needs numbers from the annotations, call a tool; never "
    "invent numbers. Answer in 2-3 sentences."
)
Q_SMALL = "Are there suspiciously small bounding boxes, and in which images?"
Q_IMBALANCE = "Is the training split class-imbalanced?"


def tool_specs() -> list[dict]:
    """OpenAI-style definitions of the two auditor tools."""
    small = {
        "type": "object",
        "properties": {
            "max_area_frac": {
                "type": "number",
                "description": "default 0.0025",
            },
            "min_side_px": {"type": "number", "description": "default 32"},
        },
        "required": [],
    }
    dist = {
        "type": "object",
        "properties": {
            "split": {
                "type": "string",
                "enum": ["all", "train", "val", "test"],
            }
        },
        "required": ["split"],
    }
    return [
        {"type": "function", "function": {
            "name": "find_small_boxes", "parameters": small,
            "description": "List suspiciously small bounding boxes in the "
            "COCO annotations (area share or short side below limits)."}},
        {"type": "function", "function": {
            "name": "class_distribution", "parameters": dist,
            "description": "Boxes and images per class and the imbalance "
            "ratio, for the whole dataset or one split."}},
    ]  # fmt: skip


def chat(client: OpenAI, model: str, messages: list[dict]):
    """One chat call with the tools; returns (message, headers, seconds)."""
    start = time.perf_counter()
    raw = client.chat.completions.with_raw_response.create(
        model=model,
        messages=messages,
        tools=tool_specs(),
        tool_choice="auto",
        temperature=0,
        max_tokens=600,
    )
    message = raw.parse().choices[0].message
    return message, raw.headers, time.perf_counter() - start


def first_tool(message) -> tuple[str | None, object]:
    """Name and parsed arguments of the first tool call (None if none)."""
    if not message.tool_calls:
        return None, None
    call = message.tool_calls[0]
    try:
        return call.function.name, json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        return call.function.name, "UNPARSABLE"


def grounded_answer(client, model, messages, message, data) -> dict:
    """Send the real class_distribution result back; check the answer."""
    call = message.tool_calls[0]
    split = json.loads(call.function.arguments).get("split", "all")
    result = at.class_distribution(data["coco"], data["splits"], split)
    messages = messages + [
        {"role": "assistant", "content": message.content or "",
         "tool_calls": [{"id": call.id, "type": "function", "function": {
             "name": call.function.name,
             "arguments": call.function.arguments}}]},
        {"role": "tool", "tool_call_id": call.id,
         "content": json.dumps(result)},
    ]  # fmt: skip
    reply, _, _ = chat(client, model, messages)
    text = (reply.content or "").replace("\n", " ")
    expected = [
        str(result["per_class"]["connector"]["boxes"]),
        str(result["imbalance_ratio"]),
    ]
    return {
        "answer_uses_tool_numbers": {e: e in text for e in expected},
        "answer": text[:260],
    }


def check(provider: str, model: str, keys: dict, data: dict) -> dict:
    """Run the 2 questions and the follow-up for one model."""
    client = OpenAI(
        api_key=keys[KEY_NAME[provider]], base_url=BASE[provider], timeout=90
    )
    out: dict = {"model": f"{provider}:{model}"}
    try:
        system = {"role": "system", "content": SYSTEM}
        m1, _, s1 = chat(
            client, model, [system, {"role": "user", "content": Q_SMALL}]
        )
        out["q1_tool"], out["q1_args"] = first_tool(m1)
        q2 = [system, {"role": "user", "content": Q_IMBALANCE}]
        m2, headers, s2 = chat(client, model, q2)
        out["q2_tool"], out["q2_args"] = first_tool(m2)
        out["latency_s"] = round((s1 + s2) / 2, 1)
        if out["q2_tool"] == "class_distribution":
            out.update(grounded_answer(client, model, q2, m2, data))
        if provider == "groq":
            names = ("x-ratelimit-limit-requests", "x-ratelimit-limit-tokens")
            out["limits"] = {k: headers.get(k) for k in names}
    except Exception as err:  # report and continue; errors never hold keys
        out["error"] = f"{type(err).__name__}: {str(err)[:200]}"
    return out


def main() -> None:
    """Check every candidate and print one JSON line each."""
    keys = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    data = {
        "coco": at.load_json(at.COCO_PATH),
        "splits": at.load_json(at.SPLITS_PATH),
    }
    print("--- run", time.strftime("%Y-%m-%d %H:%M"))
    for provider, model in CANDIDATES:
        print(
            json.dumps(check(provider, model, keys, data), ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
