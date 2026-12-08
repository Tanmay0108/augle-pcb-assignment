"""Tests for the tool calling and the model chain in llm_auditor.py.

No network: fake clients return scripted replies, shaped like the openai
SDK objects (``choices[0].message`` with ``content`` and ``tool_calls``).
"""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

import llm_auditor as la

PROVIDERS = [
    {"name": "main", "model": "m1", "base_url": "x", "key": "K1"},
    {"name": "backup", "model": "m2", "base_url": "y", "key": "K2"},
]


# ------------------------------------------------------------------ helpers
def ctx() -> la.ToolContext:
    """Two 1000 x 1000 images; image 1 has one 10 x 10 px capacitor."""
    coco = {
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": 1000,
                    "height": 1000} for i in (1, 2)],
        "categories": [{"id": 1, "name": "capacitor"},
                       {"id": 2, "name": "connector"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
            {"id": 2, "image_id": 2, "category_id": 2,
             "bbox": [0, 0, 300, 300]},
        ],
    }  # fmt: skip
    return la.ToolContext(coco, {}, {"train": [1], "val": [2], "test": []})


def reply(text=None, calls=None, finish="stop"):
    """A fake chat response with one message and token usage."""
    tool_calls = [
        SimpleNamespace(id=f"call{i}", function=SimpleNamespace(
            name=name, arguments=args))
        for i, (name, args) in enumerate(calls or [])
    ] or None  # fmt: skip
    message = SimpleNamespace(content=text, tool_calls=tool_calls)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
    choice = SimpleNamespace(message=message, finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=usage)


class FakeClient:
    """Returns the scripted replies in order (or raises them); records the
    keyword arguments of every create() call."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    def create(self, **kwargs):
        """Fake chat.completions.create."""
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def api_error(cls, status: int):
    """An openai status error such as RateLimitError (429)."""
    request = httpx.Request("POST", "https://example.invalid")
    return cls("fake", response=httpx.Response(status, request=request),
               body=None)  # fmt: skip


def answer(clients, **kw):
    """answer_question with the test providers and no retrieved chunks."""
    return la.answer_question("q?", [], ctx(), clients, PROVIDERS, **kw)


# -------------------------------------------------------------------- tools
def test_run_tool_small_boxes_computes_areas_and_lists_images():
    """Default limits flag the 10 x 10 px box; all images are listed."""
    out = la.run_tool("find_small_boxes", "{}", ctx())
    assert out["flagged_boxes"] == 1
    assert out["images"] == [
        {"image_id": 1, "file_name": "1.jpg", "flagged_boxes": 1}
    ]
    assert out["boxes"][0]["area_pct"] == 0.01


def test_run_tool_bad_values_go_back_to_the_model():
    """Bad values return {"error": ...} instead of raising."""
    c = ctx()
    assert "error" in la.run_tool("class_distribution", '{"split": "x"}', c)
    assert "error" in la.run_tool("find_small_boxes", '{"min_side_px": 0}', c)
    assert "error" in la.run_tool(
        "find_small_boxes", '{"max_area_frac": true}', c
    )
    assert "error" in la.run_tool("class_distribution", '{"foo": 1}', c)


def test_run_tool_unknown_tool_or_broken_json_is_a_model_failure():
    """These mean the model itself failed: ModelError."""
    with pytest.raises(la.ModelError):
        la.run_tool("findiene_small_boxes", "{}", ctx())
    with pytest.raises(la.ModelError):
        la.run_tool("class_distribution", "{split: train", ctx())


def test_build_messages_numbers_chunks_and_states_the_rules():
    """Chunks are labelled [C1].. and the rules ask for citations,
    repeated warnings and complete (or marked partial) image lists."""
    hit = la.Hit("class-resistor", "chunk text", {"kind": "class"}, 0.84, "s")
    msgs = la.build_messages("How big?", [hit])
    assert (
        "[C1] (class-resistor, similarity 0.84) chunk text"
        in (msgs[1]["content"])
    )
    for rule in (
        "plain square brackets",
        "you must call class_distribution",
        "even if a chunk already shows counts",
        la.BOX_WARNING,
        "repeat that warning",
        "(all of them)",
        "partial",
    ):
        assert rule in msgs[0]["content"]


# -------------------------------------------------------------- tool loop
def test_tool_call_then_answer_on_the_main_model():
    """Model calls a tool, gets its result, then answers."""
    main = FakeClient([
        reply(calls=[("class_distribution", '{"split": "train"}')]),
        reply("Connector dominates [tool: class_distribution]."),
    ])  # fmt: skip
    a = answer({"main": main, "backup": None})
    assert a.provider == "main" and a.tool_calls[0]["name"] == (
        "class_distribution"
    )
    assert a.tool_calls[0]["result"]["split"] == "train"
    tool_msg = main.calls[1]["messages"][-1]
    assert (
        tool_msg["role"] == "tool"
        and '"split": "train"' in (tool_msg["content"])
    )
    assert a.usage == {"prompt": 200, "completion": 40}


def test_after_two_tool_rounds_a_final_answer_is_forced():
    """Third call uses tool_choice="none" and its text is the answer."""
    call = [("find_small_boxes", "{}")]
    main = FakeClient([reply(calls=call), reply(calls=call), reply("Done.")])
    a = answer({"main": main, "backup": None})
    assert a.text == "Done." and len(a.tool_calls) == 2
    assert [c["tool_choice"] for c in main.calls] == ["auto", "auto", "none"]


# --------------------------------------------------------------- fallback
@pytest.mark.parametrize(
    "failure",
    [
        api_error(openai.RateLimitError, 429),
        api_error(openai.NotFoundError, 404),
        api_error(openai.AuthenticationError, 401),
        api_error(openai.BadRequestError, 400),
        api_error(openai.InternalServerError, 500),
        reply(""),  # empty answer
        reply("cut off list: 1. a 2. b", finish="length"),  # token limit
        reply(calls=[("invented_tool", "{}")]),  # unknown tool
    ],
)
def test_main_failure_restarts_the_question_on_the_backup(failure):
    """Every failure type moves the whole question to the backup model."""
    backup = FakeClient([reply("Backup answer.")])
    a = answer({"main": FakeClient([failure]), "backup": backup})
    assert a.provider == "backup" and a.text == "Backup answer."
    assert a.attempts[0]["outcome"] != "ok"
    assert a.attempts[1]["outcome"] == "ok"
    assert len(backup.calls[0]["messages"]) == 2  # fresh: system + user


def test_missing_key_is_skipped_with_a_clear_message():
    """No client for the main provider: skipped, backup answers."""
    a = answer({"main": None, "backup": FakeClient([reply("ok")])})
    assert a.attempts[0]["outcome"] == "skipped: K1 missing"
    assert a.provider == "backup"


def both_fail() -> dict:
    """Clients where the main model hits a 429 and the backup is empty."""
    return {
        "main": FakeClient([api_error(openai.RateLimitError, 429)]),
        "backup": FakeClient([reply("")]),
    }


def test_all_models_failing_shows_the_data_directly():
    """Both fail: no exception; a no-AI answer that says so, keeps both
    attempts, and runs the small-box tool directly for that question."""
    hit = la.Hit("class-x", "chunk text", {"kind": "class"}, 0.8, "s")
    a = la.answer_question(
        "Are there suspiciously small boxes?", [hit], ctx(), both_fail(),
        PROVIDERS)  # fmt: skip
    assert a.provider == la.NO_LLM and "AI model unavailable" in a.text
    assert [t["outcome"][:14] for t in a.attempts] == [
        "RateLimitError",
        "ModelError: em",
    ]
    assert a.tool_calls[0]["name"] == "find_small_boxes"
    assert "1 suspiciously small boxes" in a.text and "1.jpg (1)" in a.text
    assert a.hits == [hit] and a.usage == {"prompt": 0, "completion": 0}


def test_no_ai_answer_without_a_matching_tool_shows_chunks_only():
    """A question no tool fits gets the note and the chunks, no tool."""
    a = la.answer_question("What camera took these photos?", [], ctx(),
                           both_fail(), PROVIDERS)  # fmt: skip
    assert a.provider == la.NO_LLM and a.tool_calls == []


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Are there suspiciously small bounding boxes?", "find_small_boxes"),
        ("Is the dataset class-imbalanced?", "class_distribution"),
        ("How many capacitor boxes are in the val split?",
         "class_distribution"),
        ("How many epochs were run?", None),
        ("What camera took these photos?", None),
    ],
)  # fmt: skip
def test_direct_tool_routing_by_keywords(question, expected):
    """Keywords pick the tool; questions about other things pick none."""
    match = la.direct_tool(question)
    assert (match[0] if match else None) == expected


def test_direct_tool_reads_the_split():
    """A named split is passed to class_distribution."""
    q = "How many capacitor boxes are in the val split?"
    assert la.direct_tool(q) == ("class_distribution", {"split": "val"})


def test_force_fail_sends_a_nonexistent_model_name():
    """The forced provider is called with FORCED_FAIL_MODEL."""
    main = FakeClient([api_error(openai.NotFoundError, 404)])
    backup = FakeClient([reply("ok")])
    a = answer({"main": main, "backup": backup},
               force_fail=frozenset({"main"}))  # fmt: skip
    assert main.calls[0]["model"] == la.FORCED_FAIL_MODEL
    assert a.attempts[0]["model"] == la.FORCED_FAIL_MODEL
    assert a.provider == "backup"


def test_tool_specs_describe_both_tools_as_valid_json():
    """The two tool definitions survive a JSON round trip."""
    specs = json.loads(json.dumps(la.tool_specs()))
    assert [s["function"]["name"] for s in specs] == [
        "find_small_boxes",
        "class_distribution",
    ]
