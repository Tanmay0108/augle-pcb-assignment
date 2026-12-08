"""Tests for the demo checks, demo log and answer cache (no LLM)."""

import json
from types import SimpleNamespace

import pytest

import llm_auditor as la


def ctx() -> la.ToolContext:
    """3 resistor boxes on 1000 x 1000 images with ids 1000001-1000002.

    Median width 30, height 40, area 0.09 % come from different boxes.
    """
    coco = {
        "images": [{"id": i, "file_name": f"{i}_b.jpg", "width": 1000,
                    "height": 1000} for i in (1000001, 1000002)],
        "categories": [{"id": 1, "name": "resistor"}],
        "annotations": [
            {"id": 1, "image_id": 1000001, "category_id": 1,
             "bbox": [0, 0, 10, 90]},
            {"id": 2, "image_id": 1000001, "category_id": 1,
             "bbox": [0, 0, 50, 10]},
            {"id": 3, "image_id": 1000002, "category_id": 1,
             "bbox": [0, 0, 30, 40]},
        ],
    }  # fmt: skip
    return la.ToolContext(coco, {}, {"train": [1000001], "val": [1000002]})


def answer(text: str, calls: list[dict] | None = None) -> la.Answer:
    """An Answer with the given text and tool calls."""
    return la.Answer("q?", text, "groq", "m", [], calls or [], [],
                     {"prompt": 1, "completion": 1}, 0.1)  # fmt: skip


ROWS = [
    {"epoch": 3, "select_ap": 0.70, "is_best": False},
    {"epoch": 18, "select_ap": 0.59053, "is_best": True},
]


# ---------------------------------------------------------------- numbers
@pytest.mark.parametrize(
    ("text", "truth", "ok"),
    [
        ("ratio 10.57", 10.57, True),
        ("about 10.6", 10.57, True),
        ("10.5", 10.57, False),
        ("score 0.591 at epoch 18", 0.59053, True),
        ("score 0.59", 0.59053, True),
        ("score 0.58", 0.59053, False),
        ("1,017 boxes", 1017, True),
        ("28 boxes.", 28, True),
        ("280 boxes", 28, False),
    ],
)
def test_mentions_accepts_normal_rounding_only(text, truth, ok):
    """A number matches if it is the truth rounded to its own decimals."""
    assert la.mentions(text, truth) is ok


def test_resistor_medians_each_calculated_separately():
    """Q4 truth from raw bboxes: 30 px, 40 px, 0.09 %."""
    m = la.resistor_medians(ctx().coco)
    assert m == pytest.approx(
        {"median width px": 30, "median height px": 40, "median area %": 0.09}
    )


# ----------------------------------------------------------------- checks
def test_q2_is_checked_against_the_split_the_model_asked_for():
    """The tool result the model got (train, 9.73) is the truth."""
    call = [{"name": "class_distribution", "arguments": '{"split":"train"}',
             "result": {"imbalance_ratio": 9.73}}]  # fmt: skip
    good = la.check_answer(1, answer("Ratio 9.73.", call), ctx(), ROWS)
    bad = la.check_answer(1, answer("Ratio 10.57.", call), ctx(), ROWS)
    assert good["passed"] and not bad["passed"]


def test_q3_needs_no_tool_and_the_last_is_best_epoch():
    """Q3: 0.5905 at epoch 18 (not the warm-up epoch 3); a tool call or a
    missing number fails."""
    ok = la.check_answer(2, answer("Best 0.5905 at epoch 18 [C1]."), ctx(),
                         ROWS)  # fmt: skip
    assert ok["passed"] and ok["tool_ok"]
    tool = [{"name": "class_distribution", "arguments": "{}", "result": {}}]
    assert not la.check_answer(2, answer("0.5905, epoch 18", tool), ctx(),
                               ROWS)["passed"]  # fmt: skip
    assert not la.check_answer(2, answer("0.5905"), ctx(), ROWS)["passed"]


def test_q4_medians_with_rounding():
    """Q4 passes with rounded medians and no tool."""
    out = la.check_answer(3, answer("About 30 x 40 px [C1]."), ctx(), ROWS)
    assert out["passed"]


def test_q1_flags_images_not_in_the_tool_result():
    """Naming an image outside the tool result fails Q1."""
    result = la.run_tool("find_small_boxes", "{}", ctx())
    call = [{"name": "find_small_boxes", "arguments": "{}", "result": result}]
    n, imgs = result["flagged_boxes"], result["flagged_images"]
    good = la.check_answer(
        0, answer(f"{n} boxes in {imgs} images: 1000001_b.jpg", call), ctx(),
        ROWS)  # fmt: skip
    assert good["passed"] and good["images_named"] == f"1 of {imgs}"
    bad = la.check_answer(
        0, answer(f"{n} boxes in {imgs} images: 9999999.jpg", call), ctx(),
        ROWS)  # fmt: skip
    assert not bad["passed"]
    assert bad["images_not_in_tool_result"] == [9999999]


def test_digits_inside_file_names_are_not_image_ids():
    """'..._receiver_5155751.jpg': 5155751 follows '_' (seen in the first
    live demo run), so only the leading id counts."""
    result = la.run_tool("find_small_boxes", "{}", ctx())
    call = [{"name": "find_small_boxes", "arguments": "{}", "result": result}]
    n, imgs = result["flagged_boxes"], result["flagged_images"]
    text = f"{n} boxes in {imgs} images: 1000002_receiver_5155751.jpg"
    out = la.check_answer(0, answer(text, call), ctx(), ROWS)
    assert out["images_not_in_tool_result"] == [] and out["passed"]


# ------------------------------------------------------- log and cache
def record(passed: bool) -> dict:
    """A minimal demo record."""
    checks = {"expected_tool": None, "tools_called": [], "tool_ok": True,
              "numbers": {}, "passed": passed}  # fmt: skip
    return {"question": "q?", "answer": "a", "provider": "groq",
            "model": "m", "seconds": 1, "usage": {"prompt": 1,
            "completion": 1}, "attempts": [], "tool_calls": [],
            "chunks": [], "checks": checks}  # fmt: skip


META = {"time": "2026-12-08 13:00:00", "mode": "live", "command": "x",
        "passed": "4 of 4"}  # fmt: skip


def test_cache_saved_only_when_all_four_pass(tmp_path):
    """A failed run never writes or overwrites the cache."""
    path = tmp_path / "cache.json"
    assert la.save_cache([record(True)] * 4, META, path)
    before = path.read_text(encoding="utf-8")
    assert not la.save_cache([record(True)] * 3 + [record(False)], META, path)
    assert path.read_text(encoding="utf-8") == before


def test_cached_replay_says_it_is_not_live(tmp_path):
    """The replay is clearly marked as cached."""
    path = tmp_path / "cache.json"
    la.save_cache([record(True)] * 4, META, path)
    assert "NOT a live run" in la.show_cached(path)


def test_demo_log_has_checks_and_one_json_line_per_question(tmp_path):
    """Markdown has a Checks line per question; JSONL one line each."""
    md, jl = tmp_path / "log.md", tmp_path / "log.jsonl"
    extra = {**record(True), "checks": None}
    la.write_demo_log([record(True), extra], META, md, jl)
    text = md.read_text(encoding="utf-8")
    assert text.count("- Checks:") == 2 and "extra question" in text
    lines = jl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["run"]["mode"] == "live"


def test_final_text_shows_lenticular_brackets_as_square():
    """【C1】 from the model is shown as [C1]."""
    msg = SimpleNamespace(content="See 【C1】.")
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    assert la.final_text(choice) == "See [C1]."


def test_only_a_passing_normal_run_writes_the_main_demo_log():
    """Forced-failure and failed runs get their own log files."""
    assert la.demo_log_path([], True).name == "demo_log.md"
    assert la.demo_log_path([], False).name == "demo_log_failed.md"
    assert la.demo_log_path(["groq"], True).name == (
        "demo_log_force_fail_groq.md"
    )


def test_run_meta_counts_only_checked_questions():
    """Extra (unchecked) questions do not count as passed or failed."""
    extra = {**record(True), "checks": None}
    meta = la.run_meta("m", "c", [record(True), record(False), extra])
    assert meta["passed"] == "1 of 2" and not meta["all_passed"]
    assert la.run_meta("m", "c", [extra])["passed"] == "not checked"


def test_a_no_ai_answer_never_passes_the_demo_checks():
    """Even with the right numbers, an answer with no model fails."""
    result = la.run_tool("find_small_boxes", "{}", ctx())
    call = [{"name": "find_small_boxes", "arguments": "{}", "result": result}]
    n, imgs = result["flagged_boxes"], result["flagged_images"]
    a = answer(f"{n} boxes in {imgs} images", call)
    a.provider = la.NO_LLM
    out = la.check_answer(0, a, ctx(), ROWS)
    assert out["no_llm"] and not out["passed"]
    assert la.checks_line(out).startswith("FAIL (no AI model answered")
