"""Tests for llm_auditor.py chunking and retrieval (no LLM, no network).

A tiny fake embedder (bag of words hashed into 64 numbers) stands in for
bge-small, so the ChromaDB round trip runs in well under a second.
"""

import math
import statistics
import zlib
from datetime import datetime

import pytest

import auditor_tools as at
import llm_auditor as la


# ------------------------------------------------------------------ helpers
class FakeEmbedder:
    """Deterministic bag-of-words vectors, normalized; tokens = words."""

    def __init__(self, max_tokens: int = 512):
        self.max_tokens = max_tokens

    def token_counts(self, texts):
        """One token per word (enough for the length check)."""
        return [len(t.split()) for t in texts]

    def _vec(self, text: str) -> list[float]:
        """Hash each lowercase word into one of 64 slots."""
        v = [0.0] * 64
        for word in text.lower().replace(".", " ").replace(",", " ").split():
            v[zlib.crc32(word.encode()) % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def documents(self, texts):
        """Embed chunk texts."""
        return [self._vec(t) for t in texts]

    def query(self, text):
        """Embed a question."""
        return self._vec(text)


def tiny_coco() -> dict:
    """3 images (ids 101-103) of 1000 x 1000 px; image 103 has no boxes.

    Resistor boxes are chosen so the median width, median height and
    median area come from different boxes.
    """
    cats = [{"id": 1, "name": "resistor"}, {"id": 2, "name": "connector"}]
    boxes = [  # (id, image, category, [x, y, w, h])
        (1, 101, 1, [0, 0, 10, 90]),  # area 900
        (2, 101, 1, [0, 0, 50, 10]),  # area 500
        (3, 102, 1, [0, 0, 30, 40]),  # area 1200
        (4, 102, 2, [0, 0, 100, 100]),
    ]
    anns = [
        {"id": i, "image_id": img, "category_id": c, "bbox": b}
        for i, img, c, b in boxes
    ]
    images = [
        {"id": i, "file_name": f"{i}_board.jpg", "width": 1000, "height": 1000}
        for i in (101, 102, 103)
    ]
    info = {"description": "tiny", "version": "1", "date_created": "2026"}
    return {
        "images": images,
        "annotations": anns,
        "categories": cats,
        "info": info,
    }


SPLITS = {"train": [101, 102], "val": [103], "test": []}


def metric_row(epoch: int, select: float, best: bool) -> dict:
    """One schema-2 metrics line with simple values."""
    ap = {c: 0.5 for c in la.METRIC_CODES}
    return {
        "schema": 2,
        "run": "r",
        "seed": 42,
        "epoch": epoch,
        "lr": 1e-3,
        "train_loss": 0.7,
        "val_loss": 0.4,
        "val_f1": ap,
        "val_ap": ap,
        "val_macro_f1": 0.5,
        "val_macro_ap": 0.5,
        "select_ap": select,
        "grad_norm": 1.0,
        "epoch_time_s": 1.0,
        "is_best": best,
    }


def chunks_by_id(chunks):
    """Map chunk id -> chunk."""
    return {c.id: c for c in chunks}


# ------------------------------------------------------------- COCO chunks
def test_coco_chunk_counts_and_every_box_once():
    """1 overview + 1 per class + 1 per image; box counts add up."""
    chunks = la.coco_chunks(tiny_coco(), {}, SPLITS)
    kinds = [c.meta["kind"] for c in chunks]
    assert kinds.count("overview") == 1 and kinds.count("class") == 2
    assert kinds.count("image") == 3
    by = chunks_by_id(chunks)
    assert "has 2 boxes" in by["image-101"].text
    assert "has 2 boxes" in by["image-102"].text  # 2 + 2 = all 4 boxes
    assert "train split" in by["image-101"].text
    assert "Suspiciously small boxes" in by["image-101"].text
    assert "short side < 32 px): 2." in by["image-101"].text  # w 10, h 10
    assert "short side < 32 px): 1." in by["image-102"].text  # 30 x 40
    assert "(75.0 % of all 4 boxes)" in by["class-resistor"].text


def test_zero_box_image_says_so():
    """An image without boxes gets its own clear chunk."""
    by = chunks_by_id(la.coco_chunks(tiny_coco(), {}, SPLITS))
    assert "has no boxes" in by["image-103"].text
    assert "val split" in by["image-103"].text


def test_class_chunk_medians_each_computed_separately():
    """Median width 30, height 40, area 0.09 % (box 1's area): three
    different boxes, and the text says they are not one real box."""
    by = chunks_by_id(la.coco_chunks(tiny_coco(), {}, SPLITS))
    text = by["class-resistor"].text
    assert "median width 30.0 px" in text
    assert "median height 40.0 px" in text
    assert "median area 0.090 %" in text
    assert "calculated separately" in text
    assert "do not describe one real box" in text
    assert "box accuracy was not measured" in text


def test_real_resistor_medians_match_annotations():
    """The resistor chunk's medians equal a fresh computation from the raw
    bboxes in annotations.json (Q4 truth)."""
    coco = at.load_json(at.COCO_PATH)
    res_id = next(
        c["id"] for c in coco["categories"] if c["name"] == "resistor"
    )
    imgs = {i["id"]: i for i in coco["images"]}
    boxes = [
        (a["bbox"], imgs[a["image_id"]])
        for a in coco["annotations"]
        if a["category_id"] == res_id
    ]
    w = statistics.median(b[2] for b, _ in boxes)
    h = statistics.median(b[3] for b, _ in boxes)
    by = chunks_by_id(la.coco_chunks(coco, {}, at.load_json(at.SPLITS_PATH)))
    text = by["class-resistor"].text
    assert (
        abs(float(text.split("median width ")[1].split(" px")[0]) - w) <= 0.1
    )
    assert (
        abs(float(text.split("median height ")[1].split(" px")[0]) - h) <= 0.1
    )


# ---------------------------------------------------------- metrics chunks
def test_run_summary_uses_last_is_best_not_plain_max():
    """A warm-up epoch with a higher score is not the best epoch."""
    rows = [
        metric_row(1, 0.9, False),
        metric_row(6, 0.5, True),
        metric_row(9, 0.6, True),
        metric_row(10, 0.55, False),
    ]
    chunk = la.run_summary_chunk(rows, {})
    assert chunk.meta["epoch"] == 9
    assert "0.6000 at epoch 9" in chunk.text
    assert "Best validation score (select_ap" in chunk.text


def test_schema1_metrics_are_refused(tmp_path):
    """Lines without select_ap (schema 1) give a clear error."""
    p = tmp_path / "m.jsonl"
    p.write_text('{"epoch": 1, "val_loss": 0.4}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="select_ap"):
        la.load_metrics(p)


def test_stop_sentence_from_metrics_and_config_only():
    """Early stop: last - best == patience, before the limit; the limit
    case and an unknown reason are worded differently."""
    rows = [metric_row(e, 0.5, e == 4) for e in range(1, 15)]
    cfg = {"settings": {"epochs": 100, "early_stopping": True},
           "constants": {"es_patience": 10}}  # fmt: skip
    text = la.stop_sentence(rows, cfg)
    assert "stopped after epoch 14: 10 epochs" in text
    assert "best epoch 4" in text and "100-epoch limit" in text
    limit = {"settings": {"epochs": 14}, "constants": {}}
    assert "at the 14-epoch limit" in la.stop_sentence(rows, limit)
    assert la.stop_sentence(rows, {}) == " Training stopped after epoch 14."


def test_trend_says_up_and_down_and_names_the_warmup_score():
    """Shape and overall direction; warm-up best is marked as ignored."""
    assert la.direction([1, 2, 3]) == "rose steadily"
    assert la.direction([3, 1, 2, 0]) == "went up and down (falling overall)"
    rows = [metric_row(e, s, e == 6) for e, s in
            [(1, 0.4), (2, 0.7), (3, 0.5), (6, 0.6)]]  # fmt: skip
    for r, loss in zip(rows, [0.5, 0.4, 0.6, 0.45], strict=True):
        r["val_loss"] = loss
    text = la.trend_sentence(rows, warmup=5)
    assert "validation loss went up and down" in text
    assert "lowest 0.4000 at epoch 2" in text
    assert "warm-up epochs 1-5 was 0.7000 at epoch 2" in text
    assert "does not count" in text


def test_real_run_summary_has_no_training_log_quote():
    """The real summary is built from metrics.jsonl and run_config.json:
    stop after epoch 28, 10 epochs after the best epoch 18."""
    rows = la.load_metrics(la.METRICS_PATH)
    cfg = la.at.load_json(la.RUN_CONFIG_PATH)
    text = la.run_summary_chunk(rows, cfg).text
    assert "early stop: best epoch" not in text
    assert "Training stopped after epoch 28: 10 epochs" in text
    assert "best epoch 18" in text


def test_real_metrics_summary_is_epoch_18():
    """On the real metrics log the best validation score is at epoch 18."""
    rows = la.load_metrics(la.METRICS_PATH)
    assert len(rows) == 28 and la.best_row(rows)["epoch"] == 18


# --------------------------------------------------------------- retrieval
def hit(cid: str, sim: float, kind: str = "image") -> la.Hit:
    """A Hit with only the fields merge_hits needs."""
    return la.Hit(cid, "t", {"kind": kind}, sim, "semantic")


def test_merge_hits_puts_named_images_first_without_duplicates():
    """Named image takes a detail place; the same chunk is not repeated."""
    named = [la.Hit("image-7", "t", {"kind": "image"}, 0.1, "named image")]
    detail = [hit("image-7", 0.9), hit("epoch-3", 0.8), hit("image-2", 0.7)]
    summary = [hit("overview", 0.6, "overview"), hit("class-a", 0.5, "class")]
    out = la.merge_hits(summary, detail, named)
    assert [h.id for h in out] == ["epoch-3", "overview", "class-a", "image-7"]


def test_named_images_finds_ids_and_file_names():
    """Ids written alone or as file-name prefixes; unknown ids ignored."""
    q = "Look at 4322733_amstrad_gx4000_pcb.jpg and image 99999 and 123456"
    assert la.named_images(q, {4322733, 123456}) == [4322733, 123456]


def test_store_round_trip_two_summary_two_detail(tmp_path):
    """ChromaDB store with fake vectors: 4 hits, 2 per group, named image
    fetched by metadata, similarities between -1 and 1."""
    rows = [metric_row(e, 0.4 + e / 100, e == 3) for e in range(1, 5)]
    chunks = la.coco_chunks(tiny_coco(), {}, SPLITS) + la.metrics_chunks(
        rows, {}
    )
    store = la.build_store(chunks, FakeEmbedder(), tmp_path / "db")
    hits = la.retrieve(
        store, "How big is a typical resistor box in image 103?"
    )
    groups = [h.meta["group"] for h in hits]
    assert len(hits) == 4 and groups.count("summary") == 2
    assert "image-103" in [h.id for h in hits]
    assert all(-1.0 <= h.similarity <= 1.0 for h in hits)
    reopened = la.load_store(FakeEmbedder(), tmp_path / "db")
    assert reopened.collection.count() == len(chunks)
    assert reopened.image_ids == {101, 102, 103}
    assert reopened.epoch_ids == {e: f"epoch-r-{e}" for e in range(1, 5)}
    ep = la.retrieve(reopened, "What was the val loss at epoch 3?")
    assert ("epoch-r-3", "named epoch") in [(h.id, h.via) for h in ep]


def test_named_epochs_needs_the_word_epoch():
    """'epoch 7' is found; bare numbers and unknown epochs are not."""
    known = set(range(1, 29))
    assert la.named_epochs("Val loss at Epoch 7 and epoch 12?", known) == [
        7,
        12,
    ]
    assert la.named_epochs("in which epoch? top 4 of 28", known) == []
    assert la.named_epochs("epoch 99", known) == []
    assert la.named_epochs("Compare epochs 6 and 18.", known) == [6, 18]
    assert la.named_epochs("epochs 6, 7 or 8 vs epoch 20", known) == [
        6,
        7,
        8,
        20,
    ]


def test_image_without_small_boxes_says_size_check_passed():
    """A 300 x 300 px box on a 1000 x 1000 image is not small."""
    img = {"id": 7, "file_name": "7.jpg", "width": 1000, "height": 1000}
    row = {"class": "connector", "width_px": 300, "height_px": 300,
           "area_frac": 0.09, "score": None}  # fmt: skip
    text = la.image_chunk(img, [row], "train").text
    assert "Size check passed." in text and "Suspiciously" not in text


def test_too_long_chunk_stops_the_build(tmp_path):
    """A chunk longer than the model's token limit raises ValueError."""
    chunks = la.coco_chunks(tiny_coco(), {}, SPLITS)
    with pytest.raises(ValueError, match="over 5 tokens"):
        la.build_store(chunks, FakeEmbedder(max_tokens=5), tmp_path / "db")


def test_retrieval_log_has_rank_similarity_and_full_text(tmp_path):
    """The log block holds time, query, rank, id, type, score, text."""
    h = la.Hit(
        "class-x",
        "full chunk text here",
        {"kind": "class"},
        0.8123,
        "semantic",
    )
    block = la.format_retrieval("q?", [h], "test", datetime(2026, 1, 2, 3, 4))
    assert "2026-01-02 03:04:00" in block and "Query: q?" in block
    assert "[C1] rank 1 | id class-x | type class | similarity 0.812" in block
    assert "full chunk text here" in block
    path = tmp_path / "logs" / "retrieval.log"
    la.log_retrieval("q?", [h], "test", path)
    la.log_retrieval("q2?", [h], "test", path)
    assert path.read_text(encoding="utf-8").count("Query:") == 2


def test_overview_lists_images_without_boxes():
    """Tiny set: image 103 is listed; real set: the list has as many ids
    as class_distribution counts images without boxes."""
    by = chunks_by_id(la.coco_chunks(tiny_coco(), {}, SPLITS))
    assert "1 images have no boxes (image ids: 103)" in by["overview"].text
    coco = at.load_json(at.COCO_PATH)
    text = la.overview_chunk(coco, at.load_json(at.SPLITS_PATH)).text
    ids = text.split("(image ids: ")[1].split(")")[0].split(", ")
    assert len(ids) == at.class_distribution(coco)["images_without_boxes"]


def test_warmup_epochs_say_they_cannot_be_best():
    """Epochs up to the warm-up limit carry the note; later ones do not."""
    rows = [metric_row(e, 0.5, e == 6) for e in (1, 5, 6)]
    cfg = {"constants": {"warmup_epochs": 5}}
    chunks = la.metrics_chunks(rows, cfg)
    notes = ["Warm-up epoch" in c.text for c in chunks[1:]]
    assert notes == [True, True, False]
