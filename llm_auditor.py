"""Phase 3: LLM auditor for the PCB dataset (RAG + tool calling).

Reads annotations.json (COCO) and results/phase2/metrics.jsonl, turns them
into short English chunks, embeds the chunks with bge-small-en-v1.5 and
stores them in ChromaDB. A question retrieves 4 chunks (2 summary + 2
detail; an image or epoch named in the question is fetched directly);
every retrieval is appended to logs/retrieval.log. The model (Groq, with
OpenRouter as the fallback) answers from those chunks and may call the
two tools in auditor_tools.py (small boxes, class distribution).

Commands (run from the project root):
    python llm_auditor.py ingest             build the vector store
    python llm_auditor.py retrieve "<q>"     show the 4 chunks for a question
    python llm_auditor.py retrieve --demo    the same for the 4 demo questions
    python llm_auditor.py ask "<q>"          answer with retrieval + tools
    python llm_auditor.py ask "<q>" --force-fail groq   test the fallback
    python llm_auditor.py demo               4 demo questions, checked and
                                             logged in results/phase3/
    python llm_auditor.py demo --force-fail groq    same, Groq made to fail
    python llm_auditor.py demo --cached      replay the saved answers
    python llm_auditor.py questions "<q1>" "<q2>"   extra questions, logged
                                             in their own file, unchecked
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import auditor_tools as at

# ===================================================================== config
ROOT = Path(__file__).resolve().parent
COCO_PATH = at.COCO_PATH
SCORES_PATH = at.SCORES_PATH
SPLITS_PATH = at.SPLITS_PATH
METRICS_PATH = ROOT / "results" / "phase2" / "metrics.jsonl"
RUN_CONFIG_PATH = ROOT / "results" / "phase2" / "run_config.json"
CHROMA_DIR = ROOT / "chroma_db"
RETRIEVAL_LOG = ROOT / "logs" / "retrieval.log"
ENV_PATH = ROOT / ".env"
PHASE3_DIR = ROOT / "results" / "phase3"
DEMO_CACHE = PHASE3_DIR / "demo_cache.json"
DEMO_PAUSE_S = 20  # fixed pause between demo questions (owner, 2026-12-08)

COLLECTION = "pcb_audit"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 model card: prefix for short queries that look for passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
N_SUMMARY = 2  # retrieved summary chunks (overview, class, run summary)
N_DETAIL = 2  # retrieved detail chunks (one image or one epoch each)
SUMMARY_KINDS = ("overview", "class", "run_summary")
SPLIT_NAMES = ("train", "val", "test")
METRIC_CODES = ("IC", "CAP", "RES", "CON")
BOX_WARNING = (
    "Sizes come from automatic Grounding DINO boxes; box accuracy was not "
    "measured."
)
SMALL_RULE = (
    f"area < {100 * at.SMALL_AREA_FRAC:g} % of the image or "
    f"short side < {at.SMALL_SIDE_PX} px"
)

# From DECISIONS.md, "Label quality" (30-image hand-check, image level, on
# the final 4-class labels). Not stored in annotations.json.
HANDCHECK = {
    "connector": (54, 100),
    "capacitor": (70, 35),
    "resistor": (67, 31),
    "integrated circuit": (33, 12),
}

# LLM chain (DECISIONS.md, "LLM"): Groq first, OpenRouter as the fallback.
PROVIDERS = [
    {
        "name": "groq",
        "model": "openai/gpt-oss-120b",
        "base_url": "https://api.groq.com/openai/v1",
        "key": "GROQ_API_KEY",
        "extra": {"reasoning_effort": "low"},  # fewer tokens (8,000 / min)
        "max_tokens": 1000,
    },
    {
        "name": "openrouter",
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "base_url": "https://openrouter.ai/api/v1",
        "key": "OPENROUTER_API_KEY",
        # Nemotron writes longer answers: 1,000 cut a 17-image list.
        "max_tokens": 2500,
    },
]
FORCED_FAIL_MODEL = "forced-failure/model-does-not-exist"
LLM_TIMEOUT_S = 60
MAX_TOOL_ROUNDS = 2
MAX_ANSWER_TOKENS = 1000

DEMO_QUESTIONS = [
    "Are there suspiciously small bounding boxes, and in which images?",
    "Is the dataset class-imbalanced?",
    "What was the best validation score and in which epoch?",
    "How big is a typical resistor box?",
]


# ============================================================ data structures
@dataclass
class Chunk:
    """One piece of text for the vector store, with its metadata."""

    id: str
    text: str
    meta: dict[str, Any]  # kind, group, source (+ image_id / epoch ...)


@dataclass
class Hit:
    """One retrieved chunk with its cosine similarity to the question."""

    id: str
    text: str
    meta: dict[str, Any]
    similarity: float
    via: str  # "semantic" or "named image"


class Embedder(Protocol):
    """Anything that turns texts into normalized vectors and can count
    tokens (``max_tokens`` = the longest input the model reads whole)."""

    max_tokens: int

    def documents(self, texts: list[str]) -> list[list[float]]: ...

    def query(self, text: str) -> list[float]: ...

    def token_counts(self, texts: list[str]) -> list[int]: ...


# ============================================================ COCO -> chunks
def make_chunk(cid: str, text: str, kind: str, source: str, **meta) -> Chunk:
    """Build a Chunk; ``group`` is "summary" or "detail" from the kind."""
    group = "summary" if kind in SUMMARY_KINDS else "detail"
    return Chunk(
        cid, text, {"kind": kind, "group": group, "source": source, **meta}
    )


def split_lookup(splits: dict) -> dict[int, str]:
    """Map image id -> split name ("train", "val" or "test")."""
    return {i: name for name in SPLIT_NAMES for i in splits.get(name, [])}


def image_chunk(img: dict, rows: list[dict], split: str) -> Chunk:
    """One image: size, split, boxes per class, smallest box, DINO score.

    ``rows`` are this image's rows from ``auditor_tools.box_rows``.
    """
    head = (
        f"Image {img['id']} (file {img['file_name']}, {img['width']} x "
        f"{img['height']} px, {split} split)"
    )
    if not rows:
        text = f"{head} has no boxes: Grounding DINO drew no box on it."
    else:
        per = ", ".join(
            f"{c} {n}"
            for c, n in Counter(r["class"] for r in rows).most_common()
        )
        s = min(rows, key=lambda r: r["area_frac"])
        text = (
            f"{head} has {len(rows)} boxes: {per}. Smallest box: "
            f"{s['class']}, {s['width_px']:g} x {s['height_px']:g} px, "
            f"{100 * s['area_frac']:.3f} % of the image."
        )
        n_small = sum(at.is_small_box(r) for r in rows)
        text += (
            f" Suspiciously small boxes ({SMALL_RULE}): {n_small}."
            if n_small
            else " Size check passed."
        )
        scores = [r["score"] for r in rows if r["score"] is not None]
        if scores:
            text += f" Mean DINO score {statistics.mean(scores):.2f}."
    return make_chunk(
        f"image-{img['id']}",
        text,
        "image",
        "annotations.json",
        image_id=img["id"],
        file_name=img["file_name"],
        split=split,
    )


def size_medians(rows: list[dict]) -> tuple[float, float, float]:
    """Median width (px), median height (px) and median area (% of image),
    each calculated separately over ``rows``."""
    return (
        statistics.median(r["width_px"] for r in rows),
        statistics.median(r["height_px"] for r in rows),
        statistics.median(100 * r["area_frac"] for r in rows),
    )


def box_text(r: dict) -> str:
    """Short description of one box row: size, share, image."""
    return (
        f"{r['width_px']:g} x {r['height_px']:g} px "
        f"({100 * r['area_frac']:.3f} % of image {r['image_id']})"
    )


def class_chunk(
    name: str, rows: list[dict], n_images: int, n_boxes: int
) -> Chunk:
    """One class: counts, typical (median) box size, smallest and largest."""
    if not rows:
        return make_chunk(
            f"class-{name}",
            f"Class {name} has no boxes.",
            "class",
            "annotations.json",
            class_name=name,
        )
    mw, mh, ma = size_medians(rows)
    small = min(rows, key=lambda r: r["area_frac"])
    big = max(rows, key=lambda r: r["area_frac"])
    imgs = len({r["image_id"] for r in rows})
    text = (
        f"Class {name} (annotations.json): {len(rows)} boxes "
        f"({100 * len(rows) / n_boxes:.1f} % of all {n_boxes} boxes) in "
        f"{imgs} of {n_images} images. Typical (median) {name} box: "
        f"median width {mw:.1f} px, median height {mh:.1f} px, "
        f"median area {ma:.3f} % of the image. Each of these three "
        f"medians is calculated separately over all {len(rows)} {name} "
        f"boxes, so together they do not describe one real box. Sizes are "
        f"in pixels of the stored images (long side 1,024-2,048 px). "
        f"Smallest {name} box: {box_text(small)}; largest: {box_text(big)}. "
        f"{BOX_WARNING}"
    )
    return make_chunk(
        f"class-{name}", text, "class", "annotations.json", class_name=name
    )


def overview_chunk(coco: dict, splits: dict) -> Chunk:
    """Whole-dataset overview: counts, COCO info block, label warning."""
    dist = at.class_distribution(coco)
    counts = ", ".join(
        f"{k} {v['boxes']}" for k, v in dist["per_class"].items()
    )
    sizes = ", ".join(f"{s} {len(splits.get(s, []))}" for s in SPLIT_NAMES)
    check = "; ".join(f"{k} {p} % / {r} %" for k, (p, r) in HANDCHECK.items())
    boxed = {a["image_id"] for a in coco["annotations"]}
    empty = sorted(i["id"] for i in coco["images"] if i["id"] not in boxed)
    info = coco.get("info", {})
    text = (
        f"Dataset overview (annotations.json, COCO format): "
        f"{info.get('description', '')}, version {info.get('version', '')}, "
        f"created {str(info.get('date_created', ''))[:10]}. "
        f"{dist['images']} images, {dist['total_boxes']} boxes, "
        f"{len(dist['per_class'])} classes (class balance, boxes per class): "
        f"{counts}. "
        f"{len(empty)} images have no boxes (image ids: "
        f"{', '.join(map(str, empty)) or 'none'}). "
        f"Images per split: {sizes}. Label quality warning: the labels "
        f"come from Grounding DINO, not from people. A 30-image hand-check at "
        f"image level (recorded in DECISIONS.md, not in annotations.json) "
        f"found precision / recall: {check}. Many real parts, above all "
        f"integrated circuits, resistors and capacitors, have no box."
    )
    return make_chunk("overview", text, "overview", "annotations.json")


def coco_chunks(coco: dict, scores: dict, splits: dict) -> list[Chunk]:
    """All COCO chunks: 1 overview, 1 per class, 1 per image."""
    rows = at.box_rows(coco, scores)
    by_image: dict[int, list[dict]] = defaultdict(list)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_image[r["image_id"]].append(r)
        by_class[r["class"]].append(r)
    where = split_lookup(splits)
    n_images = len(coco["images"])
    chunks = [overview_chunk(coco, splits)]
    chunks += [
        class_chunk(c["name"], by_class[c["name"]], n_images, len(rows))
        for c in coco["categories"]
    ]
    chunks += [
        image_chunk(img, by_image[img["id"]], where.get(img["id"], "no"))
        for img in coco["images"]
    ]
    return chunks


# ======================================================= metrics -> chunks
def load_metrics(path: Path) -> list[dict]:
    """Read metrics.jsonl (schema 2). Schema-1 lines lack ``select_ap``."""
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or any("select_ap" not in r for r in rows):
        raise ValueError(f"{path}: needs schema-2 lines with select_ap")
    return rows


def per_code(values: dict) -> str:
    """Format a per-class dict such as {"IC": 0.2, ...} as text."""
    return ", ".join(f"{c} {values[c]:.3f}" for c in METRIC_CODES)


def epoch_chunk(row: dict, n_epochs: int, warmup: int = 0) -> Chunk:
    """One training epoch from metrics.jsonl; epochs up to ``warmup`` say
    that early stopping ignores them (worded without "best", so they do
    not attract questions about the best epoch)."""
    note = (
        f" Warm-up epoch: early stopping ignores epochs 1-{warmup}."
        if row["epoch"] <= warmup
        else ""
    )
    text = (
        f"Training run {row['run']} (seed {row['seed']}), epoch "
        f"{row['epoch']} of {n_epochs}: learning rate {row['lr']:g}, train "
        f"loss {row['train_loss']:.4f}, val loss {row['val_loss']:.4f}. "
        f"Validation AP per class: {per_code(row['val_ap'])}; macro AP "
        f"{row['val_macro_ap']:.4f}. Validation selection score (select_ap, "
        f"mean val AP of CAP, RES, CON) {row['select_ap']:.4f}; new best "
        f"epoch: {'yes' if row['is_best'] else 'no'}. Validation F1 at 0.5: "
        f"{per_code(row['val_f1'])}. Gradient norm {row['grad_norm']:.2f}."
        f"{note}"
    )
    return make_chunk(
        f"epoch-{row['run']}-{row['epoch']}",
        text,
        "epoch",
        "metrics.jsonl",
        epoch=row["epoch"],
        run=row["run"],
    )


def best_row(rows: list[dict]) -> dict:
    """The best epoch as training chose it: the last line marked is_best."""
    best = [r for r in rows if r["is_best"]]
    if not best:
        raise ValueError("no epoch is marked is_best")
    return best[-1]


def stop_sentence(rows: list[dict], cfg: dict) -> str:
    """Why training ended, worked out from metrics.jsonl (last and best
    epoch) and run_config.json (epoch limit, early stopping, patience)."""
    s, c = cfg.get("settings", {}), cfg.get("constants", {})
    last, best = rows[-1]["epoch"], best_row(rows)["epoch"]
    limit, patience = s.get("epochs"), c.get("es_patience")
    if limit and last >= limit:
        return f" Training stopped at the {limit}-epoch limit (epoch {last})."
    if s.get("early_stopping") and patience and last - best == patience:
        return (
            f" Training stopped after epoch {last}: {patience} epochs (the "
            f"early-stopping patience) passed after the best epoch {best} "
            f"without a new best, before the {limit}-epoch limit."
        )
    return f" Training stopped after epoch {last}."


def direction(values: list[float]) -> str:
    """Shape of a series: "rose steadily", "fell steadily", or "went up and
    down" plus the overall direction from the first to the last value."""
    steps = [b - a for a, b in zip(values[:-1], values[1:], strict=True)]
    if all(d >= 0 for d in steps):
        return "rose steadily"
    if all(d <= 0 for d in steps):
        return "fell steadily"
    overall = "falling" if values[-1] < values[0] else "rising"
    return f"went up and down ({overall} overall)"


def trend_sentence(rows: list[dict], warmup: int) -> str:
    """Whole-run trend: train loss, validation loss (lowest epoch),
    select_ap, and the highest warm-up score (ignored by the rule)."""
    first, last = rows[0], rows[-1]
    low = min(rows, key=lambda r: r["val_loss"])
    text = (
        f" Trend over all epochs: train loss "
        f"{direction([r['train_loss'] for r in rows])} from "
        f"{first['train_loss']:.4f} to {last['train_loss']:.4f}; validation "
        f"loss {direction([r['val_loss'] for r in rows])}: epoch "
        f"{first['epoch']} {first['val_loss']:.4f}, lowest "
        f"{low['val_loss']:.4f} at epoch {low['epoch']}, epoch "
        f"{last['epoch']} {last['val_loss']:.4f}; select_ap "
        f"{direction([r['select_ap'] for r in rows])}."
    )
    warm = [r for r in rows if r["epoch"] <= warmup]
    if warm:
        w = max(warm, key=lambda r: r["select_ap"])
        text += (
            f" The highest select_ap in the warm-up epochs 1-{warmup} was "
            f"{w['select_ap']:.4f} at epoch {w['epoch']}; the selection rule "
            f"ignores warm-up epochs, so it does not count."
        )
    return text


def run_summary_chunk(rows: list[dict], cfg: dict) -> Chunk:
    """Run summary: best validation score (select_ap) and its epoch, why
    training stopped, and the whole-run trend."""
    b, c = best_row(rows), cfg.get("constants", {})
    stop = stop_sentence(rows, cfg) + trend_sentence(
        rows, int(c.get("warmup_epochs") or 0)
    )
    news = ", ".join(str(r["epoch"]) for r in rows if r["is_best"])
    text = (
        f"Training run summary for {b['run']} (results/phase2/metrics.jsonl,"
        f" {len(rows)} epochs logged, seed {b['seed']}). Best validation "
        f"score (select_ap, the mean validation AP of CAP, RES and CON, used "
        f"to pick the saved model best.pt): {b['select_ap']:.4f} at epoch "
        f"{b['epoch']}, the last epoch marked is_best. At epoch {b['epoch']}:"
        f" validation AP {per_code(b['val_ap'])}; val loss "
        f"{b['val_loss']:.4f}; train loss {b['train_loss']:.4f}. Epochs that "
        f"set a new best: {news}. Selection rule (run_config.json): early "
        f"stopping on select_ap, patience {c.get('es_patience')} epochs, "
        f"minimum gain {c.get('min_ap_gain')}, first "
        f"{c.get('warmup_epochs')} epochs ignored as warm-up; the LR "
        f"scheduler watches {c.get('scheduler_watches')}.{stop}"
    )
    return make_chunk(
        f"run-summary-{b['run']}",
        text,
        "run_summary",
        "metrics.jsonl",
        run=b["run"],
        epoch=b["epoch"],
    )


def metrics_chunks(rows: list[dict], cfg: dict) -> list[Chunk]:
    """All metrics chunks: 1 run summary plus 1 per epoch."""
    warmup = int(cfg.get("constants", {}).get("warmup_epochs") or 0)
    return [run_summary_chunk(rows, cfg)] + [
        epoch_chunk(r, len(rows), warmup) for r in rows
    ]


def load_all_chunks() -> list[Chunk]:
    """Read the project files and build every chunk."""
    coco = at.load_json(COCO_PATH)
    scores = at.load_json(SCORES_PATH) if SCORES_PATH.exists() else {}
    splits = at.load_json(SPLITS_PATH)
    rows = load_metrics(METRICS_PATH)
    cfg = at.load_json(RUN_CONFIG_PATH) if RUN_CONFIG_PATH.exists() else {}
    return coco_chunks(coco, scores, splits) + metrics_chunks(rows, cfg)


# ============================================================ vector store
class BgeEmbedder:
    """bge-small-en-v1.5 via sentence-transformers (GPU if available)."""

    def __init__(self, name: str = EMBED_MODEL) -> None:
        """Load the model, from the local cache first if it is there."""
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = SentenceTransformer(
                name, device=device, local_files_only=True
            )
        except (OSError, ValueError):  # not cached yet: download once
            self.model = SentenceTransformer(name, device=device)
        self.max_tokens = int(self.model.max_seq_length)  # 512 for bge-small

    def token_counts(self, texts: list[str]) -> list[int]:
        """Tokens per text as the model counts them (incl. [CLS]/[SEP])."""
        return [len(ids) for ids in self.model.tokenizer(texts)["input_ids"]]

    def documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunk texts (normalized, so dot product = cosine)."""
        return self.model.encode(
            texts, batch_size=32, normalize_embeddings=True
        ).tolist()

    def query(self, text: str) -> list[float]:
        """Embed a question with the bge query prefix."""
        return self.model.encode(
            [QUERY_PREFIX + text], normalize_embeddings=True
        )[0].tolist()


@dataclass
class Store:
    """The ChromaDB collection, the embedder, the known image ids and the
    epoch -> chunk id map (for questions that name an image or epoch)."""

    collection: Any
    embedder: Embedder
    image_ids: set[int]
    epoch_ids: dict[int, str]


def open_client(path: Path) -> Any:
    """A persistent ChromaDB client with telemetry switched off."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str(path), settings=Settings(anonymized_telemetry=False)
    )


def check_lengths(chunks: list[Chunk], embedder: Embedder) -> int:
    """Stop if a chunk has more tokens than the model reads (it would be
    cut silently); returns the largest token count."""
    counts = embedder.token_counts([c.text for c in chunks])
    too_long = [
        (c.id, n)
        for c, n in zip(chunks, counts, strict=True)
        if n > embedder.max_tokens
    ]
    if too_long:
        raise ValueError(
            f"chunks over {embedder.max_tokens} tokens: {too_long}"
        )
    return max(counts)


def build_store(
    chunks: list[Chunk], embedder: Embedder, path: Path = CHROMA_DIR
) -> Store:
    """(Re)create the collection from scratch and add every chunk (after
    checking that none is too long for the embedding model)."""
    check_lengths(chunks, embedder)
    client = open_client(path)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    col.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.meta for c in chunks],
        embeddings=embedder.documents([c.text for c in chunks]),
    )
    metas = [c.meta for c in chunks]
    return Store(
        col,
        embedder,
        image_ids_of(metas),
        epoch_ids_of([c.id for c in chunks], metas),
    )


def image_ids_of(metas: list[dict]) -> set[int]:
    """Image ids that have an image chunk."""
    return {m["image_id"] for m in metas if m["kind"] == "image"}


def epoch_ids_of(ids: list[str], metas: list[dict]) -> dict[int, str]:
    """Map epoch number -> chunk id for the epoch chunks."""
    return {
        m["epoch"]: i
        for i, m in zip(ids, metas, strict=True)
        if m["kind"] == "epoch"
    }


def load_store(embedder: Embedder, path: Path = CHROMA_DIR) -> Store:
    """Open the stored collection; build it first if it is missing."""
    client = open_client(path)
    if COLLECTION not in [c.name for c in client.list_collections()]:
        print("vector store missing: building it now (same as `ingest`)")
        return build_store(load_all_chunks(), embedder, path)
    col = client.get_collection(COLLECTION, embedding_function=None)
    got = col.get(where={"group": "detail"}, include=["metadatas"])
    return Store(
        col,
        embedder,
        image_ids_of(got["metadatas"]),
        epoch_ids_of(got["ids"], got["metadatas"]),
    )


# =============================================================== retrieval
def query_group(
    store: Store, qvec: list[float], group: str, n: int
) -> list[Hit]:
    """Top ``n`` chunks of one group ("summary" or "detail")."""
    res = store.collection.query(
        query_embeddings=[qvec],
        n_results=n,
        where={"group": group},
        include=["documents", "metadatas", "distances"],
    )
    return [
        Hit(i, d, m, 1.0 - dist, "semantic")
        for i, d, m, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        )
    ]


def named_images(question: str, known: set[int]) -> list[int]:
    """Image ids written in the question (a file name starts with its id)."""
    found = [int(t) for t in re.findall(r"\d{3,}", question)]
    return list(dict.fromkeys(i for i in found if i in known))


EPOCH_RE = re.compile(
    r"\bepochs?\s+(\d+(?:\s*(?:,|and|&|or|vs\.?|versus)\s*\d+)*)",
    flags=re.IGNORECASE,
)


def named_epochs(question: str, known: set[int]) -> list[int]:
    """Epoch numbers after the word "epoch(s)", including lists such as
    "epochs 6 and 18" or "epochs 6, 7 or 8" (known epochs only)."""
    found = [
        int(n)
        for m in EPOCH_RE.finditer(question)
        for n in re.findall(r"\d+", m.group(1))
    ]
    return list(dict.fromkeys(e for e in found if e in known))


def fetch_named(
    store: Store, ids: list[str], qvec: list[float], via: str
) -> list[Hit]:
    """Chunks fetched by chunk id (metadata path, not similarity search)."""
    if not ids:
        return []
    res = store.collection.get(
        ids=ids,
        include=["documents", "metadatas", "embeddings"],
    )
    return [
        Hit(
            i,
            d,
            m,
            float(sum(a * b for a, b in zip(qvec, e, strict=True))),
            via,
        )
        for i, d, m, e in zip(
            res["ids"],
            res["documents"],
            res["metadatas"],
            res["embeddings"],
            strict=True,
        )
    ]


def merge_hits(
    summary: list[Hit],
    detail: list[Hit],
    named: list[Hit],
    n_detail: int = N_DETAIL,
) -> list[Hit]:
    """Summary hits + detail hits (named chunks first, no duplicates),
    detail capped at ``n_detail``; sorted by similarity, best first."""
    seen = {h.id for h in named}
    details = (named + [h for h in detail if h.id not in seen])[:n_detail]
    return sorted(summary + details, key=lambda h: h.similarity, reverse=True)


def retrieve(store: Store, question: str) -> list[Hit]:
    """The 4 chunks for a question: 2 summary + 2 detail."""
    qvec = store.embedder.query(question)
    images = [f"image-{i}" for i in named_images(question, store.image_ids)]
    epochs = [
        store.epoch_ids[e]
        for e in named_epochs(question, set(store.epoch_ids))
    ]
    named = (
        fetch_named(store, images, qvec, "named image")
        + fetch_named(store, epochs, qvec, "named epoch")
    )[:N_DETAIL]
    summary = query_group(store, qvec, "summary", N_SUMMARY)
    detail = query_group(store, qvec, "detail", N_DETAIL + len(named))
    return merge_hits(summary, detail, named)


# ========================================================== retrieval log
def format_retrieval(
    question: str, hits: list[Hit], source: str, when: datetime
) -> str:
    """Readable log block: time, query, then each chunk in full."""
    lines = [
        f"==== {when:%Y-%m-%d %H:%M:%S} | source: {source}",
        f"Query: {question}",
    ]
    for rank, h in enumerate(hits, 1):
        lines.append(
            f"[C{rank}] rank {rank} | id {h.id} | type "
            f"{h.meta['kind']} | similarity {h.similarity:.3f} | "
            f"via {h.via}"
        )
        lines.append(f"     {h.text}")
    return "\n".join(lines) + "\n\n"


def log_retrieval(
    question: str, hits: list[Hit], source: str, path: Path = RETRIEVAL_LOG
) -> None:
    """Append one retrieval to the log file (UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(format_retrieval(question, hits, source, datetime.now()))


# ================================================================ LLM tools
class ModelError(Exception):
    """The model's reply cannot be used (empty answer, unknown tool name,
    unreadable arguments); the question restarts on the next model."""


class ToolArgError(ValueError):
    """A tool argument has a bad value; the message goes back to the model
    as the tool result so it can correct the call."""


@dataclass
class ToolContext:
    """The data the tools read, loaded once per session."""

    coco: dict
    scores: dict
    splits: dict


def load_tool_context() -> ToolContext:
    """Read annotations.json, the DINO scores and splits.json."""
    scores = at.load_json(SCORES_PATH) if SCORES_PATH.exists() else {}
    return ToolContext(
        at.load_json(COCO_PATH), scores, at.load_json(SPLITS_PATH)
    )


def tool_specs() -> list[dict]:
    """OpenAI-style definitions of the two tools the model may call."""
    small = {
        "type": "object",
        "properties": {
            "max_area_frac": {
                "type": "number",
                "description": "box area / image area limit, default "
                f"{at.SMALL_AREA_FRAC}",
            },
            "min_side_px": {
                "type": "number",
                "description": f"short-side limit in px, default "
                f"{at.SMALL_SIDE_PX}",
            },
        },
        "required": [],
    }
    split = {"type": "string", "enum": ["all", *SPLIT_NAMES]}
    dist = {"type": "object", "properties": {"split": split}, "required": []}
    return [
        {"type": "function", "function": {
            "name": "find_small_boxes", "parameters": small,
            "description": "Compute every box's area from annotations.json "
            "and list suspiciously small boxes and the images they are in."}},
        {"type": "function", "function": {
            "name": "class_distribution", "parameters": dist,
            "description": "Count boxes and images per class in "
            "annotations.json and give the class imbalance ratio, for all "
            "images or one split."}},
    ]  # fmt: skip


def number_arg(
    args: dict, name: str, default: float, low: float, high: float
) -> float:
    """Read one numeric argument and check its range."""
    value = args.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolArgError(f"{name} must be a number")
    if not low < value <= high:
        raise ToolArgError(f"{name} must be in ({low}, {high}]")
    return float(value)


def compact_boxes(result: dict) -> dict:
    """find_small_boxes result with shorter box rows (fewer tokens)."""
    boxes = [
        {"image_id": b["image_id"], "class": b["class"],
         "w_px": b["width_px"], "h_px": b["height_px"],
         "area_pct": round(100 * b["area_frac"], 3)}
        for b in result["boxes"]
    ]  # fmt: skip
    return {**result, "boxes": boxes}


def small_boxes_tool(args: dict, ctx: ToolContext) -> dict:
    """Run find_small_boxes with checked arguments."""
    unknown = set(args) - {"max_area_frac", "min_side_px"}
    if unknown:
        raise ToolArgError(f"unknown arguments {sorted(unknown)}")
    frac = number_arg(args, "max_area_frac", at.SMALL_AREA_FRAC, 0, 0.05)
    side = number_arg(args, "min_side_px", at.SMALL_SIDE_PX, 0, 256)
    return compact_boxes(at.find_small_boxes(ctx.coco, ctx.scores, frac, side))


def distribution_tool(args: dict, ctx: ToolContext) -> dict:
    """Run class_distribution with a checked split."""
    unknown = set(args) - {"split"}
    if unknown:
        raise ToolArgError(f"unknown arguments {sorted(unknown)}")
    split = args.get("split", "all")
    if split not in ("all", *SPLIT_NAMES):
        raise ToolArgError(f"split must be one of all, {SPLIT_NAMES}")
    return at.class_distribution(ctx.coco, ctx.splits, split)


TOOLS = {
    "find_small_boxes": small_boxes_tool,
    "class_distribution": distribution_tool,
}


def run_tool(name: str, raw_args: str | None, ctx: ToolContext) -> dict:
    """Run one tool call from the model.

    Unknown tool or unreadable arguments raise ModelError; a bad value
    returns {"error": ...} so the model can correct it.
    """
    if name not in TOOLS:
        raise ModelError(f"unknown tool {name!r}")
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as err:
        raise ModelError(f"unreadable arguments for {name}") from err
    if not isinstance(args, dict):
        raise ModelError(f"arguments for {name} are not a JSON object")
    try:
        return TOOLS[name](args, ctx)
    except ToolArgError as err:
        return {"error": str(err)}


# ============================================================ LLM prompting
SYSTEM_PROMPT = (
    """You audit a PCB component dataset: a COCO JSON file whose \
boxes were drawn automatically by Grounding DINO, and the training log of a \
small CNN trained on it.
Rules:
1. Questions about suspiciously small boxes: you must call \
find_small_boxes. Questions about class counts or class imbalance: you must \
call class_distribution. Call the tool even if a chunk already shows counts: \
chunks are summaries, the tool gives the exact numbers and the imbalance \
ratio. For every other question do not call a tool; answer only from the \
context chunks.
2. Use only numbers and facts that the context chunks or tool results \
state directly. Never invent or guess. If neither has the answer, say it is \
not in the data. A file name tells what the photo shows (for example the \
device a board comes from), not how or with what the photo was taken.
3. Cite every source in plain square brackets: a chunk as [C1], [C2], \
[C3] or [C4], a tool result as [tool: <name>].
4. Some chunks carry a warning: the class chunks end with \""""
    + BOX_WARNING
    + """\", and the dataset overview has a "Label quality warning" \
(labels from Grounding DINO, hand-check precision / recall). If you use a \
chunk that carries a warning, repeat that warning briefly in your answer \
and cite the chunk.
5. When asked which images, list every image the tool returned (all of \
them). Only if that is impossible, say clearly that your list is partial.
6. Only the classes in the chunks and tool results are labelled. If asked \
about any other kind of part, say that the dataset does not label that \
class, so the data cannot tell whether the boards have it. Never say the \
boards have none.
7. Be short: a few sentences, plus a list where one is asked for."""
)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    """System rules plus one user message with the numbered chunks."""
    context = "\n".join(
        f"[C{n}] ({h.id}, similarity {h.similarity:.2f}) {h.text}"
        for n, h in enumerate(hits, 1)
    )
    user = f"Context chunks:\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ============================================================== LLM chain
@dataclass
class Answer:
    """One answered question with everything needed to log or show it."""

    question: str
    text: str
    provider: str
    model: str
    hits: list[Hit]
    tool_calls: list[dict]  # name, arguments, result
    attempts: list[dict]  # provider, model, outcome, seconds
    usage: dict[str, int]  # prompt / completion tokens, summed
    seconds: float


def read_keys(names: list[str], env_path: Path = ENV_PATH) -> dict:
    """API keys from the environment or .env (values are never printed)."""
    from dotenv import dotenv_values

    file_keys = dotenv_values(env_path) if env_path.exists() else {}
    return {n: os.environ.get(n) or file_keys.get(n) for n in names}


def make_clients(keys: dict, providers: list[dict] = PROVIDERS) -> dict:
    """One OpenAI-compatible client per provider (None if its key is
    missing). No SDK retries: a failure moves on to the next model."""
    from openai import OpenAI

    return {
        p["name"]: OpenAI(api_key=keys[p["key"]], base_url=p["base_url"],
                          timeout=LLM_TIMEOUT_S, max_retries=0)
        if keys.get(p["key"]) else None
        for p in providers
    }  # fmt: skip


def chat(
    client: Any,
    provider: dict,
    messages: list[dict],
    usage: dict,
    tool_choice: str = "auto",
) -> Any:
    """One chat call with the tools; adds the token usage to ``usage`` and
    returns the first choice (message + finish_reason)."""
    resp = client.chat.completions.create(
        model=provider["model"], messages=messages, tools=tool_specs(),
        tool_choice=tool_choice, temperature=0,
        max_tokens=provider.get("max_tokens", MAX_ANSWER_TOKENS),
        **provider.get("extra", {}),
    )  # fmt: skip
    if getattr(resp, "usage", None):
        usage["prompt"] += resp.usage.prompt_tokens or 0
        usage["completion"] += resp.usage.completion_tokens or 0
    if not resp.choices:
        raise ModelError("no choices in the reply")
    return resp.choices[0]


def tool_round(
    message: Any, messages: list[dict], ctx: ToolContext, calls: list[dict]
) -> None:
    """Run the tool calls of one reply and append them to the chat."""
    messages.append({
        "role": "assistant", "content": message.content or "",
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {
                "name": c.function.name, "arguments": c.function.arguments}}
            for c in message.tool_calls],
    })  # fmt: skip
    for c in message.tool_calls:
        result = run_tool(c.function.name, c.function.arguments, ctx)
        calls.append({"name": c.function.name,
                      "arguments": c.function.arguments or "{}",
                      "result": result})  # fmt: skip
        messages.append({"role": "tool", "tool_call_id": c.id,
                         "content": json.dumps(result)})  # fmt: skip


def final_text(choice: Any) -> str:
    """The answer text. An empty answer or one cut at the token limit
    (finish_reason "length") is a model failure. Lenticular brackets (some
    models cite as 【C1】) are shown as square brackets."""
    text = (choice.message.content or "").strip()
    if not text:
        raise ModelError("empty answer")
    if getattr(choice, "finish_reason", None) == "length":
        raise ModelError("answer cut at the token limit")
    return text.replace("【", "[").replace("】", "]")


def run_on_provider(
    client: Any, provider: dict, messages: list[dict], ctx: ToolContext
) -> tuple[str, list[dict], dict]:
    """The tool loop on one model: at most MAX_TOOL_ROUNDS rounds of tool
    calls, then one more call that may not use tools."""
    usage, calls = {"prompt": 0, "completion": 0}, []
    for _ in range(MAX_TOOL_ROUNDS):
        choice = chat(client, provider, messages, usage)
        if not choice.message.tool_calls:
            return final_text(choice), calls, usage
        tool_round(choice.message, messages, ctx, calls)
    choice = chat(client, provider, messages, usage, tool_choice="none")
    return final_text(choice), calls, usage


def short_error(err: Exception) -> str:
    """Error type and the first 160 characters (never contains a key)."""
    return f"{type(err).__name__}: {str(err)[:160]}"


def try_provider(
    client: Any,
    provider: dict,
    messages: list[dict],
    ctx: ToolContext,
    attempts: list[dict],
) -> tuple | None:
    """Run the question on one model; record the attempt. Returns
    (text, calls, usage) or None if this model failed."""
    import openai

    start = time.perf_counter()
    entry = {"provider": provider["name"], "model": provider["model"]}
    try:
        result = run_on_provider(client, provider, list(messages), ctx)
        entry["outcome"] = "ok"
    except (openai.APIError, ModelError) as err:
        result, entry["outcome"] = None, short_error(err)
    entry["seconds"] = round(time.perf_counter() - start, 2)
    attempts.append(entry)
    return result


# ========================================================= no-LLM fallback
NO_LLM = "none"  # Answer.provider when every model failed
SMALL_WORDS = re.compile(r"\b(small|smallest|tiny|suspicious\w*)\b", re.I)
COUNT_WORDS = re.compile(
    r"\b(imbalanc\w*|balance\w*|distribution|how many|counts?|per class)\b",
    re.I,
)
SUBJECT_WORDS = re.compile(r"\b(box|boxes|class|classes|label\w*)\b", re.I)


def direct_tool(question: str) -> tuple[str, dict] | None:
    """Which tool a question asks for, by simple keywords, for use when no
    model can answer: small boxes, or class counts / imbalance (with a
    split if one is named). None if neither fits."""
    if SMALL_WORDS.search(question) and SUBJECT_WORDS.search(question):
        return "find_small_boxes", {}
    if COUNT_WORDS.search(question) and SUBJECT_WORDS.search(question):
        split = next(
            (s for s in SPLIT_NAMES if re.search(rf"\b{s}\b", question, re.I)),
            "all",
        )
        return "class_distribution", {"split": split}  # fmt: skip
    return None


def describe_result(name: str, r: dict) -> str:
    """A tool result as plain sentences (no model involved)."""
    if name == "find_small_boxes":
        images = "; ".join(f"{i['file_name']} ({i['flagged_boxes']})"
                           for i in r["images"])  # fmt: skip
        return (f"[tool: find_small_boxes] {r['flagged_boxes']} suspiciously "
                f"small boxes ({r['rule']}) in {r['flagged_images']} images: "
                f"{images}.")  # fmt: skip
    classes = ", ".join(
        f"{k} {v['boxes']} boxes ({100 * v['box_share']:.1f} %)"
        for k, v in r["per_class"].items()
    )
    return (f"[tool: class_distribution] {r['split']} images: {classes}; "
            f"imbalance ratio {r['imbalance_ratio']}.")  # fmt: skip


def no_llm_answer(
    question: str,
    hits: list[Hit],
    ctx: ToolContext,
    attempts: list[dict],
    seconds: float,
) -> Answer:
    """Used only after every model failed: the retrieved chunks, plus the
    matching tool's result if the question asks for one, with a clear note
    that no AI model wrote this answer."""
    lines = [
        "AI model unavailable: every model failed (see the attempts). "
        "Showing the data directly, without an AI-written answer."
    ]
    calls = []
    match = direct_tool(question)
    if match:
        name, args = match
        result = TOOLS[name](args, ctx)
        calls.append(
            {"name": name, "arguments": json.dumps(args), "result": result}
        )
        lines.append(describe_result(name, result))
    lines.append("The most relevant chunks [C1]-[C4] are listed with this "
                 "answer.")  # fmt: skip
    return Answer(question, "\n\n".join(lines), NO_LLM, "no AI model", hits,
                  calls, attempts, {"prompt": 0, "completion": 0},
                  seconds)  # fmt: skip


def answer_question(
    question: str,
    hits: list[Hit],
    ctx: ToolContext,
    clients: dict,
    providers: list[dict] = PROVIDERS,
    force_fail: frozenset = frozenset(),
) -> Answer:
    """Ask each model in order until one answers; the whole question
    restarts on the next model. If every model fails, the data is shown
    directly (no_llm_answer). ``force_fail`` names providers whose model is
    replaced by a non-existent one, to test the fallback for real."""
    messages, attempts = build_messages(question, hits), []
    start = time.perf_counter()
    for p in providers:
        if clients.get(p["name"]) is None:
            attempts.append(skipped(p))
            continue
        if p["name"] in force_fail:
            p = {**p, "model": FORCED_FAIL_MODEL}
        done = try_provider(clients[p["name"]], p, messages, ctx, attempts)
        if done:
            text, calls, usage = done
            return Answer(question, text, p["name"], p["model"], hits, calls,
                          attempts, usage, since(start))  # fmt: skip
    return no_llm_answer(question, hits, ctx, attempts, since(start))


def skipped(provider: dict) -> dict:
    """Attempt record for a provider whose API key is missing."""
    return {
        "provider": provider["name"],
        "model": provider["model"],
        "outcome": f"skipped: {provider['key']} missing",
    }


def since(start: float) -> float:
    """Seconds since ``start`` (time.perf_counter), rounded to 0.01."""
    return round(time.perf_counter() - start, 2)


def ask(
    question: str,
    store: Store,
    ctx: ToolContext,
    clients: dict,
    source: str,
    force_fail: frozenset = frozenset(),
) -> Answer:
    """Retrieve, log the retrieval, then answer with the model chain."""
    hits = retrieve(store, question)
    log_retrieval(question, hits, source)
    return answer_question(question, hits, ctx, clients, force_fail=force_fail)


def format_answer(a: Answer) -> str:
    """Readable report of one answer for the terminal."""
    lines = [
        f"Question: {a.question}",
        f"Model: {a.provider} {a.model} ({a.seconds} s, tokens "
        f"{a.usage['prompt']} in / {a.usage['completion']} out)",
    ]
    lines += [
        f"  attempt: {t['provider']} {t['model']} -> {t['outcome']}"
        for t in a.attempts
    ]
    for n, h in enumerate(a.hits, 1):
        lines.append(
            f"  [C{n}] {h.id} (similarity {h.similarity:.3f}, {h.via})"
        )
        lines.append(f"       {h.text}")
    for c in a.tool_calls:
        lines.append(
            f"  tool: {c['name']}({c['arguments']}) -> "
            f"{json.dumps(c['result'])[:300]}"
        )
    if not a.tool_calls:
        lines.append("  tool: none")
    return "\n".join(lines + ["Answer:", a.text])  # fmt: skip


# ============================================================ demo checks
NUMBER_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list[tuple[float, int]]:
    """Every number written in a text, with its count of decimals."""
    found = []
    for raw in NUMBER_RE.findall(text):
        plain = raw.replace(",", "").rstrip(".")
        decimals = len(plain.split(".")[1]) if "." in plain else 0
        found.append((float(plain), decimals))
    return found


def mentions(text: str, truth: float) -> bool:
    """True if the text holds ``truth`` written with normal rounding (a
    number with d decimals matches if it is within half a unit of d)."""
    return any(
        abs(value - truth) <= 0.5 * 10**-decimals + 1e-9
        for value, decimals in numbers_in(text)
    )


def resistor_medians(coco: dict) -> dict[str, float]:
    """Q4 truth from the raw bboxes in annotations.json: median width,
    median height and median area %, each calculated separately."""
    cat = next(c["id"] for c in coco["categories"] if c["name"] == "resistor")
    imgs = {i["id"]: i for i in coco["images"]}
    boxes = [(a["bbox"], imgs[a["image_id"]]) for a in coco["annotations"]
             if a["category_id"] == cat]  # fmt: skip
    return {
        "median width px": statistics.median(b[2] for b, _ in boxes),
        "median height px": statistics.median(b[3] for b, _ in boxes),
        "median area %": statistics.median(
            100 * b[2] * b[3] / (i["width"] * i["height"]) for b, i in boxes
        ),
    }


def last_result(a: Answer, tool: str) -> dict | None:
    """The result of the model's last call of ``tool`` (None if none)."""
    results = [c["result"] for c in a.tool_calls if c["name"] == tool]
    return results[-1] if results else None


def expectations(
    qid: int, a: Answer, ctx: ToolContext, rows: list[dict]
) -> tuple[str | None, dict[str, float]]:
    """Expected tool and numbers for demo question ``qid`` (0-3), worked
    out from the files; for Q1 and Q2 from the tool result the model got
    (so its own split and limits count)."""
    if qid == 0:
        r = last_result(a, "find_small_boxes") or at.find_small_boxes(
            ctx.coco, ctx.scores
        )
        return "find_small_boxes", {
            "flagged boxes": r["flagged_boxes"],
            "flagged images": r["flagged_images"],
        }
    if qid == 1:
        r = last_result(a, "class_distribution") or at.class_distribution(
            ctx.coco
        )
        return "class_distribution", {"imbalance ratio": r["imbalance_ratio"]}
    if qid == 2:
        b = best_row(rows)
        return None, {
            "best validation score (select_ap)": b["select_ap"],
            "epoch": b["epoch"],
        }
    m = resistor_medians(ctx.coco)
    return None, {k: m[k] for k in ("median width px", "median height px")}


def image_mentions(
    text: str, ctx: ToolContext, allowed: set[int]
) -> dict[str, list[int]]:
    """Image ids named in an answer (alone or as file-name prefixes):
    which are allowed and which are not (6+ digit numbers only). Digits
    after "_" are part of a file name (e.g. ..._receiver_5155751.jpg),
    not an image id."""
    known = {i["id"] for i in ctx.coco["images"]}
    named = {int(t) for t in re.findall(r"(?<![\d_])\d{6,}(?!\d)", text)}
    return {
        "named": sorted(named & allowed),
        "not_allowed": sorted(
            n for n in named if n not in allowed or n not in known
        ),
    }


def check_answer(
    qid: int, a: Answer, ctx: ToolContext, rows: list[dict]
) -> dict:
    """Automatic checks for one demo question: tool choice, numbers
    (normal rounding) and, for Q1, that no image outside the tool result
    is named."""
    tool, expected = expectations(qid, a, ctx, rows)
    called = [c["name"] for c in a.tool_calls]
    tool_ok = tool in called if tool else not called
    numbers = {k: {"expected": v, "found": mentions(a.text, v)}
               for k, v in expected.items()}  # fmt: skip
    out = {"expected_tool": tool, "tools_called": called,
           "tool_ok": tool_ok, "numbers": numbers}  # fmt: skip
    if qid == 0:
        r = last_result(a, "find_small_boxes") or {"images": []}
        allowed = {i["image_id"] for i in r["images"]}
        imgs = image_mentions(a.text, ctx, allowed)
        out["images_named"] = f"{len(imgs['named'])} of {len(allowed)}"
        out["images_not_in_tool_result"] = imgs["not_allowed"]
    if a.provider == NO_LLM:
        out["no_llm"] = True
    out["passed"] = not out.get("no_llm") and bool(
        tool_ok
        and all(n["found"] for n in numbers.values())
        and not out.get("images_not_in_tool_result")
    )
    return out


# ================================================================ demo run
def answer_record(a: Answer) -> dict:
    """Everything about one answer as plain JSON data."""
    return {
        "question": a.question, "answer": a.text, "provider": a.provider,
        "model": a.model, "seconds": a.seconds, "usage": a.usage,
        "attempts": a.attempts, "tool_calls": a.tool_calls,
        "chunks": [{"rank": n, "id": h.id, "kind": h.meta["kind"],
                    "similarity": round(h.similarity, 3), "via": h.via,
                    "text": h.text} for n, h in enumerate(a.hits, 1)],
    }  # fmt: skip


def demo_one(qid: int | None, question: str, env: dict) -> dict:
    """Ask one demo question; scripted ones (qid 0-3) are checked."""
    try:
        a = ask(question, env["store"], env["ctx"], env["clients"], "demo",
                env["force_fail"])  # fmt: skip
    except RuntimeError as err:  # every model failed
        return {"question": question, "error": str(err)[:400],
                "checks": {"passed": False}}  # fmt: skip
    rec = answer_record(a)
    rec["checks"] = (check_answer(qid, a, env["ctx"], env["rows"])
                     if qid is not None else None)  # fmt: skip
    return rec


def run_plan(
    env: dict, plan: list[tuple[int | None, str]], pause_s: float
) -> list[dict]:
    """Ask each (question id, question) in order with a fixed pause between
    questions (Groq allows 8,000 tokens per minute); id None = unchecked."""
    records = []
    for n, (qid, question) in enumerate(plan):
        if n:
            time.sleep(pause_s)
        records.append(demo_one(qid, question, env))
        print(f"[{n + 1}/{len(plan)}] {question} -> "
              f"{verdict(records[-1])}", flush=True)  # fmt: skip
    return records


def verdict(rec: dict) -> str:
    """PASS / FAIL for a scripted question; "not checked" for an extra."""
    if rec.get("checks") is None:
        return "not checked (extra question)"
    return "PASS" if rec["checks"]["passed"] else "FAIL"


# ================================================================ demo log
def checks_line(c: dict) -> str:
    """One readable line with the automatic checks of a question."""
    if c is None:
        return "no automatic check (extra question, not in the demo script)"
    if "tools_called" not in c:
        return "FAIL (no model answered)"
    if c.get("no_llm"):
        return "FAIL (no AI model answered; the data was shown directly)"
    tool = c["expected_tool"] or "no tool"
    parts = [f"tool: expected {tool}, called {c['tools_called'] or 'none'} "
             f"-> {'ok' if c['tool_ok'] else 'WRONG'}"]  # fmt: skip
    parts += [
        f"{k} {v['expected']:g} -> {'found' if v['found'] else 'MISSING'}"
        for k, v in c["numbers"].items()
    ]
    if "images_named" in c:
        parts.append(
            f"images named {c['images_named']}, not in tool result: "
            f"{c['images_not_in_tool_result'] or 'none'}"
        )
    return "; ".join(parts) + f" => {'PASS' if c['passed'] else 'FAIL'}"


def record_markdown(n: int, rec: dict) -> list[str]:
    """Markdown lines for one question of the demo log."""
    lines = [f"## Q{n}. {rec['question']}", ""]
    if "error" in rec:
        return lines + [f"- Error: {rec['error']}", ""]
    u = rec["usage"]
    lines += [
        f"- Model: {rec['provider']} `{rec['model']}` ({rec['seconds']}"
        f" s; tokens {u['prompt']} in / {u['completion']} out)"
    ]
    lines += [
        f"- Attempt: {t['provider']} `{t['model']}` -> {t['outcome']}"
        for t in rec["attempts"]
    ]
    lines += [
        f"- Tool call: `{c['name']}({c['arguments']})` -> "
        f"`{json.dumps(c['result'])[:500]}`"
        for c in rec["tool_calls"]
    ]
    if not rec["tool_calls"]:
        lines.append("- Tool call: none")
    lines += ["- Retrieved chunks:"] + [
        f"  - [C{c['rank']}] `{c['id']}` ({c['kind']}, similarity "
        f"{c['similarity']}, {c['via']}): {c['text']}"
        for c in rec["chunks"]
    ]
    lines += ["- Answer:", ""] + [
        f"  > {x}" for x in rec["answer"].splitlines()
    ]
    return lines + ["", f"- Checks: {checks_line(rec['checks'])}", ""]


def write_demo_log(
    records: list[dict], meta: dict, md: Path, jsonl: Path
) -> None:
    """Write the demo log as Markdown (for the README) and JSON lines."""
    md.parent.mkdir(parents=True, exist_ok=True)
    head = [f"# Phase 3 log ({meta['mode']})", "",
            f"Run: {meta['time']}. Command: `{meta['command']}`. "
            f"Checked questions passed: {meta['passed']}.", ""]  # fmt: skip
    body = [line for n, r in enumerate(records, 1)
            for line in record_markdown(n, r)]  # fmt: skip
    md.write_text("\n".join(head + body), encoding="utf-8")
    with jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({**r, "run": meta}) + "\n")


def save_cache(records: list[dict], meta: dict, path: Path) -> bool:
    """Save the 4 scripted answers as the safety-net cache, only if all 4
    passed (a failed run never overwrites a good cache)."""
    scripted = [r for r in records if r.get("checks") is not None]
    if len(scripted) != len(DEMO_QUESTIONS) or not all(
        r["checks"]["passed"] for r in scripted
    ):
        return False
    path.write_text(json.dumps({"run": meta, "records": scripted}, indent=1),
                    encoding="utf-8")  # fmt: skip
    return True


def show_cached(path: Path) -> str:
    """Replay the cached answers, clearly marked as cached (not live)."""
    if not path.exists():
        return f"no cache at {path} (it is written by a passing live demo)"
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        f"CACHED answers from the live run of {data['run']['time']} "
        f"(model {data['records'][0]['model']}); NOT a live run."
    ]
    for n, r in enumerate(data["records"], 1):
        lines += [
            "",
            f"Q{n}. {r['question']}",
            r["answer"],
            f"Checks (from that run): {checks_line(r['checks'])}",
        ]
    return "\n".join(lines)  # fmt: skip


# ==================================================================== main
def cmd_ingest() -> None:
    """Build the chunks and the vector store; print what was stored."""
    t0 = time.time()
    chunks = load_all_chunks()
    store = build_store(chunks, BgeEmbedder())
    kinds = Counter(c.meta["kind"] for c in chunks)
    largest = check_lengths(chunks, store.embedder)
    print(
        f"stored {store.collection.count()} chunks in {CHROMA_DIR.name}/ "
        f"({dict(kinds)}) in {time.time() - t0:.1f} s; largest chunk "
        f"{largest} tokens (model limit {store.embedder.max_tokens})"
    )


def cmd_retrieve(questions: list[str]) -> None:
    """Print (and log) the 4 retrieved chunks for each question."""
    store = load_store(BgeEmbedder())
    for q in questions:
        hits = retrieve(store, q)
        log_retrieval(q, hits, "cli retrieve")
        print(format_retrieval(q, hits, "cli retrieve", datetime.now()))


def cmd_ask(question: str, force_fail: list[str]) -> None:
    """Answer one question with retrieval, tools and the model chain."""
    store = load_store(BgeEmbedder())
    clients = make_clients(read_keys([p["key"] for p in PROVIDERS]))
    answer = ask(
        question,
        store,
        load_tool_context(),
        clients,
        "cli ask",
        frozenset(force_fail),
    )
    print(format_answer(answer))


def demo_env(force_fail: list[str]) -> dict:
    """Store, tool data, clients and metrics needed to ask questions."""
    return {
        "store": load_store(BgeEmbedder()),
        "ctx": load_tool_context(),
        "clients": make_clients(read_keys([p["key"] for p in PROVIDERS])),
        "rows": load_metrics(METRICS_PATH),
        "force_fail": frozenset(force_fail),
    }


def run_meta(mode: str, command: str, records: list[dict]) -> dict:
    """Time, mode, command and how many checked questions passed."""
    checked = [r for r in records if r.get("checks") is not None]
    passed = sum(r["checks"]["passed"] for r in checked)
    return {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "command": command,
        "passed": f"{passed} of {len(checked)}" if checked else "not checked",
        "all_passed": bool(checked) and passed == len(checked),
    }


def demo_log_path(force_fail: list[str], all_passed: bool) -> Path:
    """Where a demo run is logged. Only a normal run that passed all four
    checks writes the main demo_log.md; a forced-failure run and a failed
    run get their own files, so they never replace a passing log."""
    if force_fail:
        return PHASE3_DIR / f"demo_log_force_fail_{'_'.join(force_fail)}.md"
    return PHASE3_DIR / ("demo_log.md" if all_passed else "demo_log_failed.md")


def cmd_demo(cached: bool, force_fail: list[str], command: str) -> None:
    """Run the 4 demo questions live (or replay the cache) and log them."""
    if cached:
        print(show_cached(DEMO_CACHE))
        return
    plan = list(enumerate(DEMO_QUESTIONS))
    records = run_plan(demo_env(force_fail), plan, DEMO_PAUSE_S)
    mode = "live" + (f", forced failure of {', '.join(force_fail)}"
                     if force_fail else "")  # fmt: skip
    meta = run_meta(mode, command, records)
    md = demo_log_path(sorted(force_fail), meta["all_passed"])
    write_demo_log(records, meta, md, md.with_suffix(".jsonl"))
    saved = not force_fail and save_cache(records, meta, DEMO_CACHE)
    print(f"demo questions passed: {meta['passed']}; log: "
          f"{md.relative_to(ROOT)}; cache "
          f"{'saved' if saved else 'not changed'}")  # fmt: skip


def cmd_questions(questions: list[str], command: str) -> None:
    """Ask extra questions (not checked) and log them in their own file;
    the demo log and the answer cache are never touched."""
    plan = [(None, q) for q in questions]
    records = run_plan(demo_env([]), plan, DEMO_PAUSE_S)
    meta = run_meta("extra questions, not checked", command, records)
    md = PHASE3_DIR / "extra_questions_log.md"
    write_demo_log(records, meta, md, md.with_suffix(".jsonl"))
    print(f"{len(records)} questions logged in {md.relative_to(ROOT)}")


def command_line() -> str:
    """The command as typed, for the demo log (arguments with spaces in
    double quotes)."""
    args = [f'"{a}"' if " " in a else a for a in sys.argv[1:]]
    return " ".join(["python llm_auditor.py", *args])


def build_parser() -> argparse.ArgumentParser:
    """The command-line arguments of the five commands."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="build the vector store")
    r = sub.add_parser("retrieve", help="show the chunks for a question")
    r.add_argument("question", nargs="?")
    r.add_argument(
        "--demo", action="store_true", help="use the 4 demo questions"
    )
    a = sub.add_parser("ask", help="answer a question with the LLM")
    a.add_argument("question")
    d = sub.add_parser("demo", help="run the 4 demo questions and log them")
    d.add_argument(
        "--cached",
        action="store_true",
        help="replay the cached answers (marked as cached)",
    )
    q = sub.add_parser("questions", help="ask and log extra questions")
    q.add_argument("questions", nargs="+")
    for p in (a, d):
        p.add_argument(
            "--force-fail",
            action="append",
            default=[],
            choices=[x["name"] for x in PROVIDERS],
            help="make this provider fail (tests the fallback)",
        )
    return ap  # fmt: skip


def main() -> None:
    """Command-line entry point."""
    # Model answers can hold characters the Windows console code page
    # cannot print (e.g. U+202F); print UTF-8 and replace the rest.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = build_parser()
    args = ap.parse_args()
    if args.cmd == "demo":
        cmd_demo(args.cached, args.force_fail, command_line())
    elif args.cmd == "questions":
        cmd_questions(args.questions, command_line())
    elif args.cmd == "ask":
        cmd_ask(args.question, args.force_fail)
    elif args.cmd == "ingest":
        cmd_ingest()
    elif args.cmd == "retrieve":
        if not (args.demo or args.question):
            ap.error("give a question or --demo")
        cmd_retrieve(DEMO_QUESTIONS if args.demo else [args.question])


if __name__ == "__main__":
    main()
