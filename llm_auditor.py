"""Phase 3: LLM auditor for the PCB dataset (RAG + tool calling).

Reads annotations.json (COCO) and results/phase2/metrics.jsonl, turns them
into short English chunks, embeds the chunks with bge-small-en-v1.5 and
stores them in ChromaDB. A question retrieves 4 chunks (2 summary + 2
detail; an image or epoch named in the question is fetched directly);
every retrieval is appended to logs/retrieval.log.

Commands (run from the project root):
    python llm_auditor.py ingest             build the vector store
    python llm_auditor.py retrieve "<q>"     show the 4 chunks for a question
    python llm_auditor.py retrieve --demo    the same for the 4 demo questions
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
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
TRAIN_LOG_PATH = ROOT / "logs" / "train_main_ap_s42.log"
CHROMA_DIR = ROOT / "chroma_db"
RETRIEVAL_LOG = ROOT / "logs" / "retrieval.log"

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
    """Anything that turns texts into normalized vectors."""

    def documents(self, texts: list[str]) -> list[list[float]]: ...

    def query(self, text: str) -> list[float]: ...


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
            f" Suspiciously small boxes ({SMALL_RULE}): {n_small or 'none'}."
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


def stop_note(log_path: Path) -> str:
    """Stop reason, only if the training log records it; else ""."""
    if not log_path.exists():
        return ""
    m = re.search(
        r"early stop: best epoch (\d+)",
        log_path.read_text(encoding="utf-8", errors="replace"),
    )
    if not m:
        return ""
    return (
        f" Training ended by early stopping (the training log "
        f"{log_path.name} records 'early stop: best epoch {m[1]}')."
    )


def run_summary_chunk(rows: list[dict], cfg: dict, stop: str) -> Chunk:
    """Run summary: best validation score (select_ap) and its epoch."""
    b, c = best_row(rows), cfg.get("constants", {})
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


def metrics_chunks(rows: list[dict], cfg: dict, stop: str) -> list[Chunk]:
    """All metrics chunks: 1 run summary plus 1 per epoch."""
    warmup = int(cfg.get("constants", {}).get("warmup_epochs") or 0)
    return [run_summary_chunk(rows, cfg, stop)] + [
        epoch_chunk(r, len(rows), warmup) for r in rows
    ]


def load_all_chunks() -> list[Chunk]:
    """Read the project files and build every chunk."""
    coco = at.load_json(COCO_PATH)
    scores = at.load_json(SCORES_PATH) if SCORES_PATH.exists() else {}
    splits = at.load_json(SPLITS_PATH)
    rows = load_metrics(METRICS_PATH)
    cfg = at.load_json(RUN_CONFIG_PATH) if RUN_CONFIG_PATH.exists() else {}
    return coco_chunks(coco, scores, splits) + metrics_chunks(
        rows, cfg, stop_note(TRAIN_LOG_PATH)
    )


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


def build_store(
    chunks: list[Chunk], embedder: Embedder, path: Path = CHROMA_DIR
) -> Store:
    """(Re)create the collection from scratch and add every chunk."""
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


def named_epochs(question: str, known: set[int]) -> list[int]:
    """Epoch numbers written as "epoch 7" in the question (known only)."""
    found = [
        int(t)
        for t in re.findall(
            r"\bepochs?\s+(\d+)", question, flags=re.IGNORECASE
        )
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


# ==================================================================== main
def cmd_ingest() -> None:
    """Build the chunks and the vector store; print what was stored."""
    t0 = time.time()
    chunks = load_all_chunks()
    store = build_store(chunks, BgeEmbedder())
    kinds = Counter(c.meta["kind"] for c in chunks)
    print(
        f"stored {store.collection.count()} chunks in {CHROMA_DIR.name}/ "
        f"({dict(kinds)}) in {time.time() - t0:.1f} s"
    )


def cmd_retrieve(questions: list[str]) -> None:
    """Print (and log) the 4 retrieved chunks for each question."""
    store = load_store(BgeEmbedder())
    for q in questions:
        hits = retrieve(store, q)
        log_retrieval(q, hits, "cli retrieve")
        print(format_retrieval(q, hits, "cli retrieve", datetime.now()))


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="build the vector store")
    r = sub.add_parser("retrieve", help="show the chunks for a question")
    r.add_argument("question", nargs="?")
    r.add_argument(
        "--demo", action="store_true", help="use the 4 demo questions"
    )
    args = ap.parse_args()
    if args.cmd == "ingest":
        cmd_ingest()
    elif args.cmd == "retrieve":
        if not (args.demo or args.question):
            ap.error("give a question or --demo")
        cmd_retrieve(DEMO_QUESTIONS if args.demo else [args.question])


if __name__ == "__main__":
    main()
