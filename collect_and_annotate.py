"""Phase 1: collect PCB photos from Wikimedia Commons and label them.

Subcommands (run ``python collect_and_annotate.py <command> --help``):
    scrape    crawl Commons categories with Playwright, fetch metadata,
              filter, and write data/candidates.csv
    download  download candidates, resize, deduplicate, write sources.csv
    sheets    contact sheets of the stored images, for visual cleanup
    delete    remove images by id (file + sources.csv row) and block them
    label     Grounding DINO (Stage A, cached) + Stage B -> COCO JSON;
              ``--gate`` runs only the 10 gate images, with overlays;
              ``--model tiny|base``, ``--per-class``, ``--stage-a-only``
    pack      zip the images + label code for the Kaggle GPU (no .env)
    validate  3-layer validation of annotations.json
    overlays  draw the final boxes on 10 random non-gate images, plus the
              hand-check page (outputs/handcheck.html) and handcheck.csv
    handcheck-report  per-class DINO vs owner numbers from handcheck.csv

The User-Agent contact (SCRAPER_CONTACT) is read from .env and is never
printed or logged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urljoin

import cv2
import numpy as np
from PIL import Image

from coco_utils import print_report, validate_coco
from geometry import (
    box_area,
    clip_boxes,
    iou_matrix,
    xywh_to_xyxy,
    xyxy_to_xywh,
)

if TYPE_CHECKING:  # type names only; Playwright is imported lazily so
    # that `label` runs where Playwright is not installed (Kaggle).
    from playwright.sync_api import APIResponse, BrowserContext, Page

# ---------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CANDIDATES_CSV = DATA_DIR / "candidates.csv"
REJECTED_CSV = ROOT / "rejected.csv"

COMMONS = "https://commons.wikimedia.org"
API_URL = f"{COMMONS}/w/api.php"
SEED_CATEGORIES = ["Category:Printed circuit boards"]
MAX_DEPTH = 2  # subcategory depth (seed = depth 0)
SKIP_CATEGORY_WORDS = (  # subcategories that are not photos
    "diagram",
    "schematic",
    "drawing",
    "logo",
    "screenshot",
    "video",
    "svg",
    "icon",
    "layout",
    "map",
    "animation",
    "symbol",
    "gerber",
)
MIN_SHORT_SIDE = 1024  # "high resolution" (our own rule)
MAX_ASPECT = 2.0  # reject images wider than 2:1
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/tiff", "image/webp"}
MAX_FILE_BYTES = 40 * 1024 * 1024  # skip huge originals (slow, polite)
PAUSE_S = 1.5  # pause before every request
API_BATCH = 50  # titles per Commons API call
MAX_RETRIES = 5
TIMEOUT_MS = 120_000
MAX_429_WAIT_S = 300.0  # longest wait after a 429 before the one retry
LOG_FILE = ROOT / "logs" / "collect.log"  # full run log (DEBUG level)

RAW_DIR = DATA_DIR / "raw"  # originals, git-ignored
IMAGES_DIR = DATA_DIR / "images"  # stored copies (labelled by DINO)
SOURCES_CSV = ROOT / "sources.csv"
DINO_RAW_DIR = DATA_DIR / "dino_raw"  # raw DINO detections, one JSON each
TARGET_IMAGES = 170
DOWNLOAD_MAX_MB = 8.0  # larger originals are often very slow (Issue 3)

# DINO labeling (Step 4)
DINO_MODELS = {
    "tiny": "IDEA-Research/grounding-dino-tiny",
    "base": "IDEA-Research/grounding-dino-base",
}
KAGGLE_ZIP = ROOT / "outputs" / "kaggle_upload.zip"
KAGGLE_FILES = [  # everything `label` needs; never .env or .venv
    "collect_and_annotate.py",
    "coco_utils.py",
    "geometry.py",
    "sources.csv",
    "data/gate_images.json",
]
CLASSES = [  # the classes DINO is asked about (prompts, hand-check)
    "integrated circuit",
    "capacitor",
    "resistor",
    "connector",
    "crystal oscillator",
]
# Classes removed from the labels (owner, 2026-12-07): on the 30-image
# hand-check DINO's "crystal oscillator" was right in 2 of 14 calls.
DROPPED_CLASSES = ("crystal oscillator",)
LABEL_CLASSES = [c for c in CLASSES if c not in DROPPED_CLASSES]
PROMPT = " . ".join(CLASSES) + " ."
RAW_BOX_THRESHOLD = 0.15  # low on purpose: Stage B filters later
RAW_TEXT_THRESHOLD = 0.15
# Tuned on the 10 gate images only (Issue 4): scores did not separate
# right from wrong boxes, so one value for all classes, chosen low to
# keep the correct connectors (phone jack 0.20, DC jack 0.22).
CLASS_THRESHOLDS = {c: 0.20 for c in CLASSES}
MAX_BOX_FRACTION = 0.60  # drop boxes covering > 60 % of the image
CLASS_MAX_BOX_FRACTION = {  # stricter per-class limits (Issue 4): in
    # per-class mode DINO boxes the whole board for every class prompt
    # (gate: board boxes cover 24-99 % of the image), so all 5 get 30 %.
    "integrated circuit": 0.30,
    "capacitor": 0.30,
    "resistor": 0.30,
    "connector": 0.30,
    "crystal oscillator": 0.30,
}
NMS_IOU = 0.5  # class-wise NMS
CROSS_NMS_IOU = 0.9  # cross-class NMS (one part, two labels)
PHRASE_KEYS = {  # keyword rules for broken DINO phrases
    "crystal oscillator": ("crystal", "oscillat", "osci"),
    "integrated circuit": ("integrated", "circuit"),
    "capacitor": ("capac",),
    "resistor": ("resist",),
    "connector": ("connect",),
}
SHORT = {
    "integrated circuit": "IC",
    "capacitor": "CAP",
    "resistor": "RES",
    "connector": "CON",
    "crystal oscillator": "XTAL",
}
CLASS_COLORS = {  # BGR
    "integrated circuit": (0, 0, 255),
    "capacitor": (255, 128, 0),
    "resistor": (0, 200, 0),
    "connector": (0, 215, 255),
    "crystal oscillator": (255, 0, 255),
}
GATE_SIZE = 10
GATE_FILE = DATA_DIR / "gate_images.json"
HANDCHECK_CSV = ROOT / "handcheck.csv"
HANDCHECK2_CSV = ROOT / "handcheck2.csv"  # 20 more images (second round)
HANDCHECK_HTML = ROOT / "outputs" / "handcheck.html"
HANDCHECK2_HTML = ROOT / "outputs" / "handcheck2.html"
HANDCHECK_FIELDS = ["no", "image_id", "dino_present", "really_present"]
COCO_PATH = ROOT / "annotations.json"
SCORES_PATH = ROOT / "annotation_scores.json"
STORE_LONG = 1600  # preferred long side of the stored copy
JPEG_QUALITY = 90
DHASH_MAX_DIST = 6  # Hamming distance for near-duplicates
SEED = 42
SOURCE_FIELDS = [
    "image_id",
    "file_name",
    "url",
    "descriptionurl",
    "title",
    "author",
    "author_is_uploader",
    "uploader",
    "licence",
    "licence_url",
    "crawl_category",
    "mime",
    "orig_w",
    "orig_h",
    "stored_w",
    "stored_h",
    "sha256",
    "dhash",
]

CANDIDATE_FIELDS = [
    "image_id",
    "title",
    "url",
    "descriptionurl",
    "mime",
    "bytes",
    "width",
    "height",
    "author",
    "author_is_uploader",
    "uploader",
    "licence",
    "licence_url",
    "crawl_category",
]
REJECTED_FIELDS = [
    "title",
    "image_id",
    "reason",
    "permanent",
    "detail",
    "time",
]

log = logging.getLogger("collect")


# ------------------------------------------------------------ CSV helpers
def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts. Missing file -> empty list."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(
    path: Path, rows: list[dict[str, Any]], fields: list[str]
) -> None:
    """Write rows (dicts) to a CSV file, replacing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: Path, row: dict[str, Any], fields: list[str]) -> None:
    """Append one row to a CSV file, writing the header if it is new."""
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def add_rejection(
    title: str, image_id: str, reason: str, permanent: bool, detail: str = ""
) -> None:
    """Append one rejected file to rejected.csv.

    Permanent reasons (filters, duplicates, visual cleanup) block the file
    on every later run. Temporary ones (network errors) are retried.
    """
    row = {
        "title": title,
        "image_id": image_id,
        "reason": reason,
        "permanent": "yes" if permanent else "no",
        "detail": detail,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    append_csv(REJECTED_CSV, row, REJECTED_FIELDS)


def permanently_rejected() -> set[str]:
    """Return the titles that have a permanent row in rejected.csv."""
    return {
        r["title"] for r in read_csv(REJECTED_CSV) if r["permanent"] == "yes"
    }


# ------------------------------------------------------- polite networking
def build_user_agent(contact: str) -> str:
    """Return the descriptive User-Agent that Wikimedia's policy asks for."""
    return f"AugleAuditPCBDataset/0.1 (student project; {contact}) Playwright"


def load_contact() -> str:
    """Read SCRAPER_CONTACT from .env. Exit if it is missing.

    The value is returned, never printed.
    """
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    contact = os.environ.get("SCRAPER_CONTACT", "").strip()
    if not contact:
        sys.exit("SCRAPER_CONTACT is missing in .env")
    return contact


def wait_seconds(resp: Any, attempt: int) -> float:
    """Seconds to wait before a retry: Retry-After header, else backoff."""
    value = resp.headers.get("retry-after", "")
    return float(value) if value.isdigit() else 5.0 * (attempt + 1)


def short_url(url: str) -> str:
    """Last part of a URL, for readable log lines."""
    return unquote(url.split("?")[0].rsplit("/", 1)[-1])[:70]


def body_snippet(resp: Any) -> str:
    """First 300 characters of a response body as plain text.

    Anything that looks like an e-mail address is masked, so the
    User-Agent contact can never end up in a log.
    """
    try:
        text = resp.text()
    except Exception:  # body may be binary or already gone
        return ""
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()
    return re.sub(r"\S+@\S+", "[email]", text)[:300]


def handle_429(resp: Any, url: str, attempt: int) -> None:
    """Log a 429 with the server's reason, then wait or stop.

    First 429: wait Retry-After (60 s if absent, at most 300 s).
    Second 429 in a row: raise, which stops the whole run.
    """
    log.warning(
        "HTTP 429 on %s | Retry-After=%s | body: %s",
        short_url(url),
        resp.headers.get("retry-after", "-"),
        body_snippet(resp),
    )
    if attempt >= 1:
        raise RuntimeError("second HTTP 429 in a row: stopping the run")
    value = resp.headers.get("retry-after", "")
    delay = min(float(value) if value.isdigit() else 60.0, MAX_429_WAIT_S)
    log.warning("waiting %.0f s, then one more try", delay)
    time.sleep(delay)


def polite_get(
    ctx: BrowserContext, url: str, params: dict[str, str] | None = None
) -> APIResponse:
    """GET one URL through Playwright's request API, politely.

    Pauses before every request, retries 5xx with Retry-After, waits
    once on HTTP 429 and stops the run on a second 429.
    """
    resp, n429 = None, 0
    for attempt in range(MAX_RETRIES):
        time.sleep(PAUSE_S)
        start = time.perf_counter()
        resp = ctx.request.get(url, params=params, timeout=TIMEOUT_MS)
        log.debug(
            "GET %s -> %s in %.1f s",
            short_url(url),
            resp.status,
            time.perf_counter() - start,
        )
        if resp.status == 429:
            handle_429(resp, url, n429)
            n429 += 1
            continue
        if resp.status < 500:
            return resp
        delay = wait_seconds(resp, attempt)
        log.warning("HTTP %s, retry in %.0f s", resp.status, delay)
        time.sleep(delay)
    assert resp is not None
    return resp


# ------------------------------------------------------- category crawling
@dataclass
class CrawlState:
    """Counters and results of one category crawl."""

    max_pages: int
    max_files: int
    pages: int = 0
    categories: int = 0
    files: dict[str, str] = field(default_factory=dict)  # title -> category
    skipped_categories: list[str] = field(default_factory=list)
    cap_hit: str = ""


def html_only_page(ctx: BrowserContext) -> Page:
    """Open a page that loads the HTML document and nothing else.

    The links we read are in the HTML, so images, CSS, fonts and
    scripts are blocked: one page visit = one request (Issue 1).
    """
    page = ctx.new_page()
    page.route(
        "**/*",
        lambda route: (
            route.continue_()
            if route.request.resource_type == "document"
            else route.abort()
        ),
    )
    return page


def visit_page(page: Page, url: str) -> tuple[int, float]:
    """Open one page politely. Returns (HTTP status, seconds taken).

    Waits once on HTTP 429 and stops the run on a second 429.
    """
    for attempt in range(2):
        time.sleep(PAUSE_S)
        start = time.perf_counter()
        resp = page.goto(
            url, wait_until="domcontentloaded", timeout=TIMEOUT_MS
        )
        status = resp.status if resp is not None else 0
        if status != 429:
            return status, time.perf_counter() - start
        handle_429(resp, url, attempt)
    raise RuntimeError("unreachable: handle_429 raises on the 2nd try")


def href_to_title(href: str) -> str:
    """Turn '/wiki/File:A_b.jpg' into 'File:A b.jpg'."""
    return unquote(href.removeprefix("/wiki/")).replace("_", " ")


def read_category_page(page: Page) -> tuple[list[str], list[str], str]:
    """Read one category page: (subcategories, file titles, next-page URL).

    The next-page URL is empty on the last page.
    """
    hrefs = "els => els.map(e => e.getAttribute('href'))"
    subs = page.eval_on_selector_all(
        '#mw-subcategories a[href^="/wiki/Category:"]', hrefs
    )
    files = page.eval_on_selector_all(
        '#mw-category-media a[href^="/wiki/File:"]', hrefs
    )
    nxt = page.eval_on_selector_all(
        "#mw-category-media a",
        "els => els.filter(e => e.textContent.trim() === 'next page')"
        ".map(e => e.getAttribute('href'))",
    )
    subs = list(dict.fromkeys(href_to_title(h) for h in subs))
    files = list(dict.fromkeys(href_to_title(h) for h in files))
    return subs, files, urljoin(COMMONS, nxt[0]) if nxt else ""


def is_skipped_category(title: str) -> bool:
    """True if a subcategory name suggests drawings, logos or videos."""
    name = title.lower()
    return any(word in name for word in SKIP_CATEGORY_WORDS)


def crawl_category(page: Page, cat: str, state: CrawlState) -> list[str]:
    """Visit every page of one category. Return its subcategories.

    Adds file titles to ``state.files``. Stops early (and records why in
    ``state.cap_hit``) when the page or file cap is reached.
    """
    url = f"{COMMONS}/wiki/{cat.replace(' ', '_')}"
    subcats: list[str] = []
    state.categories += 1
    while url:
        if state.pages >= state.max_pages:
            state.cap_hit = f"--max-pages {state.max_pages}"
            return subcats
        status, secs = visit_page(page, url)
        state.pages += 1
        if status != 200:
            log.warning("HTTP %s on %s, skipping it", status, short_url(url))
            return subcats
        subs, titles, url = read_category_page(page)
        subcats.extend(s for s in subs if s not in subcats)
        add_titles(state, titles, cat)
        log.info(
            "page %d | %s | %.1f s | %d files, %d subcats | total files %d",
            state.pages,
            cat.removeprefix("Category:")[:45],
            secs,
            len(titles),
            len(subs),
            len(state.files),
        )
        if state.cap_hit:
            return subcats
    return subcats


def add_titles(state: CrawlState, titles: list[str], cat: str) -> None:
    """Add new file titles to the crawl; set cap_hit at --max-files."""
    for title in titles:
        state.files.setdefault(title, cat)
        if len(state.files) >= state.max_files:
            state.cap_hit = f"--max-files {state.max_files}"
            return


def crawl(
    page: Page, seeds: list[str], max_depth: int, state: CrawlState
) -> CrawlState:
    """Breadth-first crawl of categories up to ``max_depth``.

    Subcategories whose names match SKIP_CATEGORY_WORDS are not visited.
    """
    queue = deque((s, 0) for s in seeds)
    seen = set(seeds)
    while queue and not state.cap_hit:
        cat, depth = queue.popleft()
        log.info("category (depth %d): %s", depth, cat)
        subcats = crawl_category(page, cat, state)
        if depth >= max_depth:
            continue
        for sub in subcats:
            if sub in seen:
                continue
            seen.add(sub)
            if is_skipped_category(sub):
                state.skipped_categories.append(sub)
                log.info("skip category (name filter): %s", sub)
            else:
                queue.append((sub, depth + 1))
    if state.cap_hit:
        log.warning("crawl cap hit: %s (raise it to see more)", state.cap_hit)
    return state


# ------------------------------------------------------ metadata + filters
def fetch_metadata(
    ctx: BrowserContext, titles: list[str]
) -> list[dict[str, Any]]:
    """Fetch imageinfo + extmetadata for up to 50 titles in one API call.

    Retries when the API answers with a 'maxlag' error.
    """
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "maxlag": "5",
        "prop": "imageinfo",
        "titles": "|".join(titles),
        "iiprop": "url|size|mime|extmetadata|user",
        "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl",
    }
    for attempt in range(MAX_RETRIES):
        resp = polite_get(ctx, API_URL, params)
        data = resp.json()
        if data.get("error", {}).get("code") != "maxlag":
            return data.get("query", {}).get("pages", [])
        time.sleep(wait_seconds(resp, attempt))
    raise RuntimeError("Commons API stayed lagged; try again later")


def clean_text(value: str) -> str:
    """Strip HTML tags and entities from a metadata field, trim spaces."""
    text = re.sub(r"<[^>]+>", " ", value or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()[:200]


def meta_value(info: dict[str, Any], key: str) -> str:
    """Return one cleaned extmetadata field ('' if absent)."""
    return clean_text(
        info.get("extmetadata", {}).get(key, {}).get("value", "")
    )


def page_to_candidate(page: dict[str, Any], category: str) -> dict[str, Any]:
    """Turn one API page record into a candidate row (no filtering)."""
    info = (page.get("imageinfo") or [{}])[0]
    author = meta_value(info, "Artist")
    uploader = info.get("user", "")
    return {
        "image_id": str(page.get("pageid", "")),
        "title": page["title"],
        "url": info.get("url", ""),
        "descriptionurl": info.get("descriptionurl", ""),
        "mime": info.get("mime", ""),
        "bytes": info.get("size", 0),
        "width": info.get("width", 0),
        "height": info.get("height", 0),
        "author": author or uploader,
        "author_is_uploader": "no" if author else "yes",
        "uploader": uploader,
        "licence": meta_value(info, "LicenseShortName"),
        "licence_url": meta_value(info, "LicenseUrl"),
        "crawl_category": category,
    }


def reject_reason(cand: dict[str, Any]) -> str:
    """Return why a candidate is skipped, or '' if it passes all filters.

    Uses the size Commons reports; the real decoded size is checked
    again after download.
    """
    w, h = int(cand["width"] or 0), int(cand["height"] or 0)
    if not cand["url"]:
        return "missing_file"
    if cand["mime"] not in ALLOWED_MIMES:
        return "not_photo_type"
    if min(w, h) < MIN_SHORT_SIDE:
        return "too_small"
    if max(w, h) / min(w, h) > MAX_ASPECT:
        return "too_wide"
    if int(cand["bytes"] or 0) > MAX_FILE_BYTES:
        return "file_too_large"
    if not cand["licence"]:
        return "no_licence"
    if not cand["author"]:
        return "no_author"
    return ""


def filter_candidates(
    ctx: BrowserContext, files: dict[str, str]
) -> tuple[list, Counter]:
    """Fetch metadata for all crawled files and apply the filters.

    Returns (passing candidates, Counter of drop reasons). Every dropped
    file is written to rejected.csv.
    """
    blocked = permanently_rejected()
    todo = [t for t in files if t not in blocked]
    drops: Counter = Counter({"already_rejected": len(files) - len(todo)})
    passed: list[dict[str, Any]] = []
    for start in range(0, len(todo), API_BATCH):
        batch = todo[start : start + API_BATCH]
        for page in fetch_metadata(ctx, batch):
            cand = page_to_candidate(page, files.get(page["title"], ""))
            reason = reject_reason(cand)
            if reason:
                drops[reason] += 1
                add_rejection(cand["title"], cand["image_id"], reason, True)
                log.debug("drop %s: %s", reason, cand["title"])
            else:
                passed.append(cand)
        log.info(
            "metadata %d / %d titles | passed so far %d",
            start + len(batch),
            len(todo),
            len(passed),
        )
    return passed, drops


def report_funnel(state: CrawlState, drops: Counter, passed: int) -> None:
    """Print the scrape funnel: pages, files, drops per reason, passed."""
    print("\n=== scrape funnel ===")
    print(f"category pages visited : {state.pages}")
    print(f"categories visited     : {state.categories}")
    print(f"categories skipped     : {len(state.skipped_categories)}")
    print(f"files seen             : {len(state.files)}")
    for reason, count in drops.most_common():
        print(f"  dropped {reason:<15}: {count}")
    print(f"passed (candidates)    : {passed}")
    if state.cap_hit:
        print(f"WARNING: cap hit ({state.cap_hit})")


def cmd_scrape(args: argparse.Namespace) -> None:
    """Crawl, fetch metadata, filter, and write data/candidates.csv."""
    from playwright.sync_api import sync_playwright

    user_agent = build_user_agent(load_contact())
    state = CrawlState(max_pages=args.max_pages, max_files=args.max_files)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(user_agent=user_agent)
        crawl(html_only_page(ctx), SEED_CATEGORIES, args.depth, state)
        passed, drops = filter_candidates(ctx, state.files)
        browser.close()
    write_csv(CANDIDATES_CSV, passed, CANDIDATE_FIELDS)
    log.info("wrote %d candidates to %s", len(passed), CANDIDATES_CSV.name)
    report_funnel(state, drops, len(passed))


# ------------------------------------------------ download, resize, dedupe
@dataclass
class DedupeIndex:
    """Hashes of the images already stored, for duplicate checks."""

    sha_to_id: dict[str, str] = field(default_factory=dict)
    id_to_dhash: dict[str, str] = field(default_factory=dict)


def ascii_slug(title: str, max_len: int = 40) -> str:
    """Short lowercase ASCII name from a file title (Windows-safe)."""
    stem = Path(title.removeprefix("File:")).stem
    text = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text.decode()).strip("_").lower()
    return slug[:max_len].rstrip("_") or "image"


def composite_on_white(img: np.ndarray) -> np.ndarray:
    """Turn a BGRA image (8 or 16 bit) into 8-bit BGR on a white page."""
    if img.dtype == np.uint16:
        img = (img / 257.0).round().astype(np.uint8)
    alpha = img[:, :, 3:4].astype(np.float32) / 255.0
    bgr = img[:, :, :3].astype(np.float32)
    return (bgr * alpha + 255.0 * (1.0 - alpha)).round().astype(np.uint8)


def decode_to_bgr(data: bytes, mime: str) -> np.ndarray | None:
    """Decode image bytes to 8-bit, 3-channel BGR. None if it fails.

    IMREAD_COLOR applies EXIF rotation and converts grayscale, CMYK and
    16-bit files. PNG/WebP/TIFF with transparency are put on white.
    """
    buf = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or mime == "image/jpeg":
        return img
    full = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    has_alpha = full is not None and full.ndim == 3 and full.shape[2] == 4
    if has_alpha and full.shape[:2] == img.shape[:2]:
        return composite_on_white(full)
    return img


def storage_scale(width: int, height: int) -> float:
    """Resize factor for the stored copy. Never upscales.

    scale = min(1, max(1600 / long, 1024 / short)): the short side stays
    >= 1024 px and the long side ends between 1024 and 2048 px.
    """
    long_side, short_side = max(width, height), min(width, height)
    return min(1.0, max(STORE_LONG / long_side, MIN_SHORT_SIDE / short_side))


def resize_for_storage(img: np.ndarray) -> np.ndarray:
    """Shrink an image with the storage rule (INTER_AREA)."""
    h, w = img.shape[:2]
    scale = storage_scale(w, h)
    if scale >= 1.0:
        return img
    size = (round(w * scale), round(h * scale))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def dhash(img: np.ndarray) -> str:
    """64-bit difference hash of an image, as 16 hex characters."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a: str, b: str) -> int:
    """Number of different bits between two hex hashes."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def near_duplicate_of(new_hash: str, index: DedupeIndex) -> str:
    """Return the id of a stored image within DHASH_MAX_DIST, else ''."""
    for image_id, old_hash in index.id_to_dhash.items():
        if hamming(new_hash, old_hash) <= DHASH_MAX_DIST:
            return image_id
    return ""


def raw_path_for(cand: dict[str, str]) -> Path:
    """Path of the original download in data/raw/ (git-ignored)."""
    ext = Path(cand["url"]).suffix.lower() or ".bin"
    return RAW_DIR / f"{cand['image_id']}_{ascii_slug(cand['title'])}{ext}"


def get_original(ctx: BrowserContext, cand: dict[str, str]) -> bytes | None:
    """Return the original file bytes, downloading only if not cached."""
    path = raw_path_for(cand)
    if path.exists():
        log.debug("cached original: %s", path.name)
        return path.read_bytes()
    start = time.perf_counter()
    resp = polite_get(ctx, cand["url"])
    if resp.status != 200:
        log.warning(
            "download failed (HTTP %s): %s", resp.status, cand["title"]
        )
        return None
    data = resp.body()
    log.info(
        "downloaded %s | %.1f MB | %.1f s",
        cand["image_id"],
        len(data) / 1e6,
        time.perf_counter() - start,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def check_decoded(img: np.ndarray | None) -> str:
    """Re-apply the size filters to the real decoded image ('' = ok)."""
    if img is None:
        return "decode_failed"
    h, w = img.shape[:2]
    if min(w, h) < MIN_SHORT_SIDE:
        return "too_small_decoded"
    if max(w, h) / min(w, h) > MAX_ASPECT:
        return "too_wide_decoded"
    return ""


def source_row(
    cand: dict[str, str],
    file_name: str,
    orig: np.ndarray,
    stored: np.ndarray,
    sha: str,
    dh: str,
) -> dict[str, Any]:
    """Build one sources.csv row for a stored image."""
    keep = [
        "image_id",
        "url",
        "descriptionurl",
        "title",
        "author",
        "author_is_uploader",
        "uploader",
        "licence",
        "licence_url",
        "crawl_category",
        "mime",
    ]
    row: dict[str, Any] = {k: cand[k] for k in keep}
    row.update(
        file_name=file_name,
        orig_w=orig.shape[1],
        orig_h=orig.shape[0],
        stored_w=stored.shape[1],
        stored_h=stored.shape[0],
        sha256=sha,
        dhash=dh,
    )
    return row


def process_candidate(
    ctx: BrowserContext, cand: dict[str, str], index: DedupeIndex
) -> tuple[dict | None, str, str]:
    """Download, check, dedupe, resize and save one candidate.

    Returns (sources row, '', '') on success, or (None, reason, detail).
    """
    data = get_original(ctx, cand)
    if data is None:
        return None, "download_failed", ""
    sha = hashlib.sha256(data).hexdigest()
    if sha in index.sha_to_id:
        return None, "exact_duplicate", index.sha_to_id[sha]
    img = decode_to_bgr(data, cand["mime"])
    reason = check_decoded(img)
    if reason:
        return None, reason, ""
    stored = resize_for_storage(img)
    dh = dhash(stored)
    twin = near_duplicate_of(dh, index)
    if twin:
        return None, "near_duplicate", twin
    file_name = f"{cand['image_id']}_{ascii_slug(cand['title'])}.jpg"
    ok, jpg = cv2.imencode(
        ".jpg", stored, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    if not ok:
        return None, "encode_failed", ""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    (IMAGES_DIR / file_name).write_bytes(jpg.tobytes())
    return source_row(cand, file_name, img, stored, sha, dh), "", ""


def index_from_sources(rows: list[dict[str, str]]) -> DedupeIndex:
    """Build the duplicate index from existing sources.csv rows."""
    index = DedupeIndex()
    for r in rows:
        index.sha_to_id[r["sha256"]] = r["image_id"]
        index.id_to_dhash[r["image_id"]] = r["dhash"]
    return index


def download_all(
    ctx: BrowserContext,
    todo: list[dict[str, str]],
    index: DedupeIndex,
    target: int,
) -> Counter:
    """Process candidates until ``target`` images are stored.

    Each stored image is appended to sources.csv at once, so a crash
    loses nothing. Returns a Counter of outcomes.
    """
    counts: Counter = Counter()
    for cand in todo:
        if len(index.id_to_dhash) >= target:
            break
        row, reason, detail = process_candidate(ctx, cand, index)
        if row is None:
            counts[reason] += 1
            add_rejection(
                cand["title"],
                cand["image_id"],
                reason,
                reason != "download_failed",
                detail,
            )
            log.info("rejected %s: %s %s", cand["image_id"], reason, detail)
            continue
        append_csv(SOURCES_CSV, row, SOURCE_FIELDS)
        index.sha_to_id[row["sha256"]] = row["image_id"]
        index.id_to_dhash[row["image_id"]] = row["dhash"]
        counts["downloaded"] += 1
        log.info(
            "stored %d/%d: %s (%sx%s -> %sx%s)",
            len(index.id_to_dhash),
            target,
            row["file_name"],
            row["orig_w"],
            row["orig_h"],
            row["stored_w"],
            row["stored_h"],
        )
    return counts


def duplicate_pairs(rows: list[dict[str, str]]) -> tuple[int, int]:
    """Count exact (SHA-256) and near (dHash <= 6) duplicate pairs."""
    exact = len(rows) - len({r["sha256"] for r in rows})
    near = sum(
        hamming(a["dhash"], b["dhash"]) <= DHASH_MAX_DIST
        for i, a in enumerate(rows)
        for b in rows[i + 1 :]
    )
    return exact, near


def report_stored() -> None:
    """Print DoD evidence for the stored images and sources.csv."""
    rows = read_csv(SOURCES_CSV)
    listed = {r["file_name"] for r in rows}
    on_disk = {p.name for p in IMAGES_DIR.glob("*.jpg")}
    exact, near = duplicate_pairs(rows)
    missing = sum(
        not (r["url"] and r["author"] and r["licence"]) for r in rows
    )
    print("\n=== stored images ===")
    print(f"images in data/images  : {len(on_disk)}")
    print(f"rows in sources.csv    : {len(rows)}")
    print(f"files not listed       : {len(on_disk - listed)}")
    print(f"rows without a file    : {len(listed - on_disk)}")
    if rows:
        orig = min(min(int(r["orig_w"]), int(r["orig_h"])) for r in rows)
        short = min(min(int(r["stored_w"]), int(r["stored_h"])) for r in rows)
        long_ = max(max(int(r["stored_w"]), int(r["stored_h"])) for r in rows)
        print(f"min short side original: {orig}")
        print(f"min short side stored  : {short}")
        print(f"max long side stored   : {long_}")
    print(f"duplicate pairs        : {exact} exact, {near} near")
    print(f"rows missing url/author/licence: {missing}")


def cmd_download(args: argparse.Namespace) -> None:
    """Download candidates up to --target stored images, then report."""
    candidates = read_csv(CANDIDATES_CSV)
    random.Random(SEED).shuffle(candidates)  # mix categories and uploaders
    sources = read_csv(SOURCES_CSV)
    index = index_from_sources(sources)
    blocked = permanently_rejected()
    todo = [
        c
        for c in candidates
        if c["image_id"] not in index.id_to_dhash and c["title"] not in blocked
    ]
    small = [c for c in todo if int(c["bytes"]) <= args.max_mb * 1e6]
    log.info(
        "%d candidates to try, %d skipped as larger than %g MB (Issue 3)",
        len(small),
        len(todo) - len(small),
        args.max_mb,
    )
    todo = small
    from playwright.sync_api import sync_playwright

    user_agent = build_user_agent(load_contact())
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(user_agent=user_agent)
        counts = download_all(ctx, todo, index, args.target)
        browser.close()
    print(
        f"\n{counts.pop('downloaded', 0)} downloaded, "
        f"{len(sources)} skipped (already stored)"
    )
    for reason, count in counts.most_common():
        print(f"  rejected {reason}: {count}")
    report_stored()


# ------------------------------------------- visual cleanup (Step 3)
def thumbnail(path: Path, image_id: str, size: int) -> np.ndarray:
    """Square thumbnail with the image id written on a black strip."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    small = cv2.resize(
        img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    tile = np.full((size + 28, size, 3), 40, np.uint8)
    y0, x0 = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    tile[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small
    cv2.putText(
        tile,
        image_id,
        (6, size + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def cmd_sheets(args: argparse.Namespace) -> None:
    """Write contact sheets (30 thumbnails each, sorted by author).

    With ``--ids`` only those images are shown, in files named
    ``new_sheet_XX.jpg`` (used to review top-up downloads).
    """
    rows = sorted(
        read_csv(SOURCES_CSV),
        key=lambda r: (r["author"].lower(), r["image_id"]),
    )
    prefix = "sheet"
    if args.ids:
        rows = [r for r in rows if r["image_id"] in set(args.ids)]
        prefix = "new_sheet"
    cols, per_sheet, size = 6, 30, 240
    out_dir = ROOT / "outputs" / "contact_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}_*.jpg"):
        old.unlink()
    for n, start in enumerate(range(0, len(rows), per_sheet), 1):
        tiles = [
            thumbnail(IMAGES_DIR / r["file_name"], r["image_id"], size)
            for r in rows[start : start + per_sheet]
        ]
        blank = np.zeros_like(tiles[0])
        tiles += [blank] * (-len(tiles) % cols)
        grid = [
            np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)
        ]
        cv2.imwrite(str(out_dir / f"{prefix}_{n:02d}.jpg"), np.vstack(grid))
    print(f"{n if rows else 0} sheets for {len(rows)} images in {out_dir}")


def delete_image(row: dict[str, str]) -> None:
    """Remove one stored image, its raw DINO file and add a rejection."""
    (IMAGES_DIR / row["file_name"]).unlink(missing_ok=True)
    for raw in DINO_RAW_DIR.glob(f"*/{row['image_id']}.json"):
        raw.unlink()
    add_rejection(row["title"], row["image_id"], "visual_cleanup", True)


def cmd_delete(args: argparse.Namespace) -> None:
    """Delete images by id: file, sources.csv row; add to rejected.csv.

    rejected.csv stops a later download from fetching them again. Run
    ``label`` again afterwards if labels already exist.
    """
    ids = set(args.ids)
    rows = read_csv(SOURCES_CSV)
    gone = [r for r in rows if r["image_id"] in ids]
    for row in gone:
        delete_image(row)
    write_csv(
        SOURCES_CSV,
        [r for r in rows if r["image_id"] not in ids],
        SOURCE_FIELDS,
    )
    unknown = ids - {r["image_id"] for r in gone}
    print(f"deleted {len(gone)} images; {len(rows) - len(gone)} remain")
    if unknown:
        print(f"ids not found: {sorted(unknown)}")


# ----------------------------------------- DINO Stage A: raw detections
@dataclass(frozen=True)
class DinoConfig:
    """Which DINO model and prompt mode to use (Issue 4).

    per_class=False: one prompt with all 5 classes (DINO may mix the
    class words). per_class=True: one prompt per class, 5 passes per
    image; the class is then known from the prompt.
    """

    model: str = "tiny"
    per_class: bool = False

    @property
    def model_id(self) -> str:
        """Hugging Face id of the chosen model."""
        return DINO_MODELS[self.model]

    @property
    def tag(self) -> str:
        """Short name such as 'base_perclass', used for folders."""
        return f"{self.model}_{'perclass' if self.per_class else 'joint'}"

    @property
    def raw_dir(self) -> Path:
        """Cache folder for this model + mode: data/dino_raw/<tag>/."""
        return DINO_RAW_DIR / self.tag

    def prompts(self) -> list[tuple[str, str]]:
        """(prompt, class or '') pairs; '' = class comes from the phrase."""
        if self.per_class:
            return [(f"{c} .", c) for c in CLASSES]
        return [(PROMPT, "")]


def load_dino(cfg: DinoConfig) -> tuple[Any, Any, Any]:
    """Load the chosen Grounding DINO. Returns (processor, model, device).

    Uses the GPU if there is one, else the CPU. Imported here so the
    other subcommands start fast.
    """
    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("loading %s on %s", cfg.model_id, device)
    processor = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(cfg.model_id)
    return processor, model.to(device).eval(), device


def detect_one_prompt(
    dino: tuple[Any, Any, Any], image: Image.Image, prompt: str
) -> list[tuple[str, float, list[float]]]:
    """Run DINO with one text prompt. Returns (phrase, score, box) list.

    Boxes are xyxy in absolute pixels of the stored file (edge
    convention, see geometry.py).
    """
    import torch

    processor, model, device = dino
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs.to(device))
    res = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=RAW_BOX_THRESHOLD,
        text_threshold=RAW_TEXT_THRESHOLD,
        target_sizes=[(image.height, image.width)],
    )[0]
    return [
        (phrase, float(score), [float(v) for v in box])
        for score, box, phrase in zip(
            res["scores"], res["boxes"], res["text_labels"], strict=True
        )
    ]


def detect(
    dino: tuple[Any, Any, Any], path: Path, cfg: DinoConfig
) -> list[dict[str, Any]]:
    """Run DINO on one stored image with every prompt of ``cfg``.

    Each detection: phrase (the class name in per-class mode), the raw
    DINO phrase, score and box_xyxy.
    """
    with Image.open(path) as im:
        image = im.convert("RGB")
    dets = []
    for prompt, cls in cfg.prompts():
        for phrase, score, box in detect_one_prompt(dino, image, prompt):
            dets.append(
                {
                    "phrase": cls or phrase,
                    "raw_phrase": phrase,
                    "score": round(score, 4),
                    "box_xyxy": [round(v, 2) for v in box],
                }
            )
    return dets


def run_stage_a(rows: list[dict[str, str]], cfg: DinoConfig) -> list[float]:
    """Cache raw DINO output for every row in data/dino_raw/<tag>/.

    Resumable: images that already have a cache file are skipped.
    Returns the inference seconds of the images run now.
    """
    import transformers

    todo = [r for r in rows if not raw_json(cfg, r["image_id"]).exists()]
    log.info(
        "DINO stage A: %d to run, %d cached", len(todo), len(rows) - len(todo)
    )
    if not todo:
        return []
    dino = load_dino(cfg)
    seconds = []
    for n, row in enumerate(todo, 1):
        start = time.perf_counter()
        dets = detect(dino, IMAGES_DIR / row["file_name"], cfg)
        secs = time.perf_counter() - start
        seconds.append(secs)
        record = {
            "image_id": row["image_id"],
            "file_name": row["file_name"],
            "width": int(row["stored_w"]),
            "height": int(row["stored_h"]),
            "model_id": cfg.model_id,
            "prompts": [p for p, _ in cfg.prompts()],
            "transformers_version": transformers.__version__,
            "box_threshold": RAW_BOX_THRESHOLD,
            "text_threshold": RAW_TEXT_THRESHOLD,
            "seconds": round(secs, 2),
            "detections": dets,
        }
        cfg.raw_dir.mkdir(parents=True, exist_ok=True)
        raw_json(cfg, row["image_id"]).write_text(
            json.dumps(record, indent=1), encoding="utf-8"
        )
        log.info(
            "DINO %d/%d | %s | %d raw boxes | %.1f s",
            n,
            len(todo),
            row["image_id"],
            len(dets),
            secs,
        )
    return seconds


def raw_json(cfg: DinoConfig, image_id: str) -> Path:
    """Path of the raw DINO cache file of one image for ``cfg``."""
    return cfg.raw_dir / f"{image_id}.json"


def load_finals(
    rows: list[dict[str, str]], cfg: DinoConfig, blog: StageBLog
) -> dict[str, list]:
    """Run Stage B on the cached raw file of every row."""
    return {
        r["image_id"]: stage_b(
            json.loads(raw_json(cfg, r["image_id"]).read_text("utf-8")), blog
        )
        for r in rows
    }


# ------------------------------------- DINO Stage B: post-processing
@dataclass
class StageBLog:
    """What Stage B removed, for the report."""

    stages: Counter = field(default_factory=Counter)
    dropped_phrases: Counter = field(default_factory=Counter)
    cross_class: list[str] = field(default_factory=list)


def map_phrase(phrase: str) -> str:
    """Map a DINO phrase to one kept class name, or '' to drop it.

    Exact match first, then keyword rules. A phrase that matches the
    keywords of two classes (e.g. 'circuit crystal osci') is dropped,
    and so is a phrase of a dropped class (DROPPED_CLASSES).
    """
    text = phrase.lower().strip()
    if text in CLASSES:
        cls = text
    else:
        hits = {
            c
            for c, keys in PHRASE_KEYS.items()
            if any(k in text for k in keys)
        }
        cls = hits.pop() if len(hits) == 1 else ""
    return cls if cls in LABEL_CLASSES else ""


def nms(
    boxes: np.ndarray, scores: np.ndarray, iou_thr: float
) -> tuple[list[int], list[tuple[int, int]]]:
    """Greedy non-maximum suppression.

    Returns (kept indices, (removed, removed_by) pairs). A box is removed
    when its IoU with a higher-scoring kept box is >= iou_thr.
    """
    iou = iou_matrix(boxes, boxes)
    removed_by = np.full(len(boxes), -1)
    keep: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        if removed_by[i] >= 0:
            continue
        keep.append(int(i))
        hit = (iou[i] >= iou_thr) & (removed_by < 0)
        hit[keep] = False
        removed_by[hit] = i
    pairs = [
        (int(j), int(removed_by[j])) for j in np.flatnonzero(removed_by >= 0)
    ]
    return keep, pairs


def single_box_filters(
    dets: list[dict], w: int, h: int, blog: StageBLog
) -> list[dict]:
    """Stage B steps b-d: clip + drop invalid, class thresholds, size.

    Size: a box is dropped when it covers more of the image than
    max_box_fraction(cls) allows (60 %, or the class's own limit).
    """
    out = []
    for d in dets:
        box = clip_boxes(np.array(d["box"]), w, h)[0]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        blog.stages["b_after_clip"] += 1
        if d["score"] < CLASS_THRESHOLDS[d["cls"]]:
            continue
        blog.stages["c_after_threshold"] += 1
        if box_area(box)[0] > max_box_fraction(d["cls"]) * w * h:
            continue
        blog.stages["d_after_size"] += 1
        out.append({**d, "box": box})
    return out


def max_box_fraction(cls: str) -> float:
    """Largest share of the image a box of this class may cover."""
    return CLASS_MAX_BOX_FRACTION.get(cls, MAX_BOX_FRACTION)


def classwise_nms(dets: list[dict]) -> list[dict]:
    """Stage B step e: NMS inside each class."""
    out = []
    for cls in LABEL_CLASSES:
        group = [d for d in dets if d["cls"] == cls]
        if group:
            keep, _ = nms(
                np.array([d["box"] for d in group]),
                np.array([d["score"] for d in group]),
                NMS_IOU,
            )
            out += [group[i] for i in keep]
    return out


def cross_class_nms(
    dets: list[dict], image_id: str, blog: StageBLog
) -> list[dict]:
    """Stage B step f: NMS across classes at IoU >= 0.9, log removals."""
    if len(dets) < 2:
        return dets
    keep, pairs = nms(
        np.array([d["box"] for d in dets]),
        np.array([d["score"] for d in dets]),
        CROSS_NMS_IOU,
    )
    for j, i in pairs:
        blog.cross_class.append(
            f"{image_id}: {dets[j]['cls']} {dets[j]['score']:.2f} removed "
            f"by {dets[i]['cls']} {dets[i]['score']:.2f}"
        )
    return [dets[i] for i in sorted(keep)]


def stage_b(raw: dict[str, Any], blog: StageBLog) -> list[dict]:
    """Turn one raw DINO record into final detections (steps a-f).

    Each final detection: cls, score, box (xyxy, clipped). Small boxes
    are never dropped; an image may end with zero boxes.
    """
    dets = []
    blog.stages["raw"] += len(raw["detections"])
    for d in raw["detections"]:
        cls = map_phrase(d["phrase"])
        if not cls:
            blog.dropped_phrases[d["phrase"]] += 1
            continue
        dets.append({"cls": cls, "score": d["score"], "box": d["box_xyxy"]})
    blog.stages["a_after_mapping"] += len(dets)
    dets = single_box_filters(dets, raw["width"], raw["height"], blog)
    dets = classwise_nms(dets)
    blog.stages["e_after_class_nms"] += len(dets)
    dets = cross_class_nms(dets, raw["image_id"], blog)
    blog.stages["f_after_cross_nms"] += len(dets)
    return dets


def report_stage_b(blog: StageBLog, finals: dict[str, list]) -> None:
    """Print box counts after each Stage B step, drops and per class."""
    print("\n=== Stage B ===")
    for name in [
        "raw",
        "a_after_mapping",
        "b_after_clip",
        "c_after_threshold",
        "d_after_size",
        "e_after_class_nms",
        "f_after_cross_nms",
    ]:
        print(f"  {name:<18}: {blog.stages[name]}")
    print(
        f"  dropped phrases ({sum(blog.dropped_phrases.values())}): "
        f"{blog.dropped_phrases.most_common(10)}"
    )
    print(f"  cross-class removals: {len(blog.cross_class)}")
    for line in blog.cross_class:
        log.debug("cross-class: %s", line)
    per_class = Counter(d["cls"] for ds in finals.values() for d in ds)
    images_with = Counter(
        c for ds in finals.values() for c in {d["cls"] for d in ds}
    )
    for cls in LABEL_CLASSES:
        print(
            f"  {cls:<19}: {per_class[cls]} boxes in {images_with[cls]} images"
        )
    zero = sum(1 for ds in finals.values() if not ds)
    print(f"  images with zero boxes: {zero} of {len(finals)}")


# ------------------------------------------------------ COCO writing
def dino_box_to_coco(box_xyxy: Any) -> list[float]:
    """Absolute [x1, y1, x2, y2] -> COCO [x, y, w, h], 2 decimals."""
    return [round(float(v), 2) for v in xyxy_to_xywh(box_xyxy)[0]]


def coco_licenses(rows: list[dict[str, str]]) -> dict[tuple, int]:
    """Give each distinct (licence, licence_url) a COCO licence id."""
    pairs = sorted({(r["licence"], r["licence_url"]) for r in rows})
    return {pair: n for n, pair in enumerate(pairs, 1)}


def build_coco(
    rows: list[dict[str, str]], finals: dict[str, list]
) -> tuple[dict, dict]:
    """Build strict COCO (no extra fields) and the scores file.

    Returns (coco dict, {annotation id: DINO score}).
    """
    lic = coco_licenses(rows)
    coco: dict[str, Any] = {
        "info": {
            "description": "PCB components, auto-labelled by "
            "Grounding DINO-tiny",
            "version": "1.0",
            "year": datetime.now(UTC).year,
            "url": "",
            "date_created": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        "licenses": [
            {"id": i, "name": n, "url": u} for (n, u), i in lic.items()
        ],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i, "name": c, "supercategory": "pcb_component"}
            for i, c in enumerate(LABEL_CLASSES, 1)
        ],
    }
    scores: dict[str, float] = {}
    for row in rows:
        coco["images"].append(
            {
                "id": int(row["image_id"]),
                "file_name": row["file_name"],
                "width": int(row["stored_w"]),
                "height": int(row["stored_h"]),
                "license": lic[(row["licence"], row["licence_url"])],
            }
        )
        for det in finals[row["image_id"]]:
            ann_id = len(coco["annotations"]) + 1
            x, y, w, h = dino_box_to_coco(det["box"])
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": int(row["image_id"]),
                    "category_id": LABEL_CLASSES.index(det["cls"]) + 1,
                    "bbox": [x, y, w, h],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            scores[str(ann_id)] = det["score"]
    return coco, scores


# ------------------------------------------------ overlays (gate + Step 6)
def draw_overlay(src: Path, dets: list[dict], out: Path) -> None:
    """Draw boxes (class colour, short name, score) on a stored image."""
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    for d in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        color = CLASS_COLORS[d["cls"]]
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        cv2.putText(
            img,
            f"{SHORT[d['cls']]} {d['score']:.2f}",
            (x1 + 2, max(y1 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def coco_to_dets(coco: dict, scores: dict) -> dict[str, list]:
    """Read final detections back from the COCO file, per image id."""
    out: dict[str, list] = {str(i["id"]): [] for i in coco["images"]}
    for a in coco["annotations"]:
        out[str(a["image_id"])].append(
            {
                "cls": LABEL_CLASSES[a["category_id"] - 1],
                "score": scores[str(a["id"])],
                "box": xywh_to_xyxy(a["bbox"])[0],
            }
        )
    return out


def pick_overlay_rows(
    rows: list[dict[str, str]], gate: set[str], n: int
) -> list[dict[str, str]]:
    """n random non-gate images (fixed seed), incl. a portrait and the
    widest image."""
    pool = [r for r in rows if r["image_id"] not in gate]
    ratio = {
        r["image_id"]: int(r["stored_w"]) / int(r["stored_h"]) for r in pool
    }
    widest = max(pool, key=lambda r: ratio[r["image_id"]])
    portraits = [r for r in pool if ratio[r["image_id"]] < 1]
    picks = [widest] + random.Random(SEED).sample(
        portraits, min(1, len(portraits))
    )
    rest = [r for r in pool if r not in picks]
    picks += random.Random(SEED).sample(rest, n - len(picks))
    return picks


# ------------------------------------------------ label / validate cmds
def run_validation() -> list[str]:
    """3-layer validation of annotations.json against the stored files."""
    source_files = {r["file_name"] for r in read_csv(SOURCES_CSV)}
    errors = validate_coco(
        COCO_PATH, IMAGES_DIR, SCORES_PATH, source_files, full_decode=True
    )
    print_report(errors)
    return errors


def gate_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The 10 gate images: from data/gate_images.json if it exists,
    else a fixed-seed sample (saved), so every model sees the same 10."""
    if GATE_FILE.exists():
        ids = set(json.loads(GATE_FILE.read_text(encoding="utf-8")))
        return [r for r in rows if r["image_id"] in ids]
    gate = random.Random(SEED).sample(rows, GATE_SIZE)
    GATE_FILE.write_text(
        json.dumps(sorted(r["image_id"] for r in gate)), encoding="utf-8"
    )
    return gate


def run_gate(rows: list[dict[str, str]], cfg: DinoConfig) -> None:
    """Label the 10 gate images, save overlays, report time per image."""
    gate = gate_rows(rows)
    seconds = run_stage_a(gate, cfg)
    blog = StageBLog()
    finals = load_finals(gate, cfg, blog)
    out_dir = ROOT / "outputs" / "gate" / cfg.tag
    for r in gate:
        draw_overlay(
            IMAGES_DIR / r["file_name"],
            finals[r["image_id"]],
            out_dir / r["file_name"],
        )
    report_stage_b(blog, finals)
    if seconds:
        print(
            f"\nseconds per image: mean {np.mean(seconds):.1f}, "
            f"min {min(seconds):.1f}, max {max(seconds):.1f}"
        )
    print(f"overlays in {out_dir}")


def cmd_label(args: argparse.Namespace) -> None:
    """Stage A (cached, resumable), Stage B, write COCO, validate.

    --gate: only the 10 gate images, with overlays.
    --stage-a-only: only cache raw detections (used on the Kaggle GPU).
    """
    cfg = DinoConfig(model=args.model, per_class=args.per_class)
    rows = sorted(read_csv(SOURCES_CSV), key=lambda r: int(r["image_id"]))
    if args.gate:
        run_gate(rows, cfg)
        return
    run_stage_a(rows, cfg)
    if args.stage_a_only:
        return
    blog = StageBLog()
    finals = load_finals(rows, cfg, blog)
    report_stage_b(blog, finals)
    coco, scores = build_coco(rows, finals)
    COCO_PATH.write_text(json.dumps(coco, indent=1), encoding="utf-8")
    SCORES_PATH.write_text(json.dumps(scores, indent=1), encoding="utf-8")
    log.info(
        "wrote %d images, %d annotations",
        len(coco["images"]),
        len(coco["annotations"]),
    )
    if run_validation():
        sys.exit(1)


def secret_values() -> list[str]:
    """Values from the local .env (if any), to keep them out of the zip."""
    env = ROOT / ".env"
    if not env.exists():
        return []
    lines = env.read_text(encoding="utf-8").splitlines()
    return [
        line.split("=", 1)[1].strip()
        for line in lines
        if "=" in line and line.split("=", 1)[1].strip()
    ]


def cmd_pack(args: argparse.Namespace) -> None:
    """Write outputs/kaggle_upload.zip: images + what `label` needs.

    Never includes .env or .venv. Every file is scanned for the .env
    values; the zip is deleted if one is found. Values are not printed.
    """
    import zipfile

    files = [ROOT / f for f in KAGGLE_FILES]
    files += sorted(IMAGES_DIR.glob("*.jpg"))
    secrets = [s.encode() for s in secret_values()]
    KAGGLE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(KAGGLE_ZIP, "w", zipfile.ZIP_STORED) as zf:
        for path in files:
            data = path.read_bytes()
            if any(s in data for s in secrets):
                zf.close()
                KAGGLE_ZIP.unlink()
                sys.exit(f"STOP: a .env value was found in {path.name}")
            zf.writestr(path.relative_to(ROOT).as_posix(), data)
    print(
        f"{KAGGLE_ZIP.name}: {len(files)} files, "
        f"{KAGGLE_ZIP.stat().st_size / 1e6:.1f} MB, no .env values found"
    )


def cmd_validate(args: argparse.Namespace) -> None:
    """Validate annotations.json; exit code 1 on any error."""
    sys.exit(1 if run_validation() else 0)


def dino_classes(dets: list[dict]) -> str:
    """Short codes of the classes DINO found, e.g. 'CON; IC' or 'none'."""
    return dino_classes_set({d["cls"] for d in dets})


def dino_classes_set(found: set[str]) -> str:
    """Short codes for a set of class names, in class order, or 'none'."""
    return "; ".join(SHORT[c] for c in CLASSES if c in found) or "none"


def write_handcheck_page(
    picks: list[dict],
    dets: dict,
    path: Path,
    csv_path: Path,
    start: int,
    overlay_dir: str,
) -> None:
    """One HTML page: the numbered overlays and what DINO found.

    ``overlay_dir`` is the overlay folder name next to the page.
    """
    legend = ", ".join(f"{s} = {c}" for c, s in SHORT.items())
    parts = [
        "<html><body style='font-family:sans-serif;max-width:1100px'>",
        f"<h2>Hand-check: images {start}-{start + len(picks) - 1}</h2>",
        f"<p>Codes: {legend}.<br>In {csv_path.name}, column "
        "really_present, type the codes of the parts you can really see "
        "(e.g. <b>CON; IC</b>), or <b>none</b>. Boxes show what DINO "
        "found.</p>",
    ]
    for n, r in enumerate(picks, start):
        ds = dets[r["image_id"]]
        parts.append(
            f"<h3>{n}. image {r['image_id']} — DINO found: "
            f"{dino_classes(ds)} ({len(ds)} boxes)</h3>"
            f"<img src='{overlay_dir}/{r['file_name']}' style='width:100%'>"
        )
    path.write_text("\n".join(parts + ["</body></html>"]), encoding="utf-8")


def write_handcheck_csv(
    picks: list[dict], dets: dict, csv_path: Path, start: int
) -> None:
    """Hand-check CSV with DINO's classes filled in; the owner types the
    really_present column. An already filled file is never overwritten."""
    old = read_csv(csv_path)
    if any(r.get("really_present", "").strip() for r in old):
        log.warning("%s already filled in: not overwritten", csv_path)
        return
    rows = [
        {
            "no": n,
            "image_id": r["image_id"],
            "dino_present": dino_classes(dets[r["image_id"]]),
            "really_present": "",
        }
        for n, r in enumerate(picks, start)
    ]
    write_csv(csv_path, rows, HANDCHECK_FIELDS)


def pick_second_rows(
    rows: list[dict[str, str]], exclude: set[str], n: int
) -> list[dict[str, str]]:
    """n random images (seed 42) that are not in ``exclude``."""
    pool = [r for r in rows if r["image_id"] not in exclude]
    return random.Random(SEED).sample(pool, n)


def draw_all_overlays(rows: list[dict[str, str]], dets: dict) -> None:
    """Draw the final boxes on every stored image (outputs/overlays_all/).

    For browsing only: do not tune Stage B on what is seen here, because
    it includes val and test images.
    """
    out_dir = ROOT / "outputs" / "overlays_all"
    for r in rows:
        draw_overlay(
            IMAGES_DIR / r["file_name"],
            dets[r["image_id"]],
            out_dir / r["file_name"],
        )
    total = sum(len(dets[r["image_id"]]) for r in rows)
    print(f"{len(rows)} overlays ({total} boxes) in {out_dir}")


def cmd_overlays(args: argparse.Namespace) -> None:
    """Overlays + hand-check page and CSV.

    First round: 10 non-gate images (incl. a portrait and the widest).
    --second: 20 more random images (seed 42), excluding the gate images
    (used to tune thresholds) and the first 10. --all: every image, no
    hand-check files. Reads labels only.
    """
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    dets = coco_to_dets(
        coco, json.loads(SCORES_PATH.read_text(encoding="utf-8"))
    )
    gate = set(json.loads(GATE_FILE.read_text(encoding="utf-8")))
    rows = sorted(read_csv(SOURCES_CSV), key=lambda r: int(r["image_id"]))
    if args.all:
        draw_all_overlays(rows, dets)
        return
    if args.second:
        first = {r["image_id"] for r in read_csv(HANDCHECK_CSV)}
        picks = pick_second_rows(rows, gate | first, args.n or 20)
        page, csv_path, start = HANDCHECK2_HTML, HANDCHECK2_CSV, 11
        folder = "overlays_2"
    else:
        picks = pick_overlay_rows(rows, gate, args.n or 10)
        page, csv_path, start = HANDCHECK_HTML, HANDCHECK_CSV, 1
        folder = "overlays"
    for r in picks:
        draw_overlay(
            IMAGES_DIR / r["file_name"],
            dets[r["image_id"]],
            ROOT / "outputs" / folder / r["file_name"],
        )
        print(
            f"{r['image_id']} {r['stored_w']}x{r['stored_h']}: "
            f"{len(dets[r['image_id']])} boxes"
        )
    write_handcheck_page(picks, dets, page, csv_path, start, folder)
    write_handcheck_csv(picks, dets, csv_path, start)
    print(f"hand-check page: {page}\nhand-check sheet: {csv_path}")


def parse_codes(text: str) -> set[str] | None:
    """'CON, IC' -> {'connector', 'integrated circuit'}; 'none' -> set().

    Full class names work too. Returns None when the cell is empty.
    """
    text = text.strip()
    if not text:
        return None
    by_code = {s.lower(): c for c, s in SHORT.items()}
    by_code.update({c: c for c in CLASSES})
    found = set()
    for token in re.split(r"[;,]", text.lower()):
        token = token.strip()
        if token and token != "none":
            if token not in by_code:
                sys.exit(f"unknown code '{token}' in {HANDCHECK_CSV.name}")
            found.add(by_code[token])
    return found


def coco_class_sets() -> dict[str, set[str]]:
    """Classes present per image id in the current annotations.json."""
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    out: dict[str, set[str]] = {str(i["id"]): set() for i in coco["images"]}
    for a in coco["annotations"]:
        out[str(a["image_id"])].add(names[a["category_id"]])
    return out


def tally(rows: list[dict], dino_of: dict[str, set], classes: list[str]):
    """Per-class tp/fp/fn/tn counts: DINO's classes vs really_present."""
    counts = {c: Counter() for c in classes}
    key = {
        (True, True): "tp",
        (True, False): "fp",
        (False, True): "fn",
        (False, False): "tn",
    }
    for r in rows:
        real = parse_codes(r["really_present"])
        if real is None:
            sys.exit(f"row {r['no']}: really_present is empty")
        for c in classes:
            counts[c][key[(c in dino_of[r["image_id"]], c in real)]] += 1
    return counts


def cmd_handcheck_report(args: argparse.Namespace) -> None:
    """Per-class image-level agreement between DINO and the hand-check,
    over every hand-check CSV that exists (handcheck.csv, handcheck2.csv).

    --from-coco: DINO's classes come from the current annotations.json
    (kept classes only) instead of the dino_present column saved in the
    CSV; rows whose classes changed are listed.
    """
    rows = [r for p in (HANDCHECK_CSV, HANDCHECK2_CSV) for r in read_csv(p)]
    saved = {
        r["image_id"]: parse_codes(r["dino_present"]) or set() for r in rows
    }
    classes = CLASSES
    dino_of = saved
    if args.from_coco:
        classes, dino_of = LABEL_CLASSES, coco_class_sets()
        for r in rows:
            old = saved[r["image_id"]] & set(LABEL_CLASSES)
            new = dino_of[r["image_id"]]
            if old != new:
                print(
                    f"row {r['no']} ({r['image_id']}): "
                    f"{dino_classes_set(old)} -> {dino_classes_set(new)}"
                )
    counts = tally(rows, dino_of, classes)
    source = "annotations.json" if args.from_coco else "saved CSV column"
    print(
        f"hand-check of {len(rows)} images (presence only), DINO from {source}"
    )
    print(
        f"{'class':<20}{'really':>7}{'DINO':>6}{'both':>6}"
        f"{'agree':>7}{'precision':>11}{'recall':>8}"
    )
    for c in classes:
        k = counts[c]
        prec = k["tp"] / (k["tp"] + k["fp"]) if k["tp"] + k["fp"] else 0
        rec = k["tp"] / (k["tp"] + k["fn"]) if k["tp"] + k["fn"] else 0
        print(
            f"{c:<20}{k['tp'] + k['fn']:>7}{k['tp'] + k['fp']:>6}"
            f"{k['tp']:>6}{(k['tp'] + k['tn']) / len(rows):>7.0%}"
            f"{prec:>11.0%}{rec:>8.0%}"
        )
    print("Small sample: one image changes a value by 10 points or more.")


# --------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser with one sub-parser per command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("scrape", help="find candidate images")
    p.add_argument("--depth", type=int, default=MAX_DEPTH)
    p.add_argument("--max-pages", type=int, default=120)
    p.add_argument("--max-files", type=int, default=1500)
    p.set_defaults(func=cmd_scrape)
    p = sub.add_parser("download", help="download, resize, deduplicate")
    p.add_argument("--target", type=int, default=TARGET_IMAGES)
    p.add_argument(
        "--max-mb",
        type=float,
        default=DOWNLOAD_MAX_MB,
        help="skip originals larger than this (slow to download)",
    )
    p.set_defaults(func=cmd_download)
    p = sub.add_parser("sheets", help="contact sheets for visual cleanup")
    p.add_argument("--ids", nargs="*", help="only these image ids")
    p.set_defaults(func=cmd_sheets)
    p = sub.add_parser("delete", help="delete images by id")
    p.add_argument("ids", nargs="+", help="image ids (Commons page ids)")
    p.set_defaults(func=cmd_delete)
    add_label_parsers(sub)
    return parser


def add_label_parsers(sub: Any) -> None:
    """Sub-parsers for labeling: label, validate, overlays, pack."""
    p = sub.add_parser("label", help="DINO labels -> annotations.json")
    p.add_argument(
        "--gate", action="store_true", help="only the 10 gate images"
    )
    p.add_argument("--model", choices=sorted(DINO_MODELS), default="tiny")
    p.add_argument(
        "--per-class", action="store_true", help="one prompt per class"
    )
    p.add_argument(
        "--stage-a-only",
        action="store_true",
        help="only cache raw detections (Kaggle GPU run)",
    )
    p.set_defaults(func=cmd_label)
    p = sub.add_parser("validate", help="3-layer COCO validation")
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("overlays", help="overlays + hand-check page/CSV")
    p.add_argument(
        "--n", type=int, default=None, help="10, or 20 with --second"
    )
    p.add_argument(
        "--second",
        action="store_true",
        help="20 more random images (not gate, not the first 10)",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="every image -> outputs/overlays_all/ (browsing only)",
    )
    p.set_defaults(func=cmd_overlays)
    p = sub.add_parser("pack", help="zip images + label code for Kaggle")
    p.set_defaults(func=cmd_pack)
    p = sub.add_parser("handcheck-report", help="DINO vs owner, per class")
    p.add_argument(
        "--from-coco",
        action="store_true",
        help="DINO classes from the current annotations.json",
    )
    p.set_defaults(func=cmd_handcheck_report)


def setup_logging(log_file: Path) -> None:
    """Log INFO and up to the console, and everything to ``log_file``.

    The file also gets DEBUG lines (every HTTP request with status and
    time, every dropped file), so a run can be monitored or checked
    afterwards. The User-Agent contact is never logged.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    to_file = logging.FileHandler(log_file, encoding="utf-8")
    to_file.setLevel(logging.DEBUG)
    for handler in (console, to_file):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.DEBUG)


def main() -> None:
    """Parse the command line and run the chosen subcommand."""
    setup_logging(LOG_FILE)
    args = build_parser().parse_args()
    log.info("=== start: %s ===", " ".join(sys.argv[1:]))
    start = time.perf_counter()
    args.func(args)
    log.info("=== done in %.0f s ===", time.perf_counter() - start)


if __name__ == "__main__":
    main()
