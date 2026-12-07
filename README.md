# Augle A.I. intern assignment: PCB components

Pipeline: scrape PCB images → auto-label with Grounding DINO-tiny (COCO JSON)
→ train a custom PyTorch CNN → Streamlit RAG auditor with tool calling.

> Status: Phase 1 (data collection and labeling) done. Phases 2 and 3 in
> progress.

## Environment
- Python **3.12.10** (64-bit, python.org), Windows, CPU only.
  Code uses a GPU if one is available, otherwise the CPU.
- Exact package pins are added to `requirements.txt` at the end of the
  project (`pip freeze`, saved as UTF-8).

## Setup (PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
Copy-Item .env.example .env   # then fill in the values
```

`.env` holds `SCRAPER_CONTACT` (needed by Wikimedia's robot policy) and the
LLM keys for Phase 3. It is never committed.

## Files
| File | Role |
|---|---|
| `collect_and_annotate.py` | Phase 1: scrape, label with DINO, write and validate COCO JSON |
| `dataset.py` | Phase 1/2: Dataset class and all OpenCV preprocessing |
| `train.py` | Phase 2: CNN, training loop, LR scheduler, tracking |
| `llm_auditor.py` | Phase 3: RAG pipeline, tool calling, demo queries |

## Phase 1: data collection and labeling

### Result
- **164 PCB photos** from Wikimedia Commons in `data/images/` (69 MB):
  short side at least 1,024 px, long side at most 2,048 px, aspect at most
  2:1, JPEG quality 90, no EXIF, 0 exact or near (dHash) duplicates.
  `sources.csv` has URL, author and licence for every file.
- **`annotations.json`**: strict COCO, 4 classes (integrated circuit,
  capacitor, resistor, connector), 1,017 boxes; DINO scores in
  `annotation_scores.json`. Passes jsonschema, logic checks and the
  pycocotools load.
- **`splits.json`**: 116 / 24 / 24 images (train / val / test), seed 42;
  every uploader is in one split only. The rule (`make_splits()` in
  `dataset.py`):
  1. One group per uploader.
  2. A group above 26 % of the images (`MAX_GROUP_FRAC = 0.26`, i.e. more
     than 42.6 of 164) is regrouped by uploader + Commons category; a group
     still above 26 % would be split by image (not needed).
  3. Whole groups go to the splits: shuffled with seed 42, largest first,
     each into the split furthest below its 70/15/15 target.
  4. An uploader left in two splits has the extra images moved into the
     split holding most of their images (listed under `moved`; 1 image).

  `norm_stats.json`: train-split RGB mean/std.
  `configs/cnn_targets.json`: the Phase 2 connector threshold (>= 4
  boxes = train median), written once and never recomputed.

### How to run (in order)
```powershell
python collect_and_annotate.py scrape            # crawl Commons -> data/candidates.csv
python collect_and_annotate.py download          # -> data/images/, sources.csv
python collect_and_annotate.py sheets            # contact sheets for the visual check
python collect_and_annotate.py delete <ids...>   # remove non-PCB photos (blocked in rejected.csv)
python collect_and_annotate.py download --target 164   # re-run check: "0 downloaded, 164 skipped"
python collect_and_annotate.py label --model tiny --per-class   # Stage B + COCO + validation
python collect_and_annotate.py validate          # 3-layer check, exit code 0
python collect_and_annotate.py overlays          # 10 overlays + hand-check page/CSV
python collect_and_annotate.py overlays --second # 20 more (outputs/overlays_2/)
python collect_and_annotate.py handcheck-report --from-coco
python dataset.py                                # validate, splits, norm stats, one batch
python -m pytest -q                              # 35 tests incl. the box transform test
```
The raw DINO output is committed in `data/dino_raw/tiny_perclass/`, so
`label` above re-uses it and does not run DINO again.
The `outputs/` folder is not in git: its pages and images (hand-check
pages, overlays, contact sheets, augmented samples) are regenerated with
`overlays` and `overlays --second` (and `sheets`, `python dataset.py`).

### How the raw DINO output was made (Kaggle GPU)
One prompt per class costs 5 DINO passes per image: about 2-5 hours on
the laptop CPU, 7 minutes on a free Kaggle T4 GPU. The GPU does not change
DINO's output (same boxes on CPU and GPU for a test image), only the time.
1. `python collect_and_annotate.py pack` writes `outputs/kaggle_upload.zip`
   (images, `sources.csv`, gate list, 3 code files; `.env` is never
   included and every file is scanned for `.env` values).
2. Upload it as a private Kaggle dataset; notebook with GPU T4 and
   Internet on; `pip install transformers==5.26.0 jsonschema`; copy the
   dataset to `/kaggle/working/augle` and run there:
   `python collect_and_annotate.py label --model tiny --per-class --stage-a-only`
3. Zip `data/dino_raw/tiny_perclass/`, download it and extract it into the
   same folder here.

### Post-processing (Stage B)
In this order: phrase to class (phrases of dropped classes are removed and
logged); clip to the image and drop empty boxes; score >= 0.20; size
limit (30 % of the image for every class, because DINO boxes the whole
board for every prompt); class-wise NMS; cross-class NMS (IoU >= 0.9, the
higher score wins). Small boxes are never dropped; images with zero boxes
are kept (14 of 164). Thresholds and size limits were tuned on 10 "gate"
images only. "Crystal oscillator" was dropped after the hand-check.

### Label quality (read this first)
The labels measure **what DINO sees, not the truth**: any model trained on
them learns to agree with DINO. **No class is reliable.**

The 30-image hand-check was prepared with AI assistance (an AI model viewed the overlays and listed the parts), and every row was reviewed by the owner.

It checks, per image, whether each part type is really present (10 random
images plus 20 more, none of them used to tune thresholds). Numbers on the
final 4-class labels:

| Class | DINO said | Really present | Both | Precision | Recall |
|---|---|---|---|---|---|
| connector | 28 | 15 | 15 | 54 % | 100 % |
| capacitor | 10 | 20 | 7 | 70 % | 35 % |
| resistor | 6 | 13 | 4 | 67 % | 31 % |
| integrated circuit | 6 | 17 | 2 | 33 % | 12 % |

- Connector: DINO finds the real connectors, but about half of its
  "connector" calls are wrong (buttons, coils, sub-boards).
- Integrated circuit, capacitor, resistor: most real parts are missed, so
  "absent" in the labels is often wrong.
- "Crystal oscillator" was dropped: right in 2 of 14 calls (14 %).
- When the crystal class was dropped, about 95 boxes came back (crystal
  boxes no longer removed other boxes on the same spot: connector
  675 -> 740, capacitor 94 -> 118). They **may include false alarms**.
- 30 images is a small sample: one image moves a value by 3-10 points.
- Phase 2 target for connectors, "CON >= 4", means **"DINO drew 4 or more
  connector boxes"**, not "4 real connectors".

### Limits
- Boxes only, no masks (the PDF allows boxes and/or masks).
- `dataset.py` resizes straight to 256x256, so the aspect ratio is
  distorted; rotation (up to 15 degrees) makes boxes a little loose
  (corner envelope).
- One uploader has 43 of 164 photos (26.2 %). The agreed group limit was
  "about 25 %"; the code uses 26 % so that their 42 photos from one
  category (25.6 %) stay in one group instead of being spread photo by
  photo over train, val and test. Their 43rd photo is from another
  category, so it formed its own 1-image group, was placed in val and was
  moved to train by step 4. All 43 are in train (DECISIONS.md, "Split
  rule as the code applies it").

## Phase 2: training
_To be written._

## Phase 3: LLM auditor
_To be written._

## Image licences
Every image comes from Wikimedia Commons. URL, author and licence for each
file are listed in `sources.csv`.
