# Augle A.I. intern assignment: PCB components

Pipeline: scrape PCB images → auto-label with Grounding DINO-tiny (COCO JSON)
→ train a custom PyTorch CNN → Streamlit RAG auditor with tool calling.

> Status: work in progress. Phase 1, Step 0 (setup) done.

## Environment
- Python **3.12.10** (64-bit, python.org), Windows, CPU only.
  Code uses a GPU if one is available, otherwise the CPU.
- Exact package pins are added to `requirements.txt` at the end of Phase 1.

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
_Full section to be written at the end of Phase 1._

### Label quality (read this first)
The boxes in `annotations.json` come from Grounding DINO-tiny, run with
one text prompt per class on a Kaggle T4 GPU. They are **reliable only
for "connector"**. For "integrated circuit", "capacitor", "resistor" and
"crystal oscillator" they are weak: most parts are missed or get the
wrong class. The labels measure **what DINO sees, not the truth**, so
any model trained on them learns to agree with DINO. A hand-check of 10
images gives per-class numbers (see the Phase 1 journal). Per-class
score thresholds and size limits were tuned on 10 "gate" images only.

## Phase 2: training
_To be written._

## Phase 3: LLM auditor
_To be written._

## Image licences
Every image comes from Wikimedia Commons. URL, author and licence for each
file are listed in `sources.csv`.
