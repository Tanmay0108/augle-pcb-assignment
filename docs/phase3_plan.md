# Phase 3 plan: LLM auditor (approved 2026-12-08)

First draft 2026-12-08 11:06 IST (after commit `b7f0645`); revised after a 12-point review and the owner's corrections, approved the same day.
[PDF] = in the assignment PDF; [OURS] = our own choice. "Not specified" = the PDF says nothing.

## 0. Starting point (checked 2026-12-08)
- `python -m pytest -q`: 72 passed. Tags `phase1-done` = `9e7218d`, `phase2-done` -> `0711a83` (local and GitHub).
- Installed: chromadb 1.5.9, sentence-transformers 6.3.0, openai 3.65.0; bge-small-en-v1.5 cached. streamlit not installed. `chroma_db/` git-ignored.
- Data: annotations.json 164 images, 1,017 boxes; metrics.jsonl 28 lines, best `select_ap` 0.5905 at epoch 18 (`is_best` at epochs 6, 7, 8, 13, 18).
- Groq (key not printed): 11 models; `supported_features` lists `tools` for gpt-oss-120b, gpt-oss-20b, gpt-oss-safeguard-20b, qwen3.8-27b; no shutdown dates. Live: gpt-oss-120b called `class_distribution {"split": "train"}`. 1,000 requests/day, 8,000 tokens/min. A listed feature is not proof: qwen lists `tools` and failed our test.

## 1. Files
| File | What it does | Tag |
|---|---|---|
| `llm_auditor.py` | Core logic: build chunks, embed and store, retrieve, retrieval log, tool definitions and dispatcher, LLM chain with fallback, tool loop, demo. Commands `ingest`, `ask "<q>"`, `demo [--cached] [--force-fail groq]` | [PDF] |
| `auditor_tools.py` | The two tool functions. Change: `find_small_boxes` also returns every flagged image with its count | [OURS] helper |
| `auditor_app.py` | Streamlit, UI only; model and store loaded once; each question answered on its own (no chat memory); shows chunks with scores, tool call, model used | [OURS] |
| `tests/test_llm_auditor.py` | Tests without LLM or network (section 6) | [OURS] |
| `results/phase3/` | `demo_log.md` + `.jsonl` (pasted into the README), `demo_cache.json`, one sample of the retrieval log | [PDF] logged output in README; rest [OURS] |
| `logs/retrieval.log` | Every question (CLI, demo, app): time, query, per chunk rank, id, type, similarity (1 - cosine distance), full text. Git-ignored | [OURS] owner request |
| `.env.example` | Key names only, no values | [OURS] |

## 2. The two tools [PDF: a tool parses the JSON and computes areas; 2 tool-call scenarios]
- `find_small_boxes`: area from each bbox; flags area < 0.25 % of the image or short side < 32 px (our threshold; not specified). Returns up to 10 boxes plus **all flagged images with counts** (today 28 boxes, 17 images).
- `class_distribution(split)`: boxes and images per class, shares, imbalance ratio (10.57 all, 9.73 train).
- Dispatcher: only these two names; arguments checked; errors go back to the model as a tool result.
- Instruction to the model: use a tool **only** for small-box questions and class counts or imbalance; otherwise answer from the chunks. [OURS]

## 3. Chunks and embeddings [PDF: chunk and embed the COCO JSON and the metrics log]
Chunks are short English sentences built from the data, not raw JSON slices (slices cut objects; numbers in JSON embed badly). [OURS]
- **COCO:** 1 per image (file, size, split, boxes per class, smallest box; images with zero boxes say so); 1 per class (boxes, images, smallest box, and median width, median height, median area % of the image; the chunk says these three are each calculated separately, so together they do not describe one real box); 1 overview (counts, the `info` block, and the warning that labels come from Grounding DINO with weak recall, citing the 30-image hand-check in DECISIONS.md as its source).
- **metrics.jsonl:** 1 per epoch plus 1 run summary: the best epoch from the last `is_best` line, named "best validation score (select_ap)", with the selection rule from `run_config.json`. A stop reason only if a file records it. Main run only.
- bge-small (normalized; query prefix as the model card says), embeddings passed to ChromaDB ourselves (no default model download), cosine distance, `ingest` rebuilds the collection. `ask`, `demo` and the app build the store if it is missing.
- **Retrieval:** 4 chunks = 2 summary chunks (class, overview, run summary) + 2 detail chunks (image, epoch). If the question names an image id or file, that image's chunk is fetched by metadata. Chunks numbered [C1]-[C4]; the model cites them. Grounding [PDF]; citing ids [OURS].

## 4. LLM chain [PDF: the LLM calls the tool; providers and fallback OURS]
- Plain `openai` SDK; Groq `openai/gpt-oss-120b`, then OpenRouter `nvidia/nemotron-3-ultra-550b-a55b:free`. SDK retries 0, fixed timeout.
- The **whole question restarts** on the next model on: missing key (skipped with a clear message), 401, 404, 400 (incl. tool validation), 429, 5xx, timeout, connection error, empty answer, unknown tool or broken arguments.
- At most 2 tool rounds, then one final call without tools forces an answer. Temperature 0. Tokens from each response's `usage` are logged. Raw headers and keys are never logged.

## 5. Demo [PDF: at least 2 tool-call scenarios, logged output in the README]
1. "Are there suspiciously small bounding boxes, and in which images?" -> `find_small_boxes` (28 boxes, 17 images).
2. "Is the dataset class-imbalanced?" -> `class_distribution` (10.57 all, 9.73 train).
3. "What was the best validation score and in which epoch?" -> no tool; run summary chunk (0.5905, epoch 18).
4. "How big is a typical resistor box?" -> no tool; resistor class chunk (medians computed from annotations.json).

Checks per question: right tool or no tool; numbers compared with the tool result the model actually got (its split and thresholds) or with the chunk truth; normal rounding accepted. 20-second pause between questions (demo only). Logged: model used, chunks, tool call and result, answer, latency, tokens, checks. `--cached` replays a saved run and says so; a failed run never overwrites a good cache. Live running and retrieval-only questions are [OURS].

## 6. Tests (no LLM, no network) [OURS]
Chunk numbers on a tiny fake COCO (zero-box image, medians each computed separately); every box counted once; run summary uses the last `is_best` line; retrieval picks 2 summary + 2 detail chunks and the metadata path for a named image; dispatcher rejects an unknown tool and a bad split; fallback with fake clients (429, 404, empty answer, missing key, all fail); tool loop forces a final answer after 2 rounds; number check accepts rounding.

## 7. Order and checkpoints
1. Install streamlit (`-c requirements.txt`), re-pin, start the clean-venv install in the background.
2. Chunks, `ingest`, retrieval log, tests -> **Checkpoint 1:** top 4 chunks for all four questions.
3. Tool loop, chain, `demo`, forced-fail run -> **Checkpoint 2:** demo log.
4. README (logged output from all three phases; it says the phases were not run as one run because the raw DINO detections were made on a Kaggle GPU, CPU labelling being about 5 h), commit, **push by 12:40 IST**.
5. Streamlit (not dropped without asking the owner). 6. Clean-venv full check (tests, ingest, demo), final re-pin, Walkthrough, DoD report, tag `phase3-done`.

## 8. Cut order
Already cut: per-split chunks, the slow real-model retrieval test. If needed: spare OpenRouter model, then Streamlit polish. Streamlit itself only with the owner's OK. Never cut: chunk + embed + store, 2 tool-call scenarios, grounded answers, logged demo in the README (all [PDF]).

## 9. Open
Final deadline not set (the 02:20 one has passed; demo before 14 Dec). Reviewer access to the repo not shared yet.
