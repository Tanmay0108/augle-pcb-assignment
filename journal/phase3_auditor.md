# Phase 3 journal: LLM auditor

Plan: Phase 3 part of docs/phase2_3_plan.md (draft; terminal path first, Streamlit after). Started early, while Phase 2 runs, on the owner's request.

## 2026-12-07 22:15 · Auditor tool functions (no LLM yet)
Task: auditor_tools.py with plain functions over annotations.json: `find_small_boxes` (areas computed from each bbox; flags area < 0.25 % of the image or short side < 32 px, our default since the PDF gives none; smallest first, DINO score attached, list capped at 20) and `class_distribution` (boxes / images per class, shares, empty images, imbalance ratio; whole set or one split). Tests: tests/test_auditor_tools.py (5). Run: `python -m pytest -q tests/test_auditor_tools.py`.
Result: 5 passed. On annotations.json: 28 small boxes in 17 images (connector 26, capacitor 2); 1,017 boxes, imbalance ratio 10.57 (connector 740 / resistor 70), 14 images without boxes.
Why this way: tools stay testable without an LLM; llm_auditor.py will only describe and call them.
Next: Phase 2 decision first; then the RAG ingestion (chunks of annotations.json and metrics.jsonl into ChromaDB with bge-small).

## 2026-12-08 10:55 · LLM choice: Groq gpt-oss-120b main, OpenRouter Nemotron-Ultra fallback, Ollama dropped
Task: owner asked for the best free OpenRouter model and the Groq model, and to drop Ollama. Read the providers' model lists (Groq: 11 models, key works; OpenRouter: 13 free models with tool calling) and tested 7 candidates on the two demo tool questions with the real tool definitions, sending the real class_distribution result back. Files: scripts/check_llm_models.py, docs/llm_model_check.md; DECISIONS.md (LLM row, limits risk, cut order, change log), docs/handoff_phase3.md. Run: `python scripts/check_llm_models.py` (about 3 requests per model).
Result: Groq openai/gpt-oss-120b right tool and arguments 3 / 3, answer from the tool result (ratio 9.73 in 3 / 3, connector count 535 in 2 / 3), 0.5-0.8 s; OpenRouter nvidia/nemotron-3-ultra-550b-a55b:free 3 / 3, all numbers right, 2-3 s; nemotron-3.5-super-vl:free 2 / 2 (spare). Groq qwen/qwen3.8-27b invented tool names in 2 / 2; gpt-oss-20b said IC is the rarest class (it is resistor); Gemma free models 429. Limits: Groq 1,000 requests/day, 8,000 tokens/min (headers); OpenRouter free 20/min, 50/day, failed requests count (docs); 18 OpenRouter requests used today.
Why this way: measured on our own task instead of leaderboards; every model in the chain calls our tools correctly.
Next: Phase 3 plan for approval (prompt size must respect 8,000 tokens/min).

## 2026-12-08 11:06 · Phase 3 plan drafted (waiting for owner review)
Task: checked the handoff (72 tests pass, tags and git status match, streamlit not installed) and wrote docs/phase3_plan.md: files, the two tools, chunking (about 172 COCO chunks + 29 metrics chunks incl. a run summary), LLM chain, demo, tests, cut order. Listed Groq models with the key (not printed).
Result: Groq 11 models; `supported_features` has "tools" for gpt-oss-120b, gpt-oss-20b, gpt-oss-safeguard-20b, qwen3.8-27b; no shutdown dates. One live call: gpt-oss-120b called class_distribution {"split": "train"}. Limits 1,000/day (995 left), 8,000 tokens/min. OpenRouter not called.
Why this way: the run-summary chunk is proposed because similarity search cannot pick the maximum among 28 similar epoch lines.
Next: owner reviews the plan; no code before approval.

## 2026-12-08 11:40 · Phase 3 plan approved after review
Task: revised docs/phase3_plan.md with a 12-point review and the owner's corrections, then approved. DECISIONS.md: deadline update (02:20 passed, no new final deadline, push by 12:40), demo script now 4 questions (Q4 "How big is a typical resistor box?"), Phase 3 DoD tags fixed, cut order, change log.
Result: not run yet (documents only).
Why this way: Q4 makes one answer come from annotation chunks (PDF item 2); checks now test tool choice, not only numbers.
Changed: demo 3 -> 4 questions; retrieval 2 summary + 2 detail chunks; run summary from the last `is_best` line; fallback restarts the whole question; fixed 20 s pause; retrieval log added; per-split chunks and slow test cut.
Next: install streamlit, re-pin, clean-venv install in background; then chunks and ingest (checkpoint 1).

## 2026-12-08 11:54 · Chunks, ingest, retrieval and retrieval log (checkpoint 1)
Task: installed streamlit 1.68.0 (`-c requirements.txt`, no pin changed; 9 new packages), re-pinned (126 -> 135). llm_auditor.py: COCO chunks (overview, 4 class, 164 image incl. zero-box images and small-box counts), metrics chunks (28 epoch + run summary from the last is_best line, stop reason from logs/train_main_ap_s42.log), bge-small embeddings into ChromaDB (cosine), retrieval 2 summary + 2 detail with named-image lookup, logs/retrieval.log (git-ignored; sample in results/phase3/). auditor_tools.py: `is_small_box` shared rule; find_small_boxes returns all flagged images; list cap 20 -> 10. Run: `python llm_auditor.py ingest`, `python llm_auditor.py retrieve --demo`.
Result: 198 chunks stored. Top chunk per demo question: Q1 image with 3 small boxes (0.73), Q2 epoch chunk (0.61; overview with class counts 3rd), Q3 run summary (0.80, "0.5905 at epoch 18"), Q4 class-resistor (0.84; median width 350.4 px, height 278.1 px, area 4.910 %). Tests 85 passed (13 new); ruff clean. Ingest 68-156 s while a clean-venv install ran in parallel (model load 34 s, embedding 39 s).
Why this way: sentences instead of raw JSON; summary/detail split so 164 image chunks cannot crowd out the summaries.
Changed: first version had no small-box counts in image chunks and no class shares; Q1 got two images without small boxes. Added both; Q1 now gets one image with small boxes.
Problems / to improve: Q1/Q2 detail chunks are weak (similarity cannot filter on numbers); the tools carry those answers. Ingest time to re-measure without the parallel install.
Next: owner checkpoint 1; then tool loop, LLM chain and demo.

## 2026-12-08 12:16 · Phase 3 Definition of done replaced (owner)
Task: replaced the Phase 3 DoD in DECISIONS.md with the owner's list (6 [PDF], 6 [OURS]) plus agreed wording fixes; change-log entry added. Files: DECISIONS.md.
Result: not run yet (documents only). Status today: pass = chunked and stored, tools tested (85 tests), Ruff clean; not yet = the other 9 (the retrieval-log line now needs a Streamlit question in the log).
Why this way: written before the LLM loop, so the demo checks follow the criteria instead of the other way round.
Changed: was 6 mixed lines; now separate [PDF] / [OURS] lines; chunk-id citation checked by eye; Q1 must list all flagged images or say the list is partial; README demo must be live, not cached.
Next: owner review of checkpoint 1 (retrieval), then the LLM loop and the demo.

## 2026-12-08 12:43 · Step 1: class-card warning and epoch filter, re-ingest
Task: class chunks now end with "Sizes come from automatic Grounding DINO boxes; box accuracy was not measured." A question that names "epoch N" gets that epoch's chunk directly (like named images); Store keeps an epoch -> chunk id map. Files: llm_auditor.py, tests/test_llm_auditor.py. Run: `python llm_auditor.py ingest`, `python llm_auditor.py retrieve "<q>"`.
Result: 198 chunks re-stored (47.2 s). Q4 top chunk class-resistor (0.847) ends with the warning. "What was the val loss at epoch 7?": similarity alone ranked epoch 11 (0.666) above epoch 7 (0.660); the filter added epoch 7 (via named epoch). Tests 86 passed (1 new + 2 extended); ruff clean.
Why this way: similarity cannot tell epochs apart; the word "epoch" is required so bare numbers do not match.
Problems / to improve: a script wrote a backspace character instead of the regex word boundary; caught by the new test, fixed.
Next: step 2, push the ready commits.

## 2026-12-08 13:09 · Chunk fixes: empty-image list, warm-up note
Task: the overview chunk now lists the 14 image ids without boxes; epoch chunks 1-5 say "Warm-up epoch: early stopping ignores epochs 1-5." (Step 2 before this: the 4 ready commits were pushed, GitHub at d65d556.) Files: llm_auditor.py, tests/test_llm_auditor.py. Run: `python llm_auditor.py ingest`, `python llm_auditor.py retrieve --demo`.
Result: 198 chunks re-stored (31 s). "Which images have no boxes?" now gets all 14 ids from the overview (C3). Demo top cards: Q1 unchanged; Q2 overview moved C3 -> C1 (0.621); Q3 run summary C1 (0.801) + epoch 18 C2; Q4 class-resistor C1 (0.847). Tests 88 passed (2 new); ruff clean.
Why this way: owner's questions showed a partial list (2 of 14) and a confusing "new best: no" on epoch 3.
Changed: the first warm-up wording ("cannot become the best epoch") pulled warm-up epochs 2 and 4 into Q3's top 4 and pushed epoch 18 out; reworded without "best", re-measured, epoch 18 back.
Next: step 3, the LLM loop.

## 2026-12-08 13:19 · Step 3: LLM loop with tool calling and fallback
Task: llm_auditor.py gets tool definitions, a checked dispatcher (bad values go back to the model; unknown tool / broken JSON / empty answer = model failure), the system prompt (tools only for small boxes and class counts; cite [C1]-[C4]; repeat warnings; list all images or say partial), Groq -> OpenRouter chain (SDK retries 0, timeout 60 s, whole question restarts, missing key skipped), max 2 tool rounds then tool_choice "none", `ask` command, --force-fail (non-existent model name). New tests/test_llm_chain.py (17, fake clients). Run: `python llm_auditor.py ask "<q>"`.
Result: tests 105 passed; ruff clean; no function over 40 lines. Live Q1 on Groq gpt-oss-120b: find_small_boxes with default limits, 28 boxes / 17 images, 1.79 s, 3,385 tokens in / 279 out; reasoning_effort "low" accepted. Answer listed 5 images and said the full list is in the tool output; repeated the DINO warning; cited the tool as 【tool: find_small_boxes】, no [C] ids.
Problems / to improve: first live run crashed printing U+202F on the cp1252 console (the Groq call itself worked); fixed with UTF-8 stdout. Q1 uses about 3,700 tokens, above the 2,500 target: 4 demo questions may reach the 8,000 tokens/min limit. Citation brackets and missing chunk ids to tighten before the demo.
Next: step 4, the demo command.

## 2026-12-08 13:41 · Step 4: demo command, first live run (2 of 4 passed)
Task: prompt fixes (plain [C1] / [tool: name] citations, cite the chunk of a repeated warning, list all images), 【】 shown as [], `ask` prints full chunk text; `demo` command: 4 scripted questions + `--extra` (logged, unchecked), 20 s pause, expected numbers worked out from the files (Q1/Q2 from the tool result the model got, Q3 last is_best line, Q4 raw-bbox medians), checks with normal rounding, demo_log.md/.jsonl, cache only if all 4 pass, `--cached` replay. New tests/test_demo_checks.py (18). Run: `python llm_auditor.py demo --extra "<q>"`.
Result: tests 123 passed; ruff clean. Live run 13:41, all on Groq gpt-oss-120b, no 429: Q1 FAIL, Q2 FAIL, Q3 PASS (0.5905, epoch 18, [C1]), Q4 PASS (350 x 278 px, 4.9 %, [C1]); extras: 14 empty image ids listed, epoch 7 val loss 0.5534 [C3]. Tokens: Q1 3,923, Q2 1,399, Q3 1,365, Q4 1,188.
Problems / to improve: Q1 = checker bug: the answer listed all 17 images correctly, but digits inside two file names (_5155751, _6901771187) were read as invented image ids. Q2 = real model failure: no tool call, answered from the overview chunk's class counts (correct counts, no ratio). Q4 eye check: the DINO box-accuracy warning was not repeated. Cache not written (run failed).
Next: owner decision on the fixes (checker: ignore digits after "_"; prompt: tool required for small boxes / class counts even if chunks show counts; repeat the chunk warning), then re-run.

## 2026-12-08 13:58 · Step 4: three fixes, demo re-run 4 of 4 (+ 6 extra questions)
Task: checker ignores digits after "_" (file names); prompt: tools are a must for small boxes and class counts / imbalance "even if a chunk already shows counts"; prompt quotes the box warning to repeat. Re-ran the demo with 6 owner questions as extras. docs/issues.md: Issue 5 (solved), Issue 6 (open); docs/step_log.md: Step 2 marked done, Step 6 added, numbering note. Run: `python llm_auditor.py demo --extra "<q>" ...`.
Result: tests 124 passed; ruff clean. Live run 13:56, all Groq, no 429: Q1 PASS (17 of 17 images named), Q2 PASS (class_distribution split all, 10.57), Q3 PASS (0.5905, epoch 18), Q4 PASS (warning repeated, [C1]); cache saved. Extras: capacitor 179.7 x 201.2 px, 2.0 % (matches chunk), labels by Grounding DINO-tiny, epoch 7 val loss 0.5534 right; "most boxes" correctly refused; Q9 wrongly says training stopped at epoch 18 (it ran 28); Q6 "rose steadily" not supported; Q7 label-quality warning not repeated.
Problems / to improve: Issue 6 (run-summary wording, epoch lists like "6 and 18", trend chunk, second warning in rule 4). While writing Issue 6 I first wrote "val loss never beat epoch 1"; checked metrics.jsonl: wrong for this run (lowest 0.4127 at epoch 19), corrected before commit.
Next: owner decision on Issue 6; forced-failure run of the fallback.

## 2026-12-08 14:44 · Step 4 finished: chunk and rule fixes, separate logs, forced-failure run
Task: pushed 4 commits (GitHub at c338251). Run summary: stop sentence from metrics.jsonl + run_config.json (no training-log quote) and a trend (warm-up best marked ignored); epoch lists ("epochs 6 and 18"); "Size check passed." for images without small boxes; ingest checks the 512-token limit; rules for the label quality warning, unlabelled classes, facts only, file names; `demo` = 4 official questions only, new `questions` command, failed / forced runs in their own files; max_tokens per provider, cut answers = model failure. Files: llm_auditor.py, tests (3 files), results/phase3/*, docs/issues.md, docs/step_log.md, DECISIONS.md. Run: `python llm_auditor.py demo`, `demo --force-fail groq`, `questions "<q>" ...`.
Result: tests 131 passed; ruff clean; no function over 40 lines. 198 chunks, largest 342 tokens. Official demo 14:42: 4 of 4 on Groq (Q1 17 of 17 images; Q4 warning repeated); Q1 detail chunks now both images with small boxes. Forced failure 14:46: Groq 404 on all 4, OpenRouter Nemotron answered, 4 of 4, Q1 17 of 17 images. Extras (14:30): epochs 6 vs 18 right with both epochs fetched, stop epoch right, image 200737141, ICs, epoch 50, crystal oscillator right; camera answer wrong (file names read as the camera); label warning not repeated.
Problems / to improve: the first forced run (14:34) cut Nemotron's Q1 at 1,000 tokens (14 of 17 images) and still passed the checks; fixed (OpenRouter 2,500, cut answer = failure). The file-name rule did not fix the camera answer (Issue 6, open).
Next: README (Phase 3 section, logged output of all three phases), then Streamlit.

## 2026-12-08 14:52 · README: Phase 3 section, Phase 1 logged output; correction of run times
Task: README status note (phases not run as one run: raw DINO detections made on a Kaggle GPU), 135 pins and the clean-venv install check, key names, file table (llm_auditor.py, results/phase3/), test count 131; Phase 1 "Logged output" block (real lines from logs/collect.log; validate re-run 2026-12-08, exit code 0, "COCO validation: PASSED (schema, logic, pycocotools)"); Phase 3 section (flow, how to run, chunks, tools, LLM chain, how the demo is checked, logged demo output and fallback test generated from the .jsonl logs, extra questions with our verdicts, limits). Files: README.md, logs/collect.log (validate start lines), docs/step_log.md, docs/issues.md.
Result: README shows logged output for Phase 1, Phase 2 and Phase 3 (demo 14:37:32, forced failure 14:41:13, extras 14:30:40).
Changed: correction of the previous entry: the official demo ran at 14:37 (not 14:42) and the forced-failure run at 14:41 (not 14:46), as logged in the .jsonl files; step log and issues corrected. Two extra-question verdicts first written from memory were checked against the logged answers and corrected ("improve" does not mention epoch 28; "compare" has two loss arrows reversed and one guess).
Next: push; then Streamlit.

## 2026-12-08 14:55 · Streamlit app (auditor_app.py)
Task: auditor_app.py, UI only: chat input, the 4 demo questions as sidebar buttons, a "make Groq fail" switch, key status; per answer the model, time and tokens, and expanders for the 4 chunks (rank, id, type, similarity, via, text), tool calls (arguments, JSON result) and model attempts. Model and store cached once per server; no chat memory sent to the model; retrieval log source "streamlit". README: file table, how to run, Streamlit section; results/phase3/retrieval_log_sample.log refreshed (official demo run 14:36-14:37 + one app question). Run: `streamlit run auditor_app.py`.
Result: headless server health "ok" after 10.1 s, page status 200. AppTest (real retrieval and model): no exceptions, title and 4 demo buttons shown; "How big is a typical capacitor box?" answered by Groq openai/gpt-oss-120b in 1.09 s (1,220 tokens in / 84 out), expanders "Retrieved chunks (4)", "Tool calls (0)", "Model attempts"; retrieval.log "source: streamlit" entries 0 -> 1. Ruff clean.
Problems / to improve: the fail switch was not tried in the app (the code path is the logged CLI fallback test). The answer text itself was not printed by the check (the caption and panels were); no unit test for the app.
Next: final steps: full fresh-clone run, Walkthrough, Definition-of-done report, tag phase3-done.

## 2026-12-08 15:18 · No-AI fallback when every model fails (owner approved)
Task: if Groq and OpenRouter both fail, answer_question now returns a no-AI answer instead of raising: a note "AI model unavailable", the 4 chunks, and for small-box or class-count / imbalance questions (keyword match) that tool's result as sentences; provider "none"; check_answer marks it FAIL. App: second switch "Make OpenRouter fail too", yellow warning instead of "Answered by". Helpers skipped() and since() keep answer_question under 40 lines. Files: llm_auditor.py, auditor_app.py, tests/test_llm_chain.py (+7), tests/test_demo_checks.py (+1), README.md, DECISIONS.md, docs/step_log.md. Run: `python llm_auditor.py ask "<q>" --force-fail groq --force-fail openrouter`.
Result: tests 139 passed; ruff clean; no function over 40 lines. Live `ask` (small boxes, both forced): Groq 404, OpenRouter 400, no crash, answer "AI model unavailable ..." with find_small_boxes: 28 boxes in 17 images and the list. App (AppTest, both switches, "How big is a typical resistor box?"): warning shown, 4 chunks, Tool calls (0), no exceptions. 3 failed OpenRouter requests used (they count toward 50 a day).
Why this way: the user always gets real data from the files; no local model (owner).
Problems / to improve: keyword routing can miss a question that needs a tool (then chunks only).
Next: push; final steps (fresh-clone run, Walkthrough, tag phase3-done).

## 2026-12-08 15:51 · Fresh-clone run from GitHub and final re-pin
Task: cloned the repo from GitHub (a7348b7) into an empty folder; README setup exactly (new venv, `pip install -r requirements.txt`, `pip check`, `playwright install chromium`, .env from .env.example); empty Hugging Face cache (HF_HOME set to an empty folder). Final re-pin from that clean venv. Files: requirements.txt (header only), README.md (status, "Fresh-clone check" section, symlink note), DECISIONS.md (Pins row), docs/step_log.md.
Result: pip check "No broken requirements found"; validate PASSED, exit 0; dataset.py ran (split 116 / 24 / 24; norm_stats.json changed only in line endings); pytest 139 passed with the model cache still empty; overfit gate PASS 32/32, loss 0.00007; `python train.py` best epoch 18, early stop after 28, all 28 metrics.jsonl lines identical to results/phase2 (except epoch time); ingest downloaded bge-small (22 files), 198 chunks, largest 342 tokens; demo 4 of 4 on Groq with the same input token counts as the committed run; demo --cached marked "NOT a live run"; Streamlit health ok after 2.9 s. Clean `pip freeze` identical to requirements.txt (135 pins); only the header comment changed; colorama marker kept.
Why this way: the reviewer's path (clone + README) is the real reproducibility test.
Problems / to improve: not re-run: scrape/download (network) and DINO labeling (Kaggle GPU); test evaluation runs once by design. Hugging Face prints a harmless symlink warning on Windows (noted in README).
Next: Walkthrough, Definition-of-done report, tag phase3-done.

## Walkthrough: Phase 3 (in the order the code runs)
**Words used below.** *Chunk*: one short paragraph the code writes from the data (one image, one class, one epoch ...); 198 in total. *Embedding*: a list of 384 numbers that stands for the meaning of a text; similar meanings give similar numbers. *Vector store* (ChromaDB): a small database on disk (`chroma_db/`) that keeps each chunk, its numbers and its labels. *Similarity*: how close a question and a chunk are in meaning (1.0 = same). *Retrieval*: finding the 4 chunks closest to a question. *LLM*: the AI chat model that writes the answer (Groq `openai/gpt-oss-120b`; backup OpenRouter Nemotron). *Tool*: a plain Python function the LLM may ask us to run. *Prompt*: the text sent to the LLM (rules + chunks + question). *Token*: a piece of a word; models and limits count tokens. *Fallback*: trying the next model when one fails.

**Files.** `llm_auditor.py`: the whole pipeline (chunks, store, retrieval, tools wiring, LLM chain, demo, commands). `auditor_tools.py`: the two tool functions, plain Python, no LLM. `auditor_app.py`: the Streamlit chat, UI only. Tests: `tests/test_llm_auditor.py` (chunks, store, retrieval), `tests/test_llm_chain.py` (tools, model chain with fake models), `tests/test_demo_checks.py` (demo checks, logs, cache), `tests/test_auditor_tools.py`. Outputs: `results/phase3/` (demo logs, cache, retrieval sample).

**1. `python llm_auditor.py ingest` (build the store)**
- `main()` -> `build_parser()` reads the command; `cmd_ingest()` runs.
- `load_all_chunks()` reads the files and builds every chunk:
  - `coco_chunks()`: `at.box_rows()` gives one row per box (class, width, height, area share of its image). `overview_chunk()` writes the dataset summary (counts, the 14 images without boxes, the label quality warning). `class_chunk()` writes one paragraph per class; `size_medians()` takes the median width, height and area separately. `image_chunk()` writes one paragraph per photo; `at.is_small_box()` counts its suspiciously small boxes, or the chunk says "Size check passed." `split_lookup()` tells which split a photo is in; `make_chunk()` adds the labels (kind, group summary/detail, source, ids).
  - `metrics_chunks()`: `load_metrics()` reads metrics.jsonl (refuses old schema-1 lines); `epoch_chunk()` writes one paragraph per epoch (`per_code()` formats per-class values; epochs 1-5 say they are warm-up). `run_summary_chunk()` writes the run summary: `best_row()` takes the last epoch marked is_best (epoch 18), `stop_sentence()` works out why training stopped from metrics.jsonl and run_config.json, `trend_sentence()` with `direction()` describes the whole run.
- `BgeEmbedder()` loads bge-small-en-v1.5 (from the local cache, else it downloads once).
- `build_store()`: `check_lengths()` stops if any chunk is longer than the model's 512 tokens (largest: 342); then the collection is deleted and created again, and every chunk is added with its embedding. `image_ids_of()` / `epoch_ids_of()` remember which image ids and epochs exist.

**2. `python llm_auditor.py retrieve "<q>"` (search only, no LLM)**
- `load_store()` opens `chroma_db/` (or builds it if missing). `retrieve()`: the question is embedded (`BgeEmbedder.query()`, with the bge query prefix); `named_images()` and `named_epochs()` find an image id or "epoch N" written in the question, and `fetch_named()` takes those chunks directly by id; `query_group()` asks ChromaDB for the 2 closest summary chunks and the closest detail chunks; `merge_hits()` keeps 2 + 2 (named ones first, no duplicates) and sorts by similarity. Example: "How big is a typical resistor box?" -> [C1] class-resistor, similarity 0.85.
- `log_retrieval()` with `format_retrieval()` appends the question and the 4 chunks (rank, id, type, similarity, full text) to logs/retrieval.log.

**3. `python llm_auditor.py ask "<q>"` (the full answer)**
- `cmd_ask()`: `read_keys()` reads the API keys from .env (never printed), `make_clients()` makes one client per provider (none if a key is missing), `load_tool_context()` loads annotations.json, the DINO scores and splits.json for the tools.
- `ask()` = `retrieve()` + `log_retrieval()` + `answer_question()`.
- `answer_question()` tries the providers in order. For each: `skipped()` if its key is missing; with `--force-fail` the model name is replaced by one that does not exist. `try_provider()` runs `run_on_provider()` and records the attempt (`short_error()` keeps the error short); `since()` measures seconds.
- `run_on_provider()` is the tool loop: `build_messages()` = the system rules (`SYSTEM_PROMPT`) + the 4 chunks numbered [C1]-[C4] + the question; `chat()` sends it with the tool definitions from `tool_specs()`. If the model asks for a tool, `tool_round()` runs it through `run_tool()` and sends the result back; then the model answers. At most 2 tool rounds, then one call without tools. `final_text()` takes the answer; an empty answer or one cut at the token limit counts as a failure.
- `run_tool()` checks the call: an unknown tool or unreadable arguments = the model failed (`ModelError`, next model); a bad value such as split "x" goes back to the model as an error (`ToolArgError`). `small_boxes_tool()` (with `number_arg()`) calls `at.find_small_boxes()` and `compact_boxes()` shortens the rows; `distribution_tool()` calls `at.class_distribution()`.
- If every model fails: `no_llm_answer()` says "AI model unavailable", shows the 4 chunks, and if `direct_tool()` finds small-box or class-count words, runs that tool and writes its result with `describe_result()`.
- `format_answer()` prints model, attempts, chunks (full text), tool calls and the answer.

**4. `python llm_auditor.py demo` (the 4 official questions)**
- `cmd_demo()` -> `demo_env()` (store, tool data, clients, metrics) -> `run_plan()` asks the 4 `DEMO_QUESTIONS` with a 20 s pause between them; `demo_one()` calls `ask()`, `answer_record()` turns the answer into plain data, `verdict()` prints PASS / FAIL.
- `check_answer()`: `expectations()` works out the right tool and numbers from the files (Q1/Q2 from the tool result the model got, via `last_result()`; Q3 from `best_row()`; Q4 from `resistor_medians()` on the raw bboxes); `mentions()` (with `numbers_in()`) accepts normal rounding; `image_mentions()` checks Q1 names no image outside the tool result. A no-AI answer always fails.
- `run_meta()` counts passes; `demo_log_path()` picks the file: only a normal 4-of-4 run writes demo_log.md; failed runs and `--force-fail` runs get their own files. `write_demo_log()` (with `record_markdown()`, `checks_line()`) writes Markdown + JSON lines; `save_cache()` stores the 4 answers only if all passed; `show_cached()` replays them for `demo --cached`, marked "NOT a live run".
- `cmd_questions()` asks extra questions the same way and logs them in extra_questions_log.md (no checks, demo files untouched). `command_line()` records the command typed.

**5. `streamlit run auditor_app.py` (the chat app)**
- `main()` draws the page. `resources()` loads the embedding model, the store, the tool data and the clients once per server (`st.cache_resource`). `sidebar()` shows the 4 demo questions as buttons, two switches (make Groq fail; make OpenRouter fail too) and the key status. A typed or clicked question goes to `answer()` -> `la.ask()` with source "streamlit". `show_answer()` shows the answer (or a warning for a no-AI answer), the model and tokens, then `show_chunks()`, `show_tools()` and the attempts in expanders. No earlier question is sent to the model.

**6. `auditor_tools.py` (the two tools)**
- `load_json()` reads a file; `box_rows()` computes each box's width, height, area in pixels and share of its image from the bbox (not from the COCO "area" field); `is_small_box()` is the rule (area < 0.25 % of the image or short side < 32 px).
- `find_small_boxes()`: flagged boxes smallest first, counts per class, every flagged image with its count, up to 10 boxes. `class_distribution()`: boxes and images per class, shares, images without boxes, imbalance ratio, for all images or one split.

### Questions a reviewer may ask (short answers)
1. **Why sentences instead of raw JSON in the vector store?** A JSON slice cuts objects in half, and numbers inside JSON match a question badly. A sentence like "Typical resistor box: median width 350.4 px" is found by "How big is a typical resistor box?" (similarity 0.85).
2. **Why the custom tools if the chunks already have numbers?** Search cannot add up or rank 1,017 boxes; it only finds similar text. The tools compute exact results from the whole file (28 small boxes in 17 images; imbalance 10.57). The rules make the model call them for those questions.
3. **How do you know the answers are grounded?** Each answer cites [C1]-[C4] or [tool: name]; the log shows the chunks and tool results next to it. The demo checks compare the numbers with values worked out from the files at run time, never typed in.
4. **What if the model invents a tool or bad arguments?** An unknown tool or unreadable arguments counts as that model failing and the question goes to the backup; a bad value goes back to the model as an error so it can fix the call. Tested with fake models.
5. **What if Groq is down or rate-limited?** The whole question restarts on OpenRouter Nemotron (logged run: Groq forced to a real 404, Nemotron answered 4 of 4). If both fail, the app shows the data directly (chunks, and the tool result for small-box / class-count questions), marked "AI model unavailable".
6. **Why 2 summary + 2 detail chunks?** Otherwise the 164 similar image chunks fill all 4 places and push out the class and run summaries that most questions need.
7. **Why fetch images and epochs by id?** Similarity cannot tell numbers apart: for "val loss at epoch 7" it ranked epoch 11 above epoch 7. A named image or epoch is taken directly.
8. **Why bge-small and ChromaDB, and no LangChain?** bge-small runs on CPU and was chosen as stronger than MiniLM for retrieval (a decision in DECISIONS.md, not measured here); ChromaDB keeps text, vectors and labels together on disk. Plain `openai` SDK calls keep every step visible and testable.
9. **Why these two LLMs?** Both are free and called our tools with the right arguments in a test of 7 models (`docs/llm_model_check.md`); one Groq model invented tool names and was dropped.
10. **What are the known weak spots?** The labels come from Grounding DINO (so answers describe DINO's boxes); the camera question is answered wrongly from file names, and "Who made these labels?" does not repeat the label quality warning (both recorded as limits, Issue 6); keyword routing in the no-AI fallback can miss a question.
11. **Can I reproduce the demo?** Yes: fresh clone, README setup, `python llm_auditor.py ingest`, then `python llm_auditor.py demo` (keys in .env). `demo --cached` replays the saved answers without any model.

## Definition of done: Phase 3 (checked 2026-12-08, against output seen)
[PDF]
- COCO JSON and metrics log chunked, embedded and stored: **met**. `ingest`: 198 chunks (1 overview, 4 class, 164 image, 28 epoch, 1 run summary), largest 342 tokens; also in the fresh clone.
- Plain-English questions answered from retrieved annotation chunks: **met**. Q4 "How big is a typical resistor box?" cites [C1] = class-resistor, whose text holds 350.4 / 278.1 px / 4.910 %; the answer says 350 x 278 px, 4.9 %.
- The model calls our Python tools in at least two scenarios: **met**. Logged run 14:37:32: Q1 find_small_boxes (28 boxes, 17 images), Q2 class_distribution (ratio 10.57).
- llm_auditor.py holds the full RAG pipeline, tool calling and demo queries: **met** (tool functions in the helper auditor_tools.py, allowed by CLAUDE.md).
- README shows a logged demo run from a live run: **met**. README "Logged demo output" is generated from results/phase3/demo_log.jsonl (live, 14:37:32, 4 of 4).
- Separate functions, PEP-8 (Ruff): **met**. `ruff check .` "All checks passed!"; no function over 40 lines in llm_auditor.py, auditor_app.py, auditor_tools.py.
[OURS]
- Four demo questions give correct numbers; Q1 and Q2 use a tool, Q3 and Q4 do not; Q1 lists all flagged images: **met** (4 of 4; Q1 17 of 17 images). Also 4 of 4 in the fresh clone.
- Answers cite chunk ids (eye check): **met**. Q3 and Q4 cite [C1]; Q1 and Q2 cite [tool: ...], the source they used.
- Tools tested without the model; all tests pass: **met**. 139 passed (main project and fresh clone).
- Backup answers when Groq is forced to fail; the log shows which model answered: **met**. demo_log_force_fail_groq.md (14:41:13): Groq 404 on all 4, Nemotron answered, 4 of 4.
- Each question's chunks and scores are logged, including a Streamlit question: **met**. logs/retrieval.log "source: streamlit" 0 -> 1; sample in results/phase3/retrieval_log_sample.log.
- Streamlit starts and answers: **met**. Health ok (10.1 s main, 2.9 s clone); AppTest question answered by Groq in 1.09 s; no-AI fallback shown with both switches on.
Recorded limits (owner, not fixed): the camera question is answered wrongly from file names; "Who made these labels?" does not repeat the label quality warning (Issue 6).

## Definition of done: Final (checked 2026-12-08)
- A fresh clone plus the README steps reproduces the demo [PDF]: **met** (see the fresh-clone entry above).
- requirements.txt has exact pins [PDF]: **met** (135 `==` pins; clean-venv freeze identical).
- Repo is private and shared before the deadline [PDF]: private and pushed: **met**; shared with the reviewer: **not met** (reviewer account not known; to ask Augle).
- README has an end-to-end demo with logged output [PDF]: **met** for logged output of all three phases; the phases were not run as one run (raw DINO detections were made on a Kaggle GPU), as the README says.
- Each phase journal has a Walkthrough [OURS]: **met** (phase 1, 2 and 3).

## 2026-12-08 16:40 · README review fixes (owner's review)
Task: README: 7-line summary at the top with the weak results; contents line; status without "reproduced every phase" (lists what the fresh clone did and did not re-run); new "OpenCV preprocessing and augmentation" section from dataset.py / geometry.py (INTER_AREA resize to 256, norm_stats.json values, augmentation table: flips p 0.5, rotation +-15 degrees, scale 0.9-1.1, shift +-10 %; flip -> rotate/scale -> shift; corner envelope, clipping, 30 % rule; box transform test); test count 131 -> 139; GPU sentence ("train.py's GPU path was never run on a GPU"); "Code quality" section; why skip connections were kept; hand-check wording (AI first pass, owner reviewed all 30 rows). DECISIONS.md: same hand-check wording + change log. Files: README.md, DECISIONS.md.
Result: tests/test_geometry.py 15 passed; ruff check "All checks passed!", ruff format --check "41 files already formatted" (re-run for the README).
Why this way: the review found a missing OpenCV section (graded), an overclaim at the top, an inconsistent hand-check sentence and two small errors.
Changed: README hand-check said "every row was reviewed by the owner", DECISIONS said "spot-checked"; the owner confirmed all 30 rows were reviewed after the AI pass.
Next: one-sitting end-to-end run in a temporary copy (label from cached DINO output, validate, dataset.py, train, ingest, demo), owner approval first.

## 2026-12-08 16:47 · Handoff note after Phase 3
Task: docs/handoff_after_phase3.md: state (commits, tags, tests, fresh-clone result), Phase 3 in one paragraph, where to read, open items (one-sitting end-to-end run in a temporary git worktree, never in the project folder; sharing the repo with the reviewer), gotchas. Files: docs/handoff_after_phase3.md.
Result: not run (document only).
Next: open items above, when the owner decides.
