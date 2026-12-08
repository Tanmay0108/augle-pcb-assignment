# Step log: observations, problems and solutions

One entry per step of every phase. Each entry shows the current state:
it is updated when a problem is solved (unlike the journal, which is
append-only). Details and evidence for each problem are in
[issues.md](issues.md), linked by issue number.

Status: ✅ done · 🟡 in progress · ⏳ not started

---

## Phase 1: collection and labeling

### Step 0: Setup ✅
- **Observation:** venv, packages, Chromium and DINO-tiny all work. DINO
  needs about 9-12 s per image on the laptop CPU.
- **Problem:** in the smoke test DINO produced broken phrases
  ("capacitoror") and put several labels on one box.
- **Solution:** Stage B maps phrases to classes and removes duplicate
  labels (cross-class NMS).

### Step 1: Find candidates ✅
- **Observation:** 10 category pages, 1,500 files seen, 1,099 passed the
  filters (size, type, licence, author) in 2 minutes.
- **Problem:** Wikimedia answered "HTTP 429: too many requests" and the
  crawl stopped. ([Issue 1](issues.md#issue-1-http-429-during-the-category-crawl-phase-1-step-1))
- **Solution:** the crawler loads only the page text (no pictures,
  CSS or scripts); on a 429 it waits once and stops if it happens again;
  every request is logged in `logs/collect.log`. Re-run: no 429.
- **Problem:** terminal commands were blocked by a fault in the coding
  tool's auto-mode checker. ([Issue 2](issues.md#issue-2-shell-commands-blocked-by-the-auto-mode-checker-tooling))
- **Solution:** switched to manual mode; each command is approved by hand.

### Step 2: Download, resize, deduplicate ✅
- **Observation:** 170 images stored; shortest side 1,024 px on original
  and stored files; 0 duplicates; a second run downloads nothing.
- **Problem:** downloads took about 23 s per image, because Wikimedia
  serves some large originals very slowly. ([Issue 3](issues.md#issue-3-downloads-too-slow-phase-1-step-2))
- **Solution:** `download --max-mb 8` picks only files up to 8 MB:
  about 8 s per image.

### Step 3: Visual cleanup ✅
- **Observation:** the contact sheets showed images that pass every
  filter but are not PCB photos (heat map, people, equipment racks,
  video frames).
- **Problem:** the scraper's rules cannot see what is in a picture.
- **Solution:** the owner chose 23 images to delete (17, then 6 more);
  `delete` removes them and blocks them in `rejected.csv`. One top-up
  download. Final: 164 images, 69 MB, committed.
- **Problem:** the normal second-run check (`download`) would quietly
  top up to 170 again.
- **Solution:** ran it as `download --target 164`: "0 downloaded, 164
  skipped".

### Step 4: DINO labeling ✅
- **Observation:** the 10-image gate on the laptop gave 6 boxes in 10
  images, and every box checked was wrong (a capacitor and a coin
  called crystal oscillator, a whole board called a chip).
- **Problem:** Grounding DINO-tiny on the CPU, asked for all 5 classes
  in one prompt, gives poor labels. One class per prompt is better but
  would take about 5 hours on the CPU. ([Issue 4](issues.md#issue-4-dino-gate-gives-few-and-wrong-labels-phase-1-step-4))
- **Solution:** run DINO on the free Kaggle GPU. The `pack` command
  zips only the needed files (images, `sources.csv`, gate list, 3 code
  files; never `.env`). On Kaggle the gate ran with one prompt per
  class for DINO-tiny and DINO-base: about 3 s per image, no broken
  labels. Base was not clearly better, so tiny labels all 164 images.
- **Problem:** with one prompt per class, DINO boxes the whole board for
  every class (24-99 % of the photo), and scores do not tell right from
  wrong boxes.
- **Solution:** a per-class size limit of 30 % removes board boxes; one
  low threshold (0.20) keeps the correct connectors. Labels are still
  reliable only for "connector"; this is written in DECISIONS.md and the
  README, and the hand-check will measure it.
- **Result:** all 164 images labelled on Kaggle in 395 s; 1,048 final
  boxes (675 connectors); 14 images with no box.

### Step 5: COCO file and 3-layer validation ✅
- **Observation:** `annotations.json` (164 images, 1,048 boxes, strict
  COCO) and `annotation_scores.json` pass all 3 layers: schema, logic
  checks (ids, boxes, real image sizes, files, scores, sources.csv) and
  the pycocotools load. 35 tests pass, including broken-file and
  landscape/portrait box conversion tests.
- **Problem:** none.

### Step 6: Overlays and hand-check (30 images) ✅
- **Observation:** boxes sit exactly on the objects in the stored files
  (checked on a portrait and on the widest photo), so the coordinates
  are right. The classes are often wrong.
- **Problem:** we did not know how good DINO's labels are.
- **Solution:** a 30-image hand-check (10, then 20 more images not used
  for tuning): per class, how often DINO is right (precision) and how
  many real parts it finds (recall). Connector 52 % / 93 %, capacitor
  67 % / 30 %, resistor 60 % / 23 %, chip 40 % / 12 %, crystal 14 % /
  67 %.
- **Problem:** "crystal oscillator" was right in only 2 of 14 calls.
- **Solution:** crystal oscillator dropped from the labels (Stage B re-run
  from the saved raw output, no new DINO run); 4 classes remain.

### Step 7: dataset.py and box transform test ✅
- **Observation:** box transform test passes, and it fails (as it
  should) when the 0.5 px pixel shift is removed. `python dataset.py`
  gives a batch of (8, 3, 256, 256) and splits of 115 / 25 / 24.
- **Problem:** the group rule split the biggest uploader (25.6 % of the
  photos) photo by photo, so 13 of 25 validation photos came from one
  person (leakage).
- **Solution:** owner chose "keep whole": 25.6 % counts as "about 25 %"
  (limit 0.26 in code, logged in DECISIONS.md). Same 115 / 25 / 24, no
  leakage.
- **Problem:** one photo of that uploader, from another Commons category,
  formed its own group and landed in val.
- **Solution:** moved to train (only that photo; no new random split);
  `keep_uploaders_together()` keeps every uploader in one split from now
  on. Split 116 / 24 / 24. The connector threshold (>= 4 boxes, train
  median) is saved once in `configs/cnn_targets.json`.

### Step 8: Wrap-up ✅
- **Observation:** final checks pass: `validate` (exit 0), `python
  dataset.py` (reads splits.json), 35 tests, ruff. README Phase 1
  section, journal Walkthrough and Definition-of-done report written;
  DECISIONS.md open questions 1, 4, 5, 6 closed; CNN target recorded.
- **Problem:** after dropping crystal, the 30-image numbers described the
  old 5-class labels.
- **Solution:** `handcheck-report --from-coco` recomputes them on the
  final labels: 4 of 30 rows changed; CON precision 54 %, CAP 70 %.
- Not done here (moved to the end of the project): fresh-venv test and
  exact pins.

---

## Phase 2: training ✅
Plan: [phase2_plan.md](phase2_plan.md). Time stop: first full run finished
by 23:00 IST.

### Step 0: GitHub repo ✅
- **Observation:** the PDF asks for a private GitHub repo, shared before the
  deadline; there was no remote.
- **Solution:** private repo created, `main` and `phase1-done` pushed; the
  assignment PDF is git-ignored. Reviewer access still to be shared.

### Step 1: packages and pins ✅
- **Observation:** requirements.txt had names only; the PDF asks for exact
  pins of every dependency.
- **Solution:** tensorboard and scikit-learn installed; `pip freeze` gives 69
  exact pins; colorama (Windows-only) has a `sys_platform` marker so Linux
  and Mac installs skip it.

### Step 2: dataset.py targets ✅
- **Observation:** the CNN needs one 4-value target per image; labels must
  not change when augmentation pushes a box out of the frame.
- **Solution:** targets come from the un-augmented annotations; tests check
  the CON 3-vs-4 edge and that per-split counts match cnn_targets.json. An
  in-memory cache decodes each image once (same samples, tested).

### Step 3: train.py ⏳
- **Observation:** smallest end-to-end version first (model, loss, loop,
  early stopping, best.pt, metrics.jsonl), because of the 23:00 stop.
- **Check:** overfit gate on 8 images passed (32/32 labels, loss 0.30 ->
  0.00017), so the loop and backpropagation work before the main run.
- **Check:** two 1-epoch runs with seed 42 gave exactly the same loss
  (0.7278413133961814). metrics.py, TensorBoard curves + augmented samples
  with boxes, and `--evaluate` (test used once) added.

### Step 5: main run (seed 42) ⏳
- **Observation:** finished at 22:03 (before the 23:00 stop) after 11
  epochs; early stopping picked epoch 1. Val loss rose every epoch while
  train loss fell.
- **Problem:** the epoch-1 model is almost the "know-nothing" model: with
  class weights = negatives / positives the best constant answer is 0.5,
  and its val loss (0.4184) was never beaten. The network had barely
  started learning (train loss 0.42 vs 0.43 for the constant).
- **Diagnostic (60 epochs, no early stop):** val loss never improves after
  epoch 1; ranking quality (AP) is only slightly above the random level
  (macro 0.41 vs 0.39; RES and CON above, CAP and IC not; corrected
  2026-12-08, the first note said 0.41 vs 0.30). The scheduler also
  watches val loss and cuts the learning rate to its floor by epoch 30.
- **Solution:** (owner, 2026-12-08, before any test use) early stopping and
  best.pt watch the mean val AP of CAP, RES and CON (IC learns nothing and
  only adds noise); the scheduler watches train loss; epochs 1-5 cannot be
  "best". Seed 42 fixed as the main result. First-run evidence kept in
  `results/phase2/extra/`.
- **Result (val only):** seed 42 best epoch 18, val AP CAP 0.47, RES 0.55,
  CON 0.75 (random level 0.38 / 0.38 / 0.52); seeds 43 and 44 also above it
  for these three; IC at random in all runs. The scheduler never fired.

### Step 6: test evaluation (once) ✅
- **Result (test, 24 images, AP vs random level = mean AP of random
  orders):** only RES is above it, in all 3 seeds (0.39-0.52 vs 0.34), and
  even that is weak (21 % of random orders as good); CAP (0.27-0.35 vs
  0.38), CON (0.54-0.58 vs 0.63) and IC (0.10-0.18 vs 0.23) are not. F1 at
  0.5 below the always-yes baseline for every class.
- **Problem:** the reload check first said "mismatch".
- **Solution:** it compared rounded with unrounded AP averages (a bug in
  the check, the model reloaded exactly); fixed and re-run, test numbers
  identical.

### Step 7: figures, README, wrap-up ✅
- **Observation:** TensorBoard holds one augmented-image entry per epoch;
  before/after pairs show boxes following their parts.
- **Problem:** the "random level" (share of positives) was too low for 24
  photos; a shuffle test shows random orders reach higher AP.
- **Solution:** random level = mean AP of 10,000 random orders; README says
  on test only RES is above it (weak evidence); skips measured: within
  noise. Walkthrough and DoD report in the journal; tag `phase2-done`.

---

## Phase 3: LLM auditor ✅

Step numbers here follow the order of work. In the owner's step list:
list step 1 = Steps 3-4 here, list step 3 (LLM loop) = Step 5, list
step 4 (demo) = Step 6.

### Step 0: tools and LLM choice ✅
- **Observation:** `auditor_tools.py` (small boxes, class distribution)
  works without an LLM (5 tests). DECISIONS listed Groq gpt-oss-120b, Groq
  qwen3.8-27b, OpenRouter free, Ollama, none of them tested.
- **Problem:** Qwen called invented tool names; free Gemma models returned
  429; the model names and limits were unverified.
- **Solution:** live test of 7 models on our tool questions: Groq
  `openai/gpt-oss-120b` main, OpenRouter
  `nvidia/nemotron-3-ultra-550b-a55b:free` fallback, Ollama dropped
  (`docs/llm_model_check.md`).

### Step 1: plan and review ✅
- **Observation:** first plan had no demo answer from annotation chunks,
  capped Q1's list below the 17 flagged images, and a fallback that missed
  404 / 401 / empty answers.
- **Problem:** PDF item 2 asks for grounding in annotation data; the model
  could also answer from chunk counts without calling a tool.
- **Solution:** Q4 (typical resistor box, from the class chunk); checks on
  tool choice; all flagged images returned; whole question restarts on the
  fallback (`docs/phase3_plan.md`).

### Step 2: chunks, ingest, retrieval ✅ (checkpoint 1)
- **Observation:** 198 chunks (1 overview, 4 class, 164 image, 28 epoch,
  1 run summary). Q3 and Q4 retrieve the right summary chunk first
  (similarity 0.80 / 0.84).
- **Problem:** semantic search cannot filter on numbers: for Q1 it first
  returned images with no small boxes; Q2 gets epoch chunks as details.
- **Solution:** image chunks now state their number of suspiciously small
  boxes, class chunks their share of all boxes; the tools carry Q1 and Q2.
  Fixed 2 summary + 2 detail places so image chunks cannot crowd out
  summaries.

### Step 3: class-card warning, epoch filter ✅
- **Observation:** a question about "epoch 7" got epoch 11 ranked higher
  (0.666 vs 0.660); class cards gave box sizes without saying they are
  unmeasured DINO boxes.
- **Problem:** similarity search cannot tell epoch numbers apart.
- **Solution:** a named epoch is fetched by id, like a named image; class
  cards end with "box accuracy was not measured".

### Step 4: chunk fixes from the owner's test questions ✅
- **Observation:** "Which images have no boxes?" named only 2 of 14;
  epoch 3 showed a high score but "new best: no" with no reason.
- **Problem:** first warm-up wording contained "best epoch" and pulled
  warm-up epochs into Q3's top 4, pushing out epoch 18.
- **Solution:** overview lists all 14 empty image ids; warm-up note worded
  without "best" ("early stopping ignores epochs 1-5"); re-measured.

### Step 5: LLM loop, tool calling, fallback ✅
- **Observation:** live Groq call picked find_small_boxes with the default
  limits and answered 28 boxes / 17 images in 1.8 s.
- **Problem:** printing the answer crashed on the Windows console (U+202F
  not in cp1252); Q1 needs about 3,700 tokens (limit 8,000 per minute).
- **Solution:** UTF-8 stdout; token use to be measured over all 4 demo
  questions in step 4 (20 s pauses; OpenRouter takes over on a 429).

### Step 6: demo command and live runs ✅ (forced-failure run done)
- **Observation:** official demo 4 of 4 on Groq (14:37) and 4 of 4 with
  Groq forced to fail, answered by OpenRouter Nemotron (14:41). Extra
  questions are logged in their own file; failed and forced runs never
  replace demo_log.md or the cache.
- **Problem:** first run 2 of 4 ([Issue 5](issues.md)); wrong stop epoch,
  wrong camera answer, missing warnings in extra questions
  ([Issue 6](issues.md)); Nemotron's answer cut at 1,000 tokens.
- **Solution:** firmer tool and warning rules, checker fix (Issue 5);
  stop sentence and trend from metrics.jsonl / run_config.json, epoch
  lists, "Size check passed.", token check (Issue 6, partly solved; the
  camera answer is still wrong); OpenRouter max_tokens 2,500 and cut
  answers count as failures.

### Step 7: Streamlit app ✅
- **Observation:** `streamlit run auditor_app.py` starts (health ok after
  10 s); a typed question was answered by Groq with chunks, tool calls and
  attempts shown; the retrieval log got its first "streamlit" entry.
- **Problem:** loading the embedding model for every question would make
  each answer slow.
- **Solution:** model, store and clients are cached once per server; each
  question is answered on its own (no chat memory sent to the model).

### Step 8: no-AI fallback ✅
- **Observation:** with Groq and OpenRouter both forced to fail (real 404
  and 400), `ask` printed a Python error and the app showed only an error
  box.
- **Problem:** the user got nothing useful when every model was down.
- **Solution:** after every model fails, show the 4 chunks and, for
  small-box or class-count questions, the tool result directly, marked
  "AI model unavailable"; never counted as a passing demo answer.

### Step 9: fresh clone, final re-pin, walkthrough ✅
- **Observation:** a fresh clone from GitHub, set up with the README and an
  empty model cache, passed every step: validation, 139 tests, overfit
  gate, an identical training run (28 epoch lines), ingest, demo 4 of 4,
  Streamlit.
- **Problem:** none blocking; Hugging Face warns about symlinks on Windows.
- **Solution:** warning noted as harmless in the README; clean-venv freeze
  identical, so the re-pin changed only the requirements.txt header.
