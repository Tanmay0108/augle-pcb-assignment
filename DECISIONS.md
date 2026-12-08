# DECISIONS.md

Augle A.I. intern assignment, PCB track. Update this file whenever a decision changes. The repo copy is the source of truth.

## Deadline update (2026-12-08 11:35 IST, owner). Overrides the revision below where they disagree
- The 02:20 IST deadline below has passed. A new final deadline is **not set** (owner: "we have time"; the goal is the best Phase 3 result).
- Phase 3 targets: demo log, README with logged output from all three phases, and a first push **by 12:40 IST on 2026-12-08**. Streamlit comes after that push and is not dropped without asking the owner. Demo before 14 December 2026 (reported Groq limit cut, unconfirmed).
- Phase 3 checkpoints where work stops for the owner: after `ingest` (top 4 chunks for all four demo questions) and after the demo log.

## Deadline revision (2026-12-07 12:19 IST). Overrides anything below that disagrees
- Deadline (passed; see the update above): the whole assignment (Phases 1-3, README, demo) is due about 2026-12-08 02:20 IST. Phase 1 must finish by about 17:00 IST. Priority: finish on time; everything marked [PDF] stays correct and is never cut.
- Scrape: aim for about 170 images that pass the filters. Subcategory depth at most 2.
- Odd images (grayscale, CMYK, 16-bit, transparent PNG) are converted to 8-bit 3-channel quietly. No EXIF rotation test. SHA-256 and dHash dedupe are kept.
- Cleanup: one quick pass over the contact sheets. The owner gives the IDs to delete. The `delete` subcommand removes the file and its sources.csv row and adds the image to rejected.csv (reason: visual cleanup), so a scrape re-run never downloads it again. Then re-run label. No reject re-run logic.
- Crawl caps are flags (`--max-pages 120`, `--max-files 1500`); a warning is logged when a cap is hit.
- Split groups: group = uploader, automatic. No groups.csv and no manual groups (replaces "the owner confirms them" in the Split row). Before make_splits() finalizes, print group sizes. If one group is larger than about 25% of the images, group by uploader + crawl_category; if a group is still above 25%, split that group by image. Report what was done. (Applied with a 26 % limit; see "Split rule as the code applies it" below.)
  - **Deviation (2026-12-07, owner: "keep whole"):** uploader "Raymond" has 43 of 164 images (26.2 %); by uploader + crawl_category still 42 (25.6 %). Splitting that group by image put 21 / 13 / 9 of his images in train / val / test, so 13 of 25 val images came from one uploader (leakage). 25.6 % is treated as "about 25 %": the limit in code is `MAX_GROUP_FRAC = 0.26` and the group stays whole. A trial run (not saved) gave the same 115 / 25 / 24 split with no leakage. (Superseded: after the Exception below the saved split is **116 / 24 / 24**, as in splits.json; 115 / 25 / 24 was the state before that one photo moved.)
  - **Exception (2026-12-07, owner):** Raymond's group is kept whole at 25.6 %. His one photo in another Commons category (120413455, "Single-sided printed circuit boards") formed its own group and was first placed in val by the group rule; it was moved to train. Only that photo changed (no new random split). Now every uploader is in one split: `keep_uploaders_together()` in dataset.py moves such images to the uploader's majority split and records them under "moved" in splits.json, so `--resplit` gives the same result. Split now 116 / 24 / 24.
  - **Split rule as the code applies it** (the same rule is written in splits.json and the README): (1) group = uploader; (2) any group above 26 % of the images (`MAX_GROUP_FRAC = 0.26` in dataset.py, i.e. more than 42.6 of 164) is regrouped by uploader + crawl_category; (3) a group still above 26 % would be split by image (not needed); (4) whole groups go to the splits, shuffled with seed 42 and taken largest first, each into the split furthest below its 70/15/15 target; (5) an uploader left in two splits has the extra images moved into the split holding most of their images (`moved` in splits.json). The agreed limit was "about 25 %"; 26 % is used so that the 42-image group (25.6 %) stays whole. Result: 116 / 24 / 24, no uploader in two splits, 1 image moved.
  - **Why Raymond's one photo became its own group at 25.6 %:**
    - The limit is checked first on whole uploaders: Raymond has 43 of 164 photos (26.2 %), above 26 %.
    - So his photos are regrouped by uploader + category: 42 in "Printed circuit board assemblies" (25.6 %, under the limit) and 1 in "Single-sided printed circuit boards", a 1-image group.
    - The split step put that 1-image group in val; step (5) moved it to train. 25.6 % is the size after the regroup, not the trigger.
- DINO: raw cache, 10-image gate and the corrected Stage B order are kept. The full run goes in the background while coco_utils.py, geometry.py and dataset.py are written.
- Phase 1 tests: broken-JSON validation, DINO-to-COCO box conversion (landscape and portrait), and the box transform test [PDF], unchanged and solid. No phrase-mapping test.
- DoD [OURS] changes: hand-check 10 images, presence only, no box-quality rating (was about 20). 10 overlays kept (fixed seed, gate images excluded).
- Fresh-venv test and final pip freeze move to the end of the project (Final DoD), not Phase 1 Step 8. **Added 2026-12-07 (Phase 2 review):** interim exact pins are written in Phase 2 Step 1 (after installing tensorboard and scikit-learn); Windows-only packages get `; sys_platform == "win32"` (today: `colorama`, needed only on Windows by pytest, tqdm and typer) or are removed if nothing needs them. The final re-pin from a clean venv stays at the end.
- **Phase 2 time stop (owner, 2026-12-07):** the first full training run (main model, seed 42) must be finished by 23:00 IST. If it is not, all optional Phase 2 items are dropped (seeds 43-44, no-skip run, tuned-threshold column).
- Journal entries are 3-5 lines. Ruff with auto-fix. One short summary per step instead of per-function explanations.
- Checkpoints where work stops for the owner: image count after scrape and download; 10-image DINO gate (overlays, seconds per image); validate output; box test and `python dataset.py` output.
- If Phase 1 is late, the floor is: 150 images, a valid COCO file (3-layer validation), a passing box test.
- The "Time budget" table below is superseded.

## What the assignment requires (from the PDF)
Checked against the PDF itself on 2026-12-07 (local copy `docs/Augle_AI_AI_Intern_Assignment.pdf`, git-ignored, never pushed).
- Phase 1: Playwright scrapes at least 150 high-resolution images. An open-source foundation model labels them. Output is strictly COCO JSON, schema-validated. OpenCV resize, normalize and affine augmentation, with boxes and masks adjusted correctly.
- Phase 2 (4 items): (1) PyTorch Dataset / DataLoader from scratch; the parser must correctly read and yield samples from the COCO JSON. (2) Custom CNN, no pre-built ResNet or similar off-the-shelf backbone; justify depth, kernel sizes and skip connections in the README. (3) Manual training loop (no Trainer wrappers) with custom loss function, LR scheduler and early stopping logic. (4) W&B or TensorBoard: track loss/metric curves and log augmented sample images at each epoch checkpoint.
- Phase 3: RAG over the COCO JSON and the training metrics log. Custom Python tool that computes areas from the JSON. At least two distinct tool-call scenarios in the demo.
- Deliverables: collect_and_annotate.py, dataset.py, train.py ("Training loop, custom CNN architecture, LR scheduler, and W&B / TensorBoard hooks"), llm_auditor.py, requirements.txt ("Strict versioning of every dependency (pin exact versions)"), README.md (setup guide, architecture notes, sample outputs; at least one end-to-end demo run with logged outputs). Push to a private GitHub repo and share access before the deadline.
- Grading: Deep Learning Architecture 30% ("correct management of gradients, device placement, and backpropagation"), Data Engineering and Geometry 25% ("accuracy of OpenCV transformations and COCO JSON formatting"), LLM and Agentic Logic 25% ("function/tool calling and RAG over structured JSON"), Software Engineering 20% ("decoupled functions, PEP-8 compliance, and full reproducibility").
- Not in the PDF (so [OURS] when we do them): same-seed checks, augmentation only on train, saving best.pt, "loss falls", baselines, test-set evaluation, any metric choice, what the CNN must predict.

## Settled decisions
| Area | Decision | Reason |
|---|---|---|
| Category | PCBs / circuit boards only (one category) | The PDF says "a complex object category". Components are the classes inside it. |
| Classes | Labels: integrated circuit, capacitor, resistor, connector (`LABEL_CLASSES`). **Crystal oscillator dropped 2026-12-07** (owner). DINO is still asked about all 5 (`CLASSES`), so the cached raw output stays valid; Stage B drops the crystal phrases and logs them | Hand-check: DINO's "crystal oscillator" was right in 2 of 14 calls; crystals are really present in only 3 of 30 checked photos. |
| Image source | Wikimedia Commons via Playwright. Openverse as backup | Allows automation with a proper User-Agent. Per-file licences. |
| Avoid | Pexels, Unsplash, Bing, Google, DuckDuckGo | Terms ban bots or bulk downloads. |
| "High-resolution" | Shorter side at least 1,024 px (my judgment, not a standard). Checked on the original (decoded) file AND on the stored file | Keep as a constant in code and README. |
| Download manners | 1-2 at a time, 1-2 s pause, descriptive User-Agent | Wikimedia robot policy. |
| Storage | Images saved in a project folder (not a re-download script). Originals in `data/raw/` (git-ignored). Stored copy in `data/images/`: never upscale; scale = min(1, max(1600 / long side, 1024 / short side)), so the short side stays at least 1,024 px and the long side ends at 1,024-2,048 px (an image with a long side under 1,600 px is not changed). Reject aspect ratio wider than 2:1. JPEG quality 90, no EXIF. `data/images/` is committed only after the Phase 1 Step 3 cleanup. Keep sources.csv with URL, author, licence (plus pageid, uploader, crawl category, mime, sizes, sha256). | Repo stays small. Licensing stays clean. Stored files also meet the 1,024 px rule. Rejected photos never enter git history. |
| Coordinates | Resize each image first, then label that exact file. The COCO file must describe the image file stored in the repo. The 1,024 px check is done on the original (decoded) size and again on the stored file | If boxes were made on a different size, every box would be silently wrong. |
| Labeling model | Grounding DINO-tiny via Hugging Face transformers, **one prompt per class**, raw detections made on a **Kaggle T4 GPU** (`label --stage-a-only`); Stage B, COCO and validation run locally. Changed 2026-12-07 (Issue 4) | On the laptop CPU one joint prompt gave 6 boxes in 10 gate images, all wrong; per-class prompts fix broken phrases but cost 5 passes per image (about 5 h on CPU, 8 min on the GPU). DINO-base was tried on the gate and was not clearly better. |
| Label quality | **No class is reliable.** 30-image hand-check (image level) on the **final 4-class labels** (`handcheck-report --from-coco`): connector precision 54 % / recall 100 % (finds every real connector, but about half its calls are wrong); capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 % (most real parts missed). Earlier, on the 5-class labels before the crystal drop: connector 52 % / 93 %, capacitor 67 % / 30 %, resistor 60 % / 23 %, integrated circuit 40 % / 12 %, crystal oscillator 14 % / 67 % (dropped). Labels measure what DINO sees, not the truth. Corrects the earlier "reliable only for connector" (based on 10 gate overlays) | Hand-check prepared with AI assistance (an AI model viewed the overlays and listed the parts); the owner then reviewed all 30 rows; 30 images, so each value moves 3-10 points per image. Must be stated in the README and kept in mind for the Phase 2 target. |
| Masks / SAM | Not used. Boxes only | PDF says "and/or". Masks add work and do not help our CNN. |
| Schema validation | jsonschema + own logic checks + pycocotools load | Three layers. Stop the pipeline on failure. |
| COCO format | `annotations.json` uses strict COCO fields only, no extras. DINO confidence scores go in `annotation_scores.json`, keyed by annotation id | Strict COCO passes any validator. Scores are still kept for the auditor. |
| Duplicate labels | Class-wise NMS, then NMS across classes at IoU >= 0.9 keeping the higher score. Every removal is logged | Small SMD resistors and capacitors look alike. DINO often gives one part several labels (seen in the Step 0 smoke test). |
| DINO post-processing order (Stage B) | a. phrase mapping (log every dropped phrase); b. clip to the image, then drop zero/negative-size boxes; c. per-class thresholds (all 0.20, tuned on the gate: scores did not separate right from wrong boxes); d. drop boxes larger than the per-class size limit (`CLASS_MAX_BOX_FRACTION`, 30 % for all 5 classes, else 60 %; added 2026-12-07 because every class prompt boxes the whole board); e. class-wise NMS; f. cross-class NMS (IoU >= 0.9, keep the higher score, log every removal). Small boxes are never dropped. Images with zero boxes are kept. Category ids start at 1 | Filters that judge one box alone run before NMS, so a box that will be removed anyway can never suppress a valid box first. |
| Box-transform test | Every box: each edge within 1 px of the white-pixel box. IoU >= 0.98 checked only on one large (about 200 px) rectangle | A 1 px error costs small boxes much more IoU, so a fixed 0.98 would fail correct transforms on small boxes. |
| CNN target | Multi-label, 4 sigmoid outputs. **IC, CAP, RES = presence** ("DINO drew at least 1 box of the class in the image"). **CON = "many connectors"**: DINO drew 4 or more connector boxes. The 4 is the median connector count on the **training split only** (116 images, median 4.0); it is saved in `configs/cnn_targets.json`, written once by dataset.py and never re-picked on val or test. Every score is reported next to the always-yes baseline. Approved by owner 2026-12-07 (closes open question 1) | IC/CAP/RES are in 27-44 % of train images (31, 51, 32 of 116; presence works). Connector is in 91 % of train images (106/116), so presence is almost trivial; ">= 4" gives 59/116, 11/24, 14/24 positives. Labels measure DINO, not the truth: "CON >= 4" means 4 or more DINO connector boxes, not 4 real connectors. |
| Training size | 256x256 on CPU | Speed. |
| CNN | Small residual CNN from scratch, **0.31M parameters (308,852)**: stem conv 3x3 s2 + 4 residual blocks (widths 16-16-32-64-128, conv 3x3, 1x1 skip projections), global average + max pool, dropout 0.3, linear 256→4. Receptive field 183 px. Changed 2026-12-07 (owner): was "about 1M" | Same depth, kernels and receptive fields as the 1M version (1,223,956), 4x fewer parameters: 116 noisy-labelled images do not need the width. Justify depth, kernels and skips in README [PDF]. |
| Loss | Class-weighted focal BCE, written by hand: positive weight per class = negatives / positives on train (IC 2.74, CAP 1.27, RES 2.63, CON 0.97), **γ = 1** | Handles class imbalance; γ = 1 because the imbalance is mild and the labels are noisy. Unit test against plain BCE. |
| Schedule | AdamW (lr 1e-3, weight decay 1e-2, not on BN/bias); ReduceLROnPlateau on **train loss** (factor 0.5, patience 3, `threshold_mode='abs'`, threshold 1e-4); early stopping and best.pt on **`select_ap`** = mean val AP of CAP, RES, CON (higher is better, **patience 10**, min gain 0.01, epochs 1-5 ignored as warm-up); epoch limit **100**. Changed 2026-12-07 (owner): early-stopping patience was "about 6". **Changed 2026-12-08 (owner), after the first run and before any test use:** all three watched val loss (see change log) | With 3 / 10 the LR is halved twice before a stop; the same absolute threshold makes both agree on "better" (PyTorch's default is relative). best.pt keeps the best weights, so longer patience only costs CPU time. |
| Training batch | 16 images, `drop_last=True` on train (7 steps per epoch), `num_workers=0`, seeded generator | No 4-image batch with noisy BN statistics; Windows. |
| Seeds and ablation | **Seed 42 is the main result (fixed before any test use)**; seeds 43-44 are reported only as a range, never chosen after seeing test scores. Main model seed 42 always. Seeds 43-44 of the main model only if the measured epoch time and the 23:00 time stop allow (then mean and min–max). No-skip variant optional, 1 seed, validation only, run last | One seed is weak evidence; time decides how much more is affordable. The test set is never used for the ablation. |
| Evaluation | Headline = per-class AP against the random level (mean AP of 10,000 random orders on the same photos; on 24 photos this is higher than the share of positives, which was used until 2026-12-08), then precision / recall / F1 at 0.5 with TP/FP/FN/TN counts next to the always-yes baseline; macro only as an extra with a warning. Test set used once, after every choice is fixed. Metrics with scikit-learn, in a small `metrics.py` | IC has 4 val and 3 test positives; macro would give it 25 % weight. |
| Pins | Interim exact pins in Phase 2 Step 1 (`pip freeze`, UTF-8); Windows-only packages marked `; sys_platform == "win32"` or removed; final re-pin from a clean venv at the end (done 2026-12-08 from a fresh clone: `pip freeze` identical, 135 pins) | PDF: "Strict versioning of every dependency"; a reviewer may install on Linux/Mac. |
| Repo | Private GitHub repo `github.com/Tanmay0108/augle-pcb-assignment`; `main` and `phase1-done` pushed 2026-12-07. Assignment PDF git-ignored, never pushed. Reviewer access: account to be asked from Augle | PDF Submission Note; the PDF is marked confidential. |
| Split | 70/15/15 by group, seed 42, saved in splits.json. Group = uploader; groups above 26 % regrouped by uploader + crawl_category; every uploader ends in one split (full rule: "Split rule as the code applies it" in the Deadline revision; no groups.csv). Achieved 116 / 24 / 24 (70.7 / 14.6 / 14.6 %) | 80/10/10 leaves too few validation images. Grouping stops train/validation leakage. |
| Tracking | TensorBoard: loss and per-class metric curves and 8 augmented sample images (boxes drawn) every epoch. Event files are **not committed** (measured: 114 KB per 256x256 PNG, about 89 MB per 100-epoch run); `curves.png` and `augmented_samples.png` go in `results/phase2/` instead | No account, works offline. PDF: "loss/metric curves" and "augmented sample images at each epoch checkpoint". |
| Metrics log | `results/phase2/metrics.jsonl`, one line per epoch, fixed schema version 2 (run, seed, epoch, lr, train/val loss, per-class val F1 and AP with keys IC/CAP/RES/CON, macro as extra, `select_ap`, grad norm, is_best, epoch time; version 1 = the same without `select_ap`, used by the runs before 2026-12-08) | Easy to write and easy for the auditor to read; a fixed schema so Phase 3 can rely on it. |
| Embeddings | bge-small-en-v1.5, local | Better retrieval than MiniLM, runs on CPU. |
| Vector store | ChromaDB (version 1.x only) | Stores text and metadata together. FAISS and Neo4j rejected. |
| LLM | **Main: Groq `openai/gpt-oss-120b`. Fallback: OpenRouter `nvidia/nemotron-3-ultra-550b-a55b:free`.** Spare (wired only if needed): OpenRouter `nvidia/nemotron-3.5-super-vl:free`. Local Ollama dropped (owner, 2026-12-08). Changed 2026-12-08: was "Groq gpt-oss-120b, then Groq qwen3.8-27b, then OpenRouter free, then local Ollama" | Free, and tested on our two tool questions (`docs/llm_model_check.md`): gpt-oss-120b 3 / 3 right tool and arguments, grounded answers, 0.5-0.8 s; Nemotron-Ultra 3 / 3, all numbers right, 2-3 s. Groq `qwen/qwen3.8-27b` invented tool names in 2 / 2 runs; the free Gemma models returned 429. |
| LLM client | Plain `openai` SDK with a different base_url. No LangChain | Simple and decoupled. |
| UI | Streamlit chat, with expanders for retrieved chunks and tool calls | |
| Python | 3.12, venv in `.venv` | Best wheel support on Windows. |
| Demo | Live in front of a technical reviewer | Keep cached answers for the scripted questions as a safety net. |
| Timeline | About 1 day. Demo before 14 December 2026 | Groq free limits may drop on that date. |
| Journal | One append-only file per phase in `journal/`. Every task adds an entry (what, why, real result, what changed, problems). Rules are in CLAUDE.md | Lets me follow the sequence of steps and understand each change. |
| Git | Small commit per task, code and journal entry together. Tag each finished phase | Every code state has its explanation next to it. |
| Code structure | The four named files keep their core logic, as the PDF requires (train.py: CNN, loss, loop, LR scheduler, early stopping, TensorBoard hooks). Small helper modules only for shared parts (COCO validation, box geometry, metrics / baseline / eval report in `metrics.py`, auditor tools). Docstrings and type hints everywhere | Matches the grading list ("decoupled functions") and keeps the code readable. |
| Understanding | Ask Claude to explain each function as it is written. At the end of each phase, a Walkthrough section in the journal | Keeps me able to explain the code in the live demo. |

## Definition of done (success criteria)
Marked [PDF] if the assignment requires it, [OURS] if it is our own extra. Check each task against these and report in the journal. Do not invent numeric targets (such as an F1 value). The PDF gives none.

### Phase 1
- Scraper (collect_and_annotate.py)
  - At least 150 images saved. [PDF]
  - Each image has shorter side of at least 1,024 px. [OURS]
  - No duplicate images. [OURS]
  - sources.csv has URL, author and licence for every image. [OURS]
  - Re-running does not re-download existing images. [OURS]
- Labeling (collect_and_annotate.py)
  - annotations.json is strictly COCO and passes jsonschema, logic checks and the pycocotools load. [PDF: validate before Phase 2]
  - 10 box overlays viewed by eye and judged reasonable. [OURS]
  - Box coordinates match the stored image files (check by drawing boxes on the saved copies). [OURS]
  - About 20 images hand-checked for label quality, with the result written in the journal. [OURS]
- dataset.py
  - A synthetic-box test shows every transform keeps the box on its rectangle. [PDF: boxes adjust correctly]
  - The DataLoader returns a batch of the expected shape and reads splits.json. [PDF: parser yields samples]

### Phase 2
(Tags corrected 2026-12-07 against the PDF text; see the change log.)
- dataset.py
  - The Dataset / DataLoader reads and yields COCO samples; targets come from annotations.json, splits.json and configs/cnn_targets.json. [PDF: parser yields samples; targets OURS]
- train.py
  - Runs end-to-end from a clean venv on CPU. [OURS]
  - Manual loop with custom loss, LR scheduler and early stopping, all in use. [PDF]
  - Loss falls across epochs. Early stopping or the epoch limit ends the run. best.pt is saved. [OURS]
  - Every parameter gets a finite, non-zero gradient after one backward step (test). [OURS; evidence for the graded "gradients, device placement, and backpropagation"]
  - metrics.jsonl gets one line per epoch. [OURS]
  - TensorBoard shows loss and metric curves and augmented sample images, each epoch. [PDF] Boxes drawn on the samples. [OURS]
  - The same seed gives the same first-epoch loss. [OURS; evidence for the graded "full reproducibility"]
  - Per-class results with counts are reported next to the always-yes baseline. [OURS]
- requirements.txt has interim exact pins with Windows-only packages marked. [PDF: pins; markers OURS]
- README explains depth, kernel sizes and skip connections. [PDF]
- README explains gradient handling and device placement, why classification, and what the model predicts. [OURS]

### Phase 3
(Replaced 2026-12-08 by the owner's list; see the change log. Pass / fail is reported for every line at the end of Phase 3.)

[PDF]
- The COCO JSON and the metrics log are chunked, embedded and stored.
- Plain-English questions get answers based on retrieved annotation chunks. Check: the cited chunk holds the number the answer uses (Q4 is the test case).
- The model calls our Python tools that parse the COCO JSON (find_small_boxes computes box areas; class_distribution counts classes), in at least two different tool-call scenarios in the demo.
- llm_auditor.py contains the full RAG pipeline, the tool calling and the demo queries (the tool functions live in the helper auditor_tools.py, as CLAUDE.md allows; llm_auditor.py describes and calls them).
- README shows a logged demo run from a live run, not `--cached`.
- Code has separate functions and follows PEP-8, checked with Ruff. [PDF: grading]

[OURS]
- All four demo questions give correct numbers in the logged run shown in the README; Q1 and Q2 use a tool, Q3 and Q4 do not. "Correct": normal rounding accepted; Q2 is checked against the split the model actually asked for (10.57 all, 9.73 train); Q1 names only images from the tool result and lists all flagged images or says clearly that its list is partial.
- Answers cite the chunk ids they used. Checked by eye in the logged run; no checker code.
- The tools are tested without the model, and all tests pass.
- The backup model answers when Groq is forced to fail, and the log shows which model answered.
- Each question's chunks and scores are logged. Passed only after a question asked in Streamlit appears in the retrieval log.
- Streamlit starts and answers.

### Final
- A fresh clone plus the README steps reproduces the demo. [PDF: reproducibility]
- requirements.txt has exact pins. [PDF]
- Repo is private and shared before the deadline. [PDF] (Private repo created and pushed 2026-12-07; access not shared yet.)
- README has an end-to-end demo with logged output. [PDF]
- Each phase journal has a Walkthrough section. [OURS]

## Open questions (decide later)
1. **CLOSED 2026-12-07 (owner approved):** see the "CNN target" row in Settled decisions. Original text: **CNN target (decide after Phase 1).** First hand-check about 20 images. DINO counts of tiny parts (SMD resistors, capacitors) are the least reliable output, so prefer presence labels where they are trustworthy. Then look at how many images contain each class. If a class is in 20-80% of images, predict presence. If over 90%, use a few-or-many count bucket. Compare against an "always yes" baseline. An optional 8x8 grid head is a stretch goal.
2. Does Augle A.I. expect box prediction instead of classification? The PDF does not say. **Not being asked.** Risk: a reviewer may expect boxes. The grid head partly covers this. **2026-12-07:** recorded in the Phase 2 plan's Risks; the README will explain why classification (DINO's image-level recall 12-35 % for IC/RES/CAP) and what the model predicts ("DINO would draw a box"); the Dataset still yields the full COCO boxes.
3. Is AI coding assistance allowed? The PDF says "Individual" and says nothing about AI tools. **Not being asked.** Risk accepted by the owner. Be ready to explain every line of code in the demo.
4. **CLOSED 2026-12-07:** DINO quality measured. Tiny SMD parts are mostly missed (30-image hand-check recall: IC 12 %, RES 31 %, CAP 35 % on the final 4-class labels); see the "Label quality" row. Original: DINO labeling quality on tiny SMD parts is unknown. Check 10 overlays before running the full set.
5. **CLOSED 2026-12-07:** CPU speed measured at the gate: 9.5-25.5 s per image with one prompt (mean 14.7 s), 47-130 s with one prompt per class. Labeling moved to a Kaggle T4 GPU: about 2.5 s per image with one prompt per class. Original: DINO speed on this CPU is not measured on real photos yet.
6. **CLOSED 2026-12-07:** a stronger model was tried on the gate (Grounding DINO-base, not MM Grounding DINO) and was not clearly better than tiny; tiny kept. Original: Whether MM Grounding DINO tiny is needed if the first labels look poor.
7. Library pins for opencv, playwright, numpy, tensorboard, jsonschema, pycocotools were not verified. Get them from `pip freeze`. **2026-12-07:** done in Phase 2 Step 1 (interim pins, Windows-only markers), see the "Pins" row.

## Time budget (estimates, not measured)
| Step | Hours |
|---|---|
| Setup: venv, git, repo skeleton | 0.75 |
| Phase 1: scrape | 1.5 |
| Phase 1: label (DINO runs in background) and validate | 1.5 |
| dataset.py and geometry test | 1.5 |
| Phase 2: train.py, first full run | 2 |
| Phase 3: auditor and Streamlit | 3 |
| Evaluation and demo run | 1 |
| README, pins, clean-clone test | 1.5 |
| Buffer | 1 |

## If behind, cut in this order
1. 8x8 grid head (never built unless time is left).
2. Phase 2 optional items: the no-skip run, then seeds 43-44, then the tuned-threshold column (all dropped automatically if the 23:00 time stop is missed).
3. The spare OpenRouter model (the chain is already Groq main + one OpenRouter backup).
4. Extra metrics beyond per-class F1 / AP and the baseline.
5. Streamlit polish. A plain chat is enough. Streamlit itself is built after the demo log, README and first push, and is cut only with the owner's OK (2026-12-08).
Already cut for Phase 3 (2026-12-08): per-split chunks, the slow real-model retrieval test.
Never cut: anything marked [PDF] in the Definition of done.

## Known risks
- LLM limits (checked 2026-12-08): Groq `openai/gpt-oss-120b` reports 1,000 requests per day and 8,000 tokens per minute for this key (response headers), so RAG prompts must stay small; OpenRouter free models allow 20 requests per minute and 50 per day (1,000 after buying at least $10 of credits), failed requests count, and one limiter is shared by all free models. A further Groq cut on 14 December 2026 is reported by one blog (unconfirmed). Free models can disappear or return 429 at any time (both Gemma models did). Test the fallback chain and cache the demo answers.
- Labels come from DINO, so model scores measure agreement with DINO, not ground truth. Say so in the README. Hand-check about 20 images for a small accuracy figure.
- Same board photographed several times can leak between train and validation. Remove near-duplicates before splitting.
- Commons images have per-file licences. Keep attribution in sources.csv.
- The CNN predicts image-level classes, not boxes; the PDF does not say what it must predict (open question 2).
- On Linux, `pip install torch==2.15.0` may download the much larger CUDA build (not verified here); the README gives the CPU index URL.

## Change log
- 2026-12-07: Removed the first, duplicate "Definition of done" section. The [PDF]/[OURS] version is kept.
- 2026-12-07 (Phase 1 plan review, approved by owner):
  - Storage/resize: was "long side about 1,600 px"; now never upscale, short side at least 1,024 px, long side 1,024-2,048 px, reject wider than 2:1, JPEG 90, no EXIF. Benefit: stored files also meet the 1,024 px rule. Trade-off: images wider than 1.5625:1 are stored larger than 1,600 px.
  - 1,024 px check: was "original size only"; now original and stored.
  - COCO: strict fields only; scores moved to `annotation_scores.json`.
  - Split: was "by image"; now by group, confirmed by the owner. Benefit: no leakage. Trade-off: ratios not exactly 70/15/15.
  - New: cross-class NMS at IoU >= 0.9; box-test pass rule; `data/images/` committed only after the Step 3 cleanup.
- 2026-12-07 (corrections after approval, by owner):
  - Stored long-side range: was "1,600-2,048 px" (wrong); now "1,024-2,048 px". An image with a long side under 1,600 px is not changed. The formula is unchanged.
  - Stage B order: was "class-wise NMS, cross-class NMS, 60% filter, per-class thresholds, clip"; now "phrase mapping, clip + drop invalid, per-class thresholds, 60% filter, class-wise NMS, cross-class NMS". Benefit: a box that a filter will remove can no longer suppress a valid box during NMS. Trade-off: none known.

- 2026-12-07 (DINO labeling, Issue 4, chosen by owner):
  - Labeling: was "DINO-tiny on laptop CPU, one joint prompt"; now "DINO-tiny, one prompt per class, raw detections on a Kaggle T4 GPU". Benefit: no broken phrases, about 3 s per image. Trade-off: one run happens outside the laptop (reproduced with `pack` + the README steps).
  - Stage B: thresholds 0.30 -> 0.20 for all classes; new per-class size limit of 30 % (was only the 60 % rule). Benefit: whole-board boxes removed, correct low-score connectors kept. Trade-off: a part that really fills more than 30 % of a close-up photo loses its box.
  - Tiles (tiled inference) were not tried: no time, and they would not fix the wrong-class problem.
  - New "Label quality" row: labels reliable only for "connector".

- 2026-12-07 (30-image hand-check, owner):
  - Classes: was 5; now 4 labels ("crystal oscillator" dropped, precision 2/14). Stage B re-run from the raw cache (no DINO run): 1,048 -> 1,017 boxes. Side effect: crystal boxes no longer suppress other boxes on the same spot, so connector boxes rose 675 -> 740 and capacitor 94 -> 118; some of the new ones are likely false alarms. Splits unchanged (same file hash).
  - Label quality: "reliable only for connector" corrected to "no class is reliable" with the hand-check numbers.
  - Split group limit: see the "Deviation" note under Split groups (25.6 % group kept whole).
  - Hand-check re-run on the final 4-class labels (`handcheck-report --from-coco`): 4 of 30 rows changed (3 got a correct class, 1 a wrong IC). Precision / recall: CON 54 % / 100 %, CAP 70 % / 35 %, RES 67 % / 31 %, IC 33 % / 12 %.
  - CNN target decided (new "CNN target" row); open questions 1, 4, 5 and 6 closed.

- 2026-12-07 (consistency fixes before Phase 2, owner):
  - Label quality row: the final 4-class hand-check numbers now come first; the 5-class numbers stay as "before the crystal drop".
  - Split: the exact rule as the code applies it is written out (limit 26 %, not "about 25 %") and the Split row now matches it. splits.json now also records `max_group_frac` and the assignment step; `python dataset.py --resplit` gave identical train/val/test lists and the same 1 move.

- 2026-12-07 (Phase 2 plan review, approved by owner; docs/phase2_plan.md):
  - "What the assignment requires" checked against the PDF text: Phase 2 needs loss **and metric** curves; train.py, requirements.txt, README and grading wording quoted; a list of what is not in the PDF added.
  - [PDF] tags corrected in the Phase 2 DoD: same-seed loss, best.pt, "loss falls" and boxes on the samples are [OURS]; metric curves are [PDF]. Benefit: "never cut [PDF]" now protects only what the PDF says.
  - CNN: about 1M -> 0.31M parameters (same depth, kernels, receptive fields). Loss: γ = 1, weights from train. Schedule: scheduler patience 3 with an absolute threshold, early-stopping patience about 6 -> 10, epoch limit 100. Batch 16 with drop_last on train. Trade-off: longer patience costs CPU time only.
  - New rows: Training batch, Seeds and ablation (no-skip optional, 1 seed, val only, last; seeds 43-44 only if time allows), Evaluation (per-class headline, test once, metrics.py with scikit-learn), Pins (interim, Windows-only markers), Repo (private GitHub, PDF never pushed).
  - Tracking: TensorBoard event files not committed (about 89 MB per run, measured); PNGs instead. No augmentation guard (measured drop rates 0.1 % / 0.5 %). No keep-awake code.
  - Phase 2 time stop: first full run finished by 23:00 IST.
  - Deviation note: the stale "115 / 25 / 24" is marked as superseded by 116 / 24 / 24 (splits.json).

- 2026-12-08 (selection rule after the first run, owner; test set not used yet):
  - Was: early stopping, the LR scheduler and best.pt all watched val loss. The first full run (main_s42) stopped at epoch 11 and kept epoch 1, whose val loss (0.4357) never beat a constant 0.5 model (0.4184); a 60-epoch diagnostic showed val loss never improves after epoch 1 while val AP does (about 0.41 vs 0.30 random; overstated, corrected in the next entry), and the scheduler cut the LR to its floor by epoch 30.
  - Now: early stopping and best.pt watch `select_ap` (mean val AP of CAP, RES, CON; min gain 0.01; epochs 1-5 ignored); the scheduler watches train loss. IC is left out of the selection score (4 val positives, AP at or below the random level in every epoch of both runs) but is still trained, logged and reported. This is a judgment made after seeing val results; the test set stays untouched until the single evaluation.
  - Benefit: the selection follows the signal that improves (ranking), and the LR is no longer cut because of noisy val loss. Trade-off: AP on 24 val images is noisy; the warm-up only removes early spikes. If train loss keeps falling, the scheduler may never fire; the README then says so.
  - Seed 42 (run `main_ap_s42`) is fixed as the main result now; seeds 43-44 only as a range. Evidence of the first rule kept in `results/phase2/extra/` (first_run_valloss_s42, diag_noes_s42). metrics.jsonl schema 1 -> 2 (adds `select_ap`).

- 2026-12-08 (random level corrected, owner):
  - Was: the "random level" for AP was the share of positives (e.g. test RES 0.25). Now: the mean AP of 10,000 random orders of the same photos (`metrics.random_order_ap`), which on 24 photos is higher: val IC 0.27, CAP 0.38, RES 0.38, CON 0.52; test IC 0.23, CAP 0.38, RES 0.34, CON 0.63. Used in README, curves.png, eval_report.md (new "Random-order AP" column, re-rendered from the saved JSON, no model run) and the journal.
  - Re-check of the evidence for the selection-rule change: in the 60-epoch diagnostic (mean of epochs 20-60) val macro AP was 0.41 vs 0.39 (not 0.41 vs 0.30); RES 0.51 vs 0.38 and CON 0.58 vs 0.52 above, CAP 0.37 vs 0.38 and IC 0.18 vs 0.27 not. The gap is much smaller than written; the change rests mainly on val loss never beating the constant model and on the scheduler collapsing the LR.
  - Best epochs under the new rule (picked on val, so flattered): CAP and RES above the random level in all three seeds, CON in seeds 42 and 44 and at it in seed 43 (0.53 vs 0.52), IC below in all. Test (seed 42): only RES above (0.42 vs 0.34; 21 % of random orders as good); seeds 42-44 the same picture.
  - Benefit: the baselines are honest for small sets. Trade-off: none; earlier statements that used the share overstated the gaps.

- 2026-12-08 (Phase 3 LLM choice, owner: "find the best free OpenRouter model and the Groq model; drop Ollama"):
  - Was: Groq gpt-oss-120b, then Groq qwen3.8-27b, then OpenRouter free, then local Ollama. Now: Groq `openai/gpt-oss-120b` (main), OpenRouter `nvidia/nemotron-3-ultra-550b-a55b:free` (fallback), Ollama dropped; `nvidia/nemotron-3.5-super-vl:free` kept as a spare id.
  - Evidence: providers' model lists (Groq: 11 models, chat-capable gpt-oss-120b / gpt-oss-20b / qwen3.8-27b; OpenRouter: 13 free models with tool calling) and a live test of 7 candidates on the two demo tool questions (`scripts/check_llm_models.py`, results in `docs/llm_model_check.md`). Qwen failed the tool call twice (invented tool names); gpt-oss-20b misstated the rarest class; Gemma free models returned 429.
  - Benefit: every model in the chain is verified to call our tools with the right arguments. Trade-off: one OpenRouter backup only; its free tier allows 50 requests a day (failed requests count), so testing must be frugal and demo answers cached.

- 2026-12-08 (Phase 3 plan approved, owner; docs/phase3_plan.md):
  - Demo: was 3 questions; now 4. Added "How big is a typical resistor box?" (retrieval only, from the resistor class chunk) because no answer came from annotation chunks (PDF Phase 3 item 2 says "annotation data"). A trust question was considered and replaced: its numbers come from our hand-check, not annotations.json.
  - Retrieval: 4 chunks = 2 summary + 2 detail; a named image is fetched by metadata. Run summary takes the best epoch from the last `is_best` line (not a plain maximum, which could pick a warm-up epoch); stop reason only if a file records it. Per-split chunks and the slow real-model retrieval test cut.
  - Tools: find_small_boxes also returns all flagged images with counts (the list of boxes stays capped). The model uses tools only for small boxes and class counts / imbalance.
  - Fallback: SDK retries 0; the whole question restarts on the next model on missing key, 401, 404, 400, 429, 5xx, timeout, empty answer or bad tool call; a final call without tools after 2 tool rounds.
  - Token limit: fixed 20-second pause between demo questions (Groq headers not read). New retrieval log `logs/retrieval.log` (owner request, git-ignored).
  - Tags: retrieval-only questions, running live and citing chunk ids are [OURS], not [PDF].
  - Deadline: the 02:20 one has passed; new final deadline not set; first push with demo log and README by 12:40 IST; Streamlit after it, cut only with the owner's OK.
  - Benefit: one answer is visibly grounded in annotation data, and the checks test tool choice, not only numbers. Trade-off: one more question costs one more LLM call and 20 s of demo time.

- 2026-12-08 (Phase 3 Definition of done replaced, owner):
  - Was: 6 mixed lines (tools tested; chunked and stored; 2 tool + 2 retrieval questions live and logged; grounded answers citing chunk ids; fallback; Streamlit). Now: 6 [PDF] lines and 6 [OURS] lines, written before the LLM loop so the demo checks follow them.
  - Wording fixes: the tool line names both tools (only find_small_boxes computes areas; the PDF lists class imbalance as an example scenario); the full-pipeline line allows the tool functions in auditor_tools.py; the README demo must come from a live run, not `--cached`; the fallback log must show which model answered; "correct numbers" is defined (rounding, the split the model chose, Q1 lists all flagged images or says the list is partial).
  - Chunk-id citation is its own [OURS] line, checked by eye (no checker code). The retrieval-log line passes only after a Streamlit question appears in the log. No median area added to class_distribution.
  - Benefit: every line is checkable and the [PDF] lines say only what the PDF says. Trade-off: the retrieval-log line now depends on Streamlit.

- 2026-12-08 (Phase 3 demo and chunk changes, owner):
  - Logs: `demo` runs only the 4 official questions and writes `results/phase3/demo_log.md` (and the cache) only when all 4 pass; a failed run goes to `demo_log_failed.md`, a forced-failure run to `demo_log_force_fail_groq.md`; extra questions use the new `questions` command and `extra_questions_log.md`. Was: extras inside the demo log. Benefit: the main log and the cached answers are never replaced by extras, failures or forced runs.
  - Run summary: the stop sentence is worked out from metrics.jsonl and run_config.json (was: a quote from the training log), plus a whole-run trend with the highest warm-up score marked as ignored. Image chunks without small boxes say "Size check passed." `ingest` stops if a chunk exceeds the embedding model's 512 tokens (largest: 342).
  - LLM: max_tokens per provider (Groq 1,000, OpenRouter 2,500; Nemotron's 17-image list was cut at 1,000); an answer cut at the limit counts as a model failure. New rules: unlabelled classes are reported as not labelled (never "the boards have none"); only facts the chunks state; a file name says what the photo shows.
  - Trade-off: the camera question is still answered wrongly from file names (Issue 6, open).

- 2026-12-08 (no-AI fallback, owner approved):
  - Was: if Groq and OpenRouter both failed, the question ended with "all models failed" (an error box in the app, a Python error in `ask`). Now: the answer shows the data directly: a note that no AI model answered, the 4 retrieved chunks, and for small-box or class-count / imbalance questions (keywords) that tool's result as sentences. It runs only after every model failed; such an answer never passes the demo checks. The app has a second switch, "Make OpenRouter fail too". No local or downloaded model (owner).
  - Benefit: the user always gets real data from the files instead of an error. Trade-off: keyword matching can miss a question that needs a tool; then only the chunks are shown.

- 2026-12-08 (hand-check wording, owner): was "spot-checked by the owner" (here) and "every row was reviewed by the owner" (README). The owner confirmed: an AI model did the first pass, then the owner reviewed all 30 rows. Both files now say so.

## Demo script (README must include logged output)
The model is told to use a tool only for small-box questions and class counts or imbalance, and otherwise to answer from the chunks. 20-second pause between questions. Checks accept normal rounding and use the tool result the model actually got.
1. "Are there suspiciously small bounding boxes, and in which images?" (tool: find_small_boxes; all flagged images listed with counts, boxes capped at 10)
2. "Is the dataset class-imbalanced?" (tool: class_distribution; 10.57 on all images, 9.73 on train)
3. "What was the best validation score and in which epoch?" (retrieval only, no tool; run-summary chunk: best validation score (select_ap) from the last `is_best` line of metrics.jsonl, 0.5905 at epoch 18)
4. "How big is a typical resistor box?" (retrieval only, no tool; resistor class chunk: median width, median height and median area % from annotations.json, each calculated separately, so they do not describe one real box). Added 2026-12-08 so one demo answer comes from the annotation chunks.
