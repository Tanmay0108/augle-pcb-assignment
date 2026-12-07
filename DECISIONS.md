# DECISIONS.md

Augle A.I. intern assignment, PCB track. Update this file whenever a decision changes. The repo copy is the source of truth.

## Deadline revision (2026-12-07 12:19 IST). Overrides anything below that disagrees
- Deadline: the whole assignment (Phases 1-3, README, demo) is due about 2026-12-08 02:20 IST. Phase 1 must finish by about 17:00 IST. Priority: finish on time; everything marked [PDF] stays correct and is never cut.
- Scrape: aim for about 170 images that pass the filters. Subcategory depth at most 2.
- Odd images (grayscale, CMYK, 16-bit, transparent PNG) are converted to 8-bit 3-channel quietly. No EXIF rotation test. SHA-256 and dHash dedupe are kept.
- Cleanup: one quick pass over the contact sheets. The owner gives the IDs to delete. The `delete` subcommand removes the file and its sources.csv row and adds the image to rejected.csv (reason: visual cleanup), so a scrape re-run never downloads it again. Then re-run label. No reject re-run logic.
- Crawl caps are flags (`--max-pages 120`, `--max-files 1500`); a warning is logged when a cap is hit.
- Split groups: group = uploader, automatic. No groups.csv and no manual groups (replaces "the owner confirms them" in the Split row). Before make_splits() finalizes, print group sizes. If one group is larger than about 25% of the images, group by uploader + crawl_category; if a group is still above 25%, split that group by image. Report what was done. (Applied with a 26 % limit; see "Split rule as the code applies it" below.)
  - **Deviation (2026-12-07, owner: "keep whole"):** uploader "Raymond" has 43 of 164 images (26.2 %); by uploader + crawl_category still 42 (25.6 %). Splitting that group by image put 21 / 13 / 9 of his images in train / val / test, so 13 of 25 val images came from one uploader (leakage). 25.6 % is treated as "about 25 %": the limit in code is `MAX_GROUP_FRAC = 0.26` and the group stays whole. A trial run (not saved) gave the same 115 / 25 / 24 split with no leakage.
  - **Exception (2026-12-07, owner):** Raymond's group is kept whole at 25.6 %. His one photo in another Commons category (120413455, "Single-sided printed circuit boards") formed its own group and was first placed in val by the group rule; it was moved to train. Only that photo changed (no new random split). Now every uploader is in one split: `keep_uploaders_together()` in dataset.py moves such images to the uploader's majority split and records them under "moved" in splits.json, so `--resplit` gives the same result. Split now 116 / 24 / 24.
  - **Split rule as the code applies it** (the same rule is written in splits.json and the README): (1) group = uploader; (2) any group above 26 % of the images (`MAX_GROUP_FRAC = 0.26` in dataset.py, i.e. more than 42.6 of 164) is regrouped by uploader + crawl_category; (3) a group still above 26 % would be split by image (not needed); (4) whole groups go to the splits, shuffled with seed 42 and taken largest first, each into the split furthest below its 70/15/15 target; (5) an uploader left in two splits has the extra images moved into the split holding most of their images (`moved` in splits.json). The agreed limit was "about 25 %"; 26 % is used so that the 42-image group (25.6 %) stays whole. Result: 116 / 24 / 24, no uploader in two splits, 1 image moved.
  - **Why Raymond's one photo became its own group at 25.6 %:**
    - The limit is checked first on whole uploaders: Raymond has 43 of 164 photos (26.2 %), above 26 %.
    - So his photos are regrouped by uploader + category: 42 in "Printed circuit board assemblies" (25.6 %, under the limit) and 1 in "Single-sided printed circuit boards", a 1-image group.
    - The split step put that 1-image group in val; step (5) moved it to train. 25.6 % is the size after the regroup, not the trigger.
- DINO: raw cache, 10-image gate and the corrected Stage B order are kept. The full run goes in the background while coco_utils.py, geometry.py and dataset.py are written.
- Phase 1 tests: broken-JSON validation, DINO-to-COCO box conversion (landscape and portrait), and the box transform test [PDF], unchanged and solid. No phrase-mapping test.
- DoD [OURS] changes: hand-check 10 images, presence only, no box-quality rating (was about 20). 10 overlays kept (fixed seed, gate images excluded).
- Fresh-venv test and final pip freeze move to the end of the project (Final DoD), not Phase 1 Step 8.
- Journal entries are 3-5 lines. Ruff with auto-fix. One short summary per step instead of per-function explanations.
- Checkpoints where work stops for the owner: image count after scrape and download; 10-image DINO gate (overlays, seconds per image); validate output; box test and `python dataset.py` output.
- If Phase 1 is late, the floor is: 150 images, a valid COCO file (3-layer validation), a passing box test.
- The "Time budget" table below is superseded.

## What the assignment requires (from the PDF)
- Phase 1: Playwright scrapes at least 150 high-resolution images. An open-source foundation model labels them. Output is strictly COCO JSON, schema-validated. OpenCV resize, normalize and affine augmentation, with boxes and masks adjusted correctly.
- Phase 2: custom Dataset/DataLoader reading COCO. Custom CNN (no ResNet or similar). Manual training loop with custom loss, LR scheduler and early stopping. W&B or TensorBoard, with loss curves and augmented sample images logged each epoch.
- Phase 3: RAG over the COCO JSON and the training metrics log. Custom Python tool that computes areas from the JSON. At least two distinct tool-call scenarios in the demo.
- Deliverables: collect_and_annotate.py, dataset.py, train.py, llm_auditor.py, requirements.txt (exact pins), README.md with an end-to-end demo and logged outputs. Private GitHub repo, shared before the deadline.
- Grading: Deep Learning 30%, Data Engineering and Geometry 25%, LLM and Agentic Logic 25%, Software Engineering 20%.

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
| Label quality | **No class is reliable.** 30-image hand-check (image level) on the **final 4-class labels** (`handcheck-report --from-coco`): connector precision 54 % / recall 100 % (finds every real connector, but about half its calls are wrong); capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 % (most real parts missed). Earlier, on the 5-class labels before the crystal drop: connector 52 % / 93 %, capacitor 67 % / 30 %, resistor 60 % / 23 %, integrated circuit 40 % / 12 %, crystal oscillator 14 % / 67 % (dropped). Labels measure what DINO sees, not the truth. Corrects the earlier "reliable only for connector" (based on 10 gate overlays) | Hand-check prepared with AI assistance and spot-checked by the owner; 30 images, so each value moves 3-10 points per image. Must be stated in the README and kept in mind for the Phase 2 target. |
| Masks / SAM | Not used. Boxes only | PDF says "and/or". Masks add work and do not help our CNN. |
| Schema validation | jsonschema + own logic checks + pycocotools load | Three layers. Stop the pipeline on failure. |
| COCO format | `annotations.json` uses strict COCO fields only, no extras. DINO confidence scores go in `annotation_scores.json`, keyed by annotation id | Strict COCO passes any validator. Scores are still kept for the auditor. |
| Duplicate labels | Class-wise NMS, then NMS across classes at IoU >= 0.9 keeping the higher score. Every removal is logged | Small SMD resistors and capacitors look alike. DINO often gives one part several labels (seen in the Step 0 smoke test). |
| DINO post-processing order (Stage B) | a. phrase mapping (log every dropped phrase); b. clip to the image, then drop zero/negative-size boxes; c. per-class thresholds (all 0.20, tuned on the gate: scores did not separate right from wrong boxes); d. drop boxes larger than the per-class size limit (`CLASS_MAX_BOX_FRACTION`, 30 % for all 5 classes, else 60 %; added 2026-12-07 because every class prompt boxes the whole board); e. class-wise NMS; f. cross-class NMS (IoU >= 0.9, keep the higher score, log every removal). Small boxes are never dropped. Images with zero boxes are kept. Category ids start at 1 | Filters that judge one box alone run before NMS, so a box that will be removed anyway can never suppress a valid box first. |
| Box-transform test | Every box: each edge within 1 px of the white-pixel box. IoU >= 0.98 checked only on one large (about 200 px) rectangle | A 1 px error costs small boxes much more IoU, so a fixed 0.98 would fail correct transforms on small boxes. |
| CNN target | Multi-label, 4 sigmoid outputs. **IC, CAP, RES = presence** ("DINO drew at least 1 box of the class in the image"). **CON = "many connectors"**: DINO drew 4 or more connector boxes. The 4 is the median connector count on the **training split only** (116 images, median 4.0); it is saved in `configs/cnn_targets.json`, written once by dataset.py and never re-picked on val or test. Every score is reported next to the always-yes baseline. Approved by owner 2026-12-07 (closes open question 1) | IC/CAP/RES are in 27-44 % of train images (31, 51, 32 of 116; presence works). Connector is in 91 % of train images (106/116), so presence is almost trivial; ">= 4" gives 59/116, 11/24, 14/24 positives. Labels measure DINO, not the truth: "CON >= 4" means 4 or more DINO connector boxes, not 4 real connectors. |
| Training size | 256x256 on CPU | Speed. |
| CNN | Small residual CNN from scratch, about 1M parameters | Few images, so a small model. Justify depth, kernels and skips in README. |
| Loss | Class-weighted focal BCE | Handles class imbalance. |
| Schedule | AdamW, ReduceLROnPlateau, early stopping (patience about 6) | |
| Split | 70/15/15 by group, seed 42, saved in splits.json. Group = uploader; groups above 26 % regrouped by uploader + crawl_category; every uploader ends in one split (full rule: "Split rule as the code applies it" in the Deadline revision; no groups.csv). Achieved 116 / 24 / 24 (70.7 / 14.6 / 14.6 %) | 80/10/10 leaves too few validation images. Grouping stops train/validation leakage. |
| Tracking | TensorBoard | No account, works offline. |
| Metrics log | metrics.jsonl, one line per epoch | Easy to write and easy for the auditor to read. |
| Embeddings | bge-small-en-v1.5, local | Better retrieval than MiniLM, runs on CPU. |
| Vector store | ChromaDB (version 1.x only) | Stores text and metadata together. FAISS and Neo4j rejected. |
| LLM | Groq gpt-oss-120b, then Groq qwen3.8-27b, then OpenRouter free, then local Ollama | Free, supports tool calling. |
| LLM client | Plain `openai` SDK with a different base_url. No LangChain | Simple and decoupled. |
| UI | Streamlit chat, with expanders for retrieved chunks and tool calls | |
| Python | 3.12, venv in `.venv` | Best wheel support on Windows. |
| Demo | Live in front of a technical reviewer | Keep cached answers for the scripted questions as a safety net. |
| Timeline | About 1 day. Demo before 14 December 2026 | Groq free limits may drop on that date. |
| Journal | One append-only file per phase in `journal/`. Every task adds an entry (what, why, real result, what changed, problems). Rules are in CLAUDE.md | Lets me follow the sequence of steps and understand each change. |
| Git | Small commit per task, code and journal entry together. Tag each finished phase | Every code state has its explanation next to it. |
| Code structure | The four named files keep their core logic, as the PDF requires. Small helper modules only for shared parts (COCO validation, box geometry, auditor tools). Docstrings and type hints everywhere | Matches the grading list and keeps the code readable. |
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
- train.py
  - Runs end-to-end from a clean venv on CPU. [OURS]
  - Loss falls across epochs. Early stopping or the epoch limit ends the run. best.pt is saved. [PDF: early stopping, loop]
  - Custom loss, LR scheduler and early stopping are all in use. [PDF]
  - metrics.jsonl gets one line per epoch. [OURS]
  - TensorBoard shows curves and augmented sample images with boxes, each epoch. [PDF]
  - The same seed gives the same first-epoch loss. [PDF: reproducibility]
  - Results are reported next to the always-yes baseline. [OURS]
- README explains depth, kernel sizes and skip connections. [PDF]

### Phase 3
- llm_auditor.py
  - Both tools work and are tested without the LLM. [OURS]
  - COCO JSON and metrics log are chunked, embedded and stored. [PDF]
  - At least two different tool-call questions plus one retrieval-only question run live, with logged output. [PDF: at least two]
  - Answers show which retrieved chunks they used. [PDF: grounded]
  - The fallback chain works when the main model is forced to fail. [OURS]
  - Streamlit app starts and answers. [OURS]

### Final
- A fresh clone plus the README steps reproduces the demo. [PDF: reproducibility]
- requirements.txt has exact pins. [PDF]
- Repo is private and shared before the deadline. [PDF]
- README has an end-to-end demo with logged output. [PDF]
- Each phase journal has a Walkthrough section. [OURS]

## Open questions (decide later)
1. **CLOSED 2026-12-07 (owner approved):** see the "CNN target" row in Settled decisions. Original text: **CNN target (decide after Phase 1).** First hand-check about 20 images. DINO counts of tiny parts (SMD resistors, capacitors) are the least reliable output, so prefer presence labels where they are trustworthy. Then look at how many images contain each class. If a class is in 20-80% of images, predict presence. If over 90%, use a few-or-many count bucket. Compare against an "always yes" baseline. An optional 8x8 grid head is a stretch goal.
2. Does Augle A.I. expect box prediction instead of classification? The PDF does not say. **Not being asked.** Risk: a reviewer may expect boxes. The grid head partly covers this.
3. Is AI coding assistance allowed? The PDF says "Individual" and says nothing about AI tools. **Not being asked.** Risk accepted by the owner. Be ready to explain every line of code in the demo.
4. **CLOSED 2026-12-07:** DINO quality measured. Tiny SMD parts are mostly missed (30-image hand-check recall: IC 12 %, RES 31 %, CAP 35 % on the final 4-class labels); see the "Label quality" row. Original: DINO labeling quality on tiny SMD parts is unknown. Check 10 overlays before running the full set.
5. **CLOSED 2026-12-07:** CPU speed measured at the gate: 9.5-25.5 s per image with one prompt (mean 14.7 s), 47-130 s with one prompt per class. Labeling moved to a Kaggle T4 GPU: about 2.5 s per image with one prompt per class. Original: DINO speed on this CPU is not measured on real photos yet.
6. **CLOSED 2026-12-07:** a stronger model was tried on the gate (Grounding DINO-base, not MM Grounding DINO) and was not clearly better than tiny; tiny kept. Original: Whether MM Grounding DINO tiny is needed if the first labels look poor.
7. Library pins for opencv, playwright, numpy, tensorboard, jsonschema, pycocotools were not verified. Get them from `pip freeze`.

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
2. Extra LLM fallbacks. Keep Groq main plus one backup.
3. Extra metrics beyond macro-F1 and the baseline.
4. Streamlit polish. A plain chat is enough.
Never cut: anything marked [PDF] in the Definition of done.

## Known risks
- Groq free limits are reported to drop to 10 requests/min and 100/day on 14 December 2026 (one blog, unconfirmed). Test the fallback chain and cache demo answers.
- Labels come from DINO, so model scores measure agreement with DINO, not ground truth. Say so in the README. Hand-check about 20 images for a small accuracy figure.
- Same board photographed several times can leak between train and validation. Remove near-duplicates before splitting.
- Commons images have per-file licences. Keep attribution in sources.csv.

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

## Demo script (README must include logged output)
1. "Are there suspiciously small bounding boxes, and in which images?" (tool: find_small_boxes)
2. "Is the dataset class-imbalanced?" (tool: class_distribution)
3. "What was the best validation score and in which epoch?" (retrieval only, no tool)
