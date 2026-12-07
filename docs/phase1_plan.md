> Snapshot of the Phase 1 plan as approved on 2026-12-07. Two corrections made the same day are marked [corrected 2026-12-07]. Later changes are recorded in DECISIONS.md and the journal, not here. The deadline revision below overrides the rest of this file wherever they disagree.

## Deadline revision (2026-12-07 12:19 IST)
Priority: finish on time; keep everything the PDF grades correct. Phase 1 by about 17:00 IST.
1. Step 1: aim for about 170 images that pass the filters (not 220). Subcategory depth 2 at most. SCRAPER_CONTACT comes from `.env`.
2. Step 2: convert odd images (grayscale, CMYK, 16-bit, transparent PNG) to 8-bit 3-channel quietly. No EXIF rotation test. Keep SHA-256 and dHash dedupe.
3. Step 3: one quick pass over the contact sheets; the owner gives the IDs to delete. No groups.csv; group = uploader (automatic).
4. Step 4: no "reject re-run" logic. A deleted image = delete the file and its sources.csv row, then re-run label. Keep the DINO raw cache, the 10-image gate and Stage B in the corrected order. Full DINO run in the background while coco_utils.py, geometry.py and dataset.py are written.
5. Step 5: strict COCO, annotation_scores.json, 3-layer validation kept. Tests: broken JSON and the DINO-to-COCO box conversion (landscape and portrait) only. No phrase-mapping test.
6. Step 6: 10 overlays (fixed seed, gate images excluded). Hand-check 10 images, presence only, no box-quality rating.
7. Step 7: unchanged. The box transform test is [PDF] and must be solid.
8. Step 8: no fresh-venv test and no final pip freeze (they move to the end of the project). Keep the short journal walkthrough, the DoD report and the phase1-done tag.
9. Journal entries 3-5 lines. Ruff with auto-fix. One short summary per step instead of per-function explanations.
10. Checkpoints: image count after scrape and download; 10-image DINO gate (overlays, seconds per image); validate output; box test and `python dataset.py` output.
11. If late: floor is 150 images, a valid COCO file and a passing box test.
12. This block overrides everything below it, including the appendix. Explicitly ignore: the EXIF test (Step 2); groups.csv and contact-sheet grouping; the reject re-run rule [A10]; the phrase-mapping test; the 20-image hand-check (use 10, presence only; also in the verification list); the fresh-venv test and final pip freeze (Step 8). The appendix Stage B order is outdated; use the corrected order in Step 4 only.
13. Group size check (Step 7): before make_splits() finalizes, print the group sizes (group = uploader). If one group is larger than about 25% of the images, group by uploader + crawl_category instead; if a group is still above 25%, split that group by image. Report what was done.
14. Final small decisions (plan is FINAL from here): crawl caps are flags `--max-pages 120` and `--max-files 1500`, with a logged warning when a cap is hit. `data/candidates.csv`, `sources.csv` and `rejected.csv` (repo root) are committed. If Step 3 leaves fewer than 150 images, re-run the download with a higher `--target`. A `delete <IDs>` subcommand removes the file and its sources.csv row AND adds the image to rejected.csv (reason: visual cleanup), so a later scrape never downloads it again.

# Phase 1 plan (corrected version + review amendments)

## Context
The project folder has CLAUDE.md, DECISIONS.md (duplicate DoD already removed) and an empty `.venv` (Python 3.12.10). It is not a git repo yet. This plan is the user's corrected Phase 1 plan. On top of it come the review amendments marked **[A#]**: accepted (✅) or waiting for a decision (❓). No code until the user approves.

## Part A: .gitignore
Same as the earlier proposal, with these changes:
- Add `.ipynb_checkpoints/` and `.coverage`.
- `data/dino_raw/` is NOT ignored; it is committed as evidence.
- `*.log` and `*.jsonl` are NOT ignored.
- `best.pt` stays ignored (decide in Phase 2).
- ❓ [A5] A temporary `data/images/` line in Step 0, removed in Step 3.

## Decision changes (logged in DECISIONS.md and the journal in Step 0)
1. **Resize:** never upscale. `scale = min(1, max(1600/long, 1024/short))`. The 1,024 floor wins, so the stored long side is 1,024–2,048 px [A1] [corrected 2026-12-07: was 1,600–2,048; an image with a long side under 1,600 px is not changed]. Reject images wider than 2:1. Store as JPEG at a fixed quality (❓ suggested 90), with no EXIF.
2. **annotations.json is strict COCO.** DINO scores go in `annotation_scores.json`, keyed by annotation id.
3. **Split by group.** ❓ [A3] The rule proposes groups on the contact sheets; the user confirms them.
4. **Commit `data/images/` only after the Step 3 cleanup.**

## Files
`.gitignore`, `.env.example`, `requirements.txt`, `README.md`, `pyproject.toml` (ruff `line-length = 79`, pytest `pythonpath`) [A7 ✅], `collect_and_annotate.py` (scrape, label, validate, overlays, reject), `coco_utils.py`, `geometry.py`, `dataset.py`, `tests/`.
Data: `data/images/`, `data/dino_raw/`, `sources.csv`, `rejected.csv`, `groups.csv`, `annotations.json`, `annotation_scores.json`, `splits.json`, `norm_stats.json`, `handcheck.csv`, `journal/phase1_collection_labeling.md`.
Every step = one commit with its journal entry. Ruff passes before each commit.

## Steps
**Step 0: Setup.** git init, .gitignore, .env.example, pyproject.toml, journal, README skeleton.
- Install torch from **plain PyPI** (already CPU-only on Windows), so the freeze has no `+cpu` tag [A6 ✅]. Check whether DINO needs extra packages.
- Smoke tests: Chromium loads a Commons page; DINO runs on one image; pycocotools loads.
- Update DECISIONS.md with the decision changes. The Definition-of-done deletion is part of this first commit.

**Step 1: Find candidates.**
- Playwright crawls categories: pagination, subcategories up to a set depth.
- Metadata comes from the Commons API (imageinfo + extmetadata) with `maxlag=5` [A14 ✅], through Playwright's request API with the custom User-Agent (needs SCRAPER_CONTACT ❓).
- Clean the author field. Reject only if both the author AND the uploader are empty [note ✅].
- Skip rules as in the user's plan.
- `rejected.csv` keeps permanent reasons apart from temporary failures, and temporary failures are retried [A8 ✅].
- Report the funnel (pages, files, drops per reason, passed).

**Step 2: Download, resize, deduplicate.**
- Use the real decoded size. Test EXIF rotation with a real rotated file [A12 ✅].
- Convert grayscale, transparent PNG, 16-bit and CMYK images to 8-bit, 3-channel. If a file won't decode, reject it with the reason [A13 ✅].
- `sources.csv` gets these extra columns: **pageid, uploader, crawl_category, mime** [A3 ✅]. `licence_url` may be blank for public-domain files.
- Duplicates: SHA-256, plus dHash with Hamming distance ≤ 6. dHash does not catch different photos of the same board.
- A re-run logs "0 downloaded, N skipped". `sources.csv` matches `data/images/` exactly.

**Step 3: Visual cleanup and grouping.** Contact sheets of about 30 images, each labelled with its ID and sorted by author, with the proposed groups shown. The user rejects images and confirms groups. Then the first commit of `data/images/`.

**Step 4: DINO labeling.**
- Stage A: raw detections cached in `data/dino_raw/`, run resumable. Gate on 10 images first.
- Stage B, in this order [corrected 2026-12-07: filters that judge one box alone now run before both NMS steps, so a box that will be removed anyway can never suppress a valid box first]:
  - a. phrase mapping (log every dropped phrase)
  - b. clip to the image, then drop invalid (zero or negative size) boxes
  - c. per-class thresholds
  - d. drop boxes covering more than 60% of the image
  - e. class-wise NMS
  - f. cross-class NMS at IoU ≥ 0.9, keep the higher score, log every removal [A4]
  - No dropping of small boxes, images with zero boxes kept, category ids from 1.
- Running `reject` after Step 4 also deletes that image's dino_raw file and re-runs Stage B [A10 ✅].

**Step 5: COCO and 3-layer validation.** As in the user's plan, plus one more logic check: the keys of `annotation_scores.json` must equal the annotation ids [A9 ✅]. The `validate` command fully decodes every image. The check at the start of `dataset.py` reads only the size from each file header [note ✅]. Tests: broken JSON, box conversion on landscape and portrait images, phrase mapping.

**Step 6: Overlays and hand-check.** As in the user's plan: 10 overlays with a fixed seed that exclude the gate images, a 20-image `handcheck.csv`, and a per-class report. If a class looks unreliable, the user decides what to do.

**Step 7: dataset.py.** As in the user's plan, plus:
- Each sample's random seed comes from (seed, epoch, index). `num_workers=0` by default in Phase 1 [A11 ✅].
- **Box test pass rule = Option (a)** [A2 ✅]:
  - Every box in every test: each edge within 1 px of the white-pixel box.
  - IoU ≥ 0.98 only on one large rectangle (about 200 px) with mild transforms.
  - Small and multiple rectangles are allowed.
  - Border-clipping and 30%-drop cases included.
- Save 10 augmented real samples with boxes drawn, for review by eye.

**Step 8: Wrap-up.** A final UTF-8 `pip freeze`, a fresh-venv test, the Walkthrough, the DoD report, the README Phase 1 section, and the `phase1-done` tag.

## Verification (DoD evidence; each item reported as met / not met / not checked)
- At least 150 images (file count).
- Minimum shorter side ≥ 1,024 on both original and stored files.
- "0 pairs" from the SHA-256/dHash re-check.
- sources.csv complete.
- A re-run logs "0 downloaded, N skipped".
- `validate` exits 0.
- 10 overlays viewed.
- Coordinates match: size check + overlays + conversion test.
- 20-image hand-check table.
- pytest passes the box test.
- `python dataset.py` prints the batch shape and split sizes.
- ruff passes.

## Decisions made in review (all ✅; these replace the ❓ marks above)
- JPEG quality = **90**.
- [A3] Grouping: the rule proposes groups on the contact sheets, and the user confirms them and adds same-board groups by ID.
- [A4] Two labels on one box: **NMS across classes at IoU ≥ 0.9, keep the higher score**, and log every removal. Runs after the per-class NMS.
- [A5] **A temporary `data/images/` line in .gitignore** in Step 0, removed in Step 3 just before the first image commit.
- [A2] Box test rule = Option (a).

## Still open
- ❓ SCRAPER_CONTACT email. It is needed before Step 1 and does not block Step 0.

---

## Appendix: owner's corrected plan (referenced above as "the user's plan")

# Phase 1 plan (corrected version). Replaces the earlier Phase 1 plan.

No time estimates. No code is written until I approve this plan. Follow CLAUDE.md. Keep the settled decisions in DECISIONS.md unless a change is listed under "Decision changes" below.

## Part A: .gitignore
Keep the proposed .gitignore with these changes:
- Add `.ipynb_checkpoints/` and `.coverage`.
- Do NOT ignore `data/dino_raw/`. It holds the raw DINO detections as small JSON files and is committed as evidence.
- Do NOT ignore `*.log` or `*.jsonl`.
- `best.pt` stays ignored for now. Decide in Phase 2.

## Decision changes (log each in DECISIONS.md and in the journal)
1. Resize rule. Never upscale. Shrink so the long side is at most 1,600 px, but never let the shorter side go below 1,024 px. Reject images with aspect ratio wider than 2:1. Store JPEG at a fixed quality, so PNG and TIFF sources do not bloat the repo. Result: stored files also satisfy the 1,024 px rule, and I check both original and stored sizes.
2. `annotations.json` is strictly COCO with no extra fields. DINO confidence scores go in a separate file, `annotation_scores.json`, keyed by annotation id.
3. Split is by group, not only by image. A group = photos of the same board or by the same uploader and category. This stops train/validation leakage.
4. Commit `data/images/` only after Step 3 cleanup, so deleted images never enter git history.

## Questions for me before coding
- What email should go in the Wikimedia User-Agent? Wikimedia needs an email or a working URL. A private GitHub URL does not work. It goes in `.env` as SCRAPER_CONTACT.

## Files
`.gitignore`, `.env.example`, `requirements.txt`, `README.md` (skeleton), `collect_and_annotate.py` (subcommands: scrape, label, validate, overlays, reject), `coco_utils.py`, `geometry.py` (pure NumPy box math), `dataset.py`, `tests/`, and data files: `data/images/`, `data/dino_raw/`, `sources.csv`, `rejected.csv`, `groups.csv`, `annotations.json`, `annotation_scores.json`, `splits.json`, `norm_stats.json`, `handcheck.csv`, plus `journal/phase1_collection_labeling.md`.
Each step is one commit with its journal entry. Run ruff (lint and format check) before every commit so PEP-8 is met. Use type hints and docstrings everywhere.

## Step 0: Setup
- git init, .gitignore, .env.example, journal file, README skeleton (include the Python version and `playwright install chromium`).
- Install: playwright, opencv-python, numpy, torch (CPU), transformers, pillow, jsonschema, pycocotools, pytest, python-dotenv, ruff. Check whether Grounding DINO needs extra packages.
- Smoke tests (not just imports):
  - Chromium launches and loads a Commons page.
  - DINO downloads, loads and runs on one image.
  - pycocotools loads.
- Check: `git status` shows no .venv or .env.
- Do not trust a Step 0 `pip freeze`. Final pins are made at Step 8. If using Windows PowerShell 5.1, write the file as UTF-8, because the default redirect makes UTF-16, which pip cannot read.

## Step 1: Find candidates (scraper, part 1)
- Playwright opens Commons category pages. Follow pagination ("next page") and subcategories up to a set depth. Log the depth and page counts.
- Collect File: titles. Fetch size, mime type, licence and author in batches from the Commons API (imageinfo with extmetadata), through Playwright's request API with the same custom User-Agent. This is more robust than HTML selectors.
- Clean the Artist field. It can contain HTML or several authors. If the cleaned author is empty, fall back to the uploader username and record that it is the uploader.
- Skip a file if any of these apply:
  - SVG, GIF or any non-photo type.
  - Shorter side below 1,024 px.
  - Aspect ratio wider than 2:1.
  - No licence, or no author after cleaning.
  - Listed in `rejected.csv`.
- Write each skipped file to `rejected.csv` with a reason.
- Politeness: one request at a time, 1.5 s pause, respect Retry-After, stop on HTTP 429. Never use the default HeadlessChrome User-Agent.
- Report the funnel: pages visited, files seen, how many were dropped for each reason, and how many passed.

## Step 2: Download, resize, deduplicate
- Download one file at a time with a pause. Name files `<pageid>_<short ascii slug>` (limit the length for Windows).
- After download, decode the file with OpenCV and use the real decoded size for all checks. Do not trust the page-reported size, because EXIF rotation can swap width and height.
- Resize with the new rule and save JPEG with no EXIF. Append a row to `sources.csv`: url, file_name, author, author_is_uploader flag, licence, licence_url, orig_w, orig_h, stored_w, stored_h, sha256.
- Duplicates:
  - Exact copies by SHA-256.
  - Near-copies by OpenCV dHash (Hamming distance ≤ 6).
  - Say clearly that dHash does NOT catch different photos of the same board. That is handled by grouping at Step 3.
- Re-run safety: skip files that are already stored and listed. A second run must log "0 downloaded, N skipped".
- `sources.csv` rows must match the files in `data/images/` exactly.

## Step 3: Visual cleanup and grouping
- Make several contact sheets (about 30 thumbnails each), every thumbnail labelled with its ID, sorted by author.
- I will tell you which IDs to reject (schematics, drawings, non-PCB photos) and which IDs show the same board. The `reject` command moves these to `rejected.csv`, deletes the files, and removes the `sources.csv` rows. Group info goes in `groups.csv`.
- If fewer than 150 images remain, first add more subcategories. Use Openverse only as a last resort, with its own licence handling.
- Then commit `data/images/` for the first time.

## Step 4: DINO labeling in two stages
Stage A, raw detection (slow, run once):
- Model: IDEA-Research/grounding-dino-tiny. Pin the transformers version.
- Prompt: "integrated circuit . capacitor . resistor . connector . crystal oscillator ."
- Label only the stored resized file.
- Save for each image in `data/dino_raw/`: the raw phrase, score, box in absolute pixels (x1,y1,x2,y2), image size, model id, prompt and library version. Use a low threshold so later filtering has material.
- Gate: run 10 images, record seconds per image, then view the overlays. Then run all images. The run must be resumable.

Stage B, post-processing (fast, repeatable, no DINO needed):
- Map phrases to class ids (exact match, then prefix/substring rules). Count and log every dropped phrase per phrase. Many dropped phrases means the mapping is wrong.
- Class-wise NMS.
- Drop boxes covering more than 60% of the image.
- Per-class thresholds, tuned on the 10 gate images only.
- Clip boxes to the image.
- Do NOT drop small boxes. Phase 3 needs them. Drop only invalid ones (zero or negative size).
- Keep images with zero boxes, and report how many there are.
- Category ids start at 1.

## Step 5: COCO writing and validation (3 layers)
- Write `annotations.json` with strict COCO fields only: info, licenses, images, categories, annotations (bbox [x,y,w,h], area, iscrowd=0, segmentation=[]). Round to 2 decimals. Write scores to `annotation_scores.json`.
- Validation in `coco_utils.py`:
  1. A jsonschema that we write ourselves, strict (required fields, types, no extra fields).
  2. Logic checks: unique ids; every image_id and category_id exists; box width and height > 0; box inside the image; area = w·h within tolerance; each file exists; the real decoded pixel size equals width/height in the JSON; every file in `data/images/` is listed; sources.csv matches the images.
  3. pycocotools load.
- Any failure gives a non-zero exit code. `validate` runs automatically at the end of `label` and at the start of `dataset.py` (and later `train.py`).
- Tests (pytest):
  - Deliberately broken JSON must fail each check.
  - The DINO-to-COCO box conversion, using a hand-computed example on a landscape image AND a portrait image. This catches swapped height/width and x1y1x2y2 vs xywh mistakes.
  - The phrase mapping.

## Step 6: Overlays and hand-check
- `overlays` draws boxes on the stored images. Pick 10 random images with a fixed seed, excluding the 10 gate images. Include at least one portrait and the widest image. I view them and write my verdict in the journal.
- Hand-check 20 different random images (not the gate images). `handcheck.csv` columns: image, class, DINO_present (filled automatically, meaning at least one box after final filters), actual_present (I fill it), plus one box-quality rating per image (good / ok / bad).
- Report per class: agreement, false positives, misses, and the number of positives. Warn that small counts are noisy. Judge also box quality, not only presence.
- If a class looks unreliable, do not decide alone. Show me the options (merge, drop, change prompt), I decide, and the decision goes in DECISIONS.md. Re-run Stage B from the cache.
- This result feeds open question 1 (CNN target).

## Step 7: dataset.py
- `make_splits()`: 70/15/15, seed 42, by group, saved in `splits.json`. Print and journal per-class image counts per split. If any class has almost no positives in val or test, tell me and propose a fix. Do not hide it.
- Normalization: per-channel mean/std computed on the train split at 256×256 without augmentation. Save in `norm_stats.json`.
- `PCBDataset` reads the COCO file and the split. It returns a normalized CHW float tensor, boxes in the 256×256 pixel frame (state the format in the docstring), class ids and image_id. The CNN target builder comes in Phase 2.
- OpenCV pipeline: direct resize to 256×256 (note the aspect distortion in the README). Training only: horizontal and vertical flip, rotation ±15°, scale, translation via cv2.warpAffine. Validation/test: resize and normalize only. Seeded randomness.
- Box transform: 4 corners, then min/max envelope, then clip, then drop the box if less than 30% of its transformed area remains visible. Document the pixel convention (edge vs pixel centre, the 0.5 shift) in `geometry.py` and test it. Keep matrix construction and the warp in `dataset.py`. Keep only the pure box maths in `geometry.py`.
- No masks (boxes only, as decided). State this limit in the README, because the PDF mentions masks.
- `collate_fn` for a different number of boxes per image.
- tests/test_geometry.py:
  - Synthetic black images with large white rectangles, including several at once.
  - Each transform alone and combined, plus a non-square resize.
  - The transformed box must match the bounding box of the white pixels within 1 px per edge, and IoU ≥ 0.98.
  - Cases for clipping at the border and for the 30% drop rule.
- Also save 10 augmented real samples with boxes drawn to `outputs/` for me to check by eye.

## Step 8: Wrap-up
- Final `pip freeze` as UTF-8 with exact pins. Test Phase 1 commands in a fresh venv.
- Write the journal Walkthrough, the DoD report and the README Phase 1 section. Tag `phase1-done`.

## Definition-of-done evidence (report each as met / not met / not checked, using only output we saw)
- ≥150 images [PDF]: file count.
- Shorter side ≥1,024 on original AND stored: script output of the minimum.
- No duplicates: SHA-256 and dHash re-check, "0 pairs".
- sources.csv complete (url, author, licence for every image): script output.
- Re-run does not re-download: "0 downloaded, N skipped".
- COCO passes 3 layers [PDF]: `validate` exits 0.
- 10 overlays viewed: my verdict in the journal.
- Coordinates match stored files: size check plus overlays plus the conversion unit test.
- 20 images hand-checked: per-class table in the journal.
- Box transform test [PDF]: pytest output.
- DataLoader batch + splits.json [PDF]: `python dataset.py` prints batch shape and split sizes.
- Lint: ruff passes.

## Risks to watch
Wikimedia blocks us (custom User-Agent, one request at a time, stop on 429). Too few good images (more subcategories, then Openverse). DINO misses tiny SMD parts (judge at the gate; fallbacks: tiled inference or MM Grounding DINO, which is my decision). DINO is too slow on CPU (Kaggle fallback; ask me first). Rotation makes boxes looser (keep ±15° and say so in the README).
