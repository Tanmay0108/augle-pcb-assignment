# Phase 1 journal: collection and labeling

Append-only. Never edit or delete old entries. Corrections go in new entries.

## 2026-12-07 11:08 · Phase 1 plan approved, DECISIONS.md updated
Task: Reviewed and approved the corrected Phase 1 plan. Removed the duplicate "Definition of done" section. Logged the approved decision changes.
Files: DECISIONS.md (no command; documentation only).
Result: not run (documentation change).
Why this way: one DoD list avoids two different checklists. The decision changes came out of the plan review.
Changed: resize rule (short side >= 1,024 on stored files too, long side 1,600-2,048, reject > 2:1, JPEG 90, no EXIF); strict COCO with scores in a separate file; split by confirmed group instead of by image; cross-class NMS at IoU >= 0.9; box-test rule (1 px per edge on every box, IoU >= 0.98 on one large box); `data/images/` committed only after Step 3. Before/after is in the DECISIONS.md change log.
Problems / to improve: SCRAPER_CONTACT (Wikimedia User-Agent contact) is still open. It is needed before Step 1.
Next: Step 0 setup.

## 2026-12-07 11:08 · Step 0: setup and smoke tests
Task: Installed packages in `.venv`, installed Chromium for Playwright, added the setup files, ran the 3 smoke checks.
Files: .gitignore, .env.example, pyproject.toml (ruff line-length 79, pytest pythonpath), requirements.txt (names only), README.md (skeleton). Install: `pip install -r requirements.txt` then `playwright install chromium`.
Result: Python 3.12.10. Installed torch 2.15.0 (CPU, `pip freeze` writes `torch==2.15.0`, no `+cpu`), transformers 5.26.0, opencv-python 5.1.0.95, pycocotools 2.0.11, playwright 1.65.3. pycocotools loaded a 1-image, 1-box COCO file. Chromium loaded the Commons category page with HTTP 200 and sent the custom User-Agent (no "HeadlessChrome"). Grounding DINO-tiny (172,250,626 params) ran on CPU on one synthetic 800x600 image: model input 800x1066, inference 9.44 s then 9.08 s, 7 boxes.
Why this way: smoke checks prove each tool really runs, not only imports. torch from plain PyPI so the final pins install from PyPI.
Problems / to improve: Smoke checks were run as one-off scripts outside the repo (owner's choice), so they are not re-runnable from the repo. DINO output on the synthetic image showed broken phrases ('capacitoror', 'circuit crystal osci') and 3-4 labels on the same box, which confirms the Stage B phrase mapping and cross-class NMS are needed. Use the `text_labels` key; `labels` will become integer ids (transformers FutureWarning). DINO resizes inputs to an 800 px short side, so 1,600 px stored images are seen at about half resolution: tiny SMD risk, judged at the Step 4 gate. `git init` found an already-initialised empty repo (no commits); nothing was lost. No extra packages (such as timm) were needed for DINO.
Next: Step 1, find candidates (needs SCRAPER_CONTACT in .env).

## 2026-12-07 11:47 · Save approved plan in repo, add .gitattributes
Task: Copied the approved Phase 1 plan word for word to docs/phase1_plan.md, with a one-line snapshot note at the top. Added the owner's corrected plan as an appendix, because Steps 5-7 say "As in the user's plan". Added .gitattributes for line endings.
Files: docs/phase1_plan.md, .gitattributes (no command to run).
Result: Scan for API keys and personal paths: none found. Approved plan copied exactly (90 of 90 lines identical). Appendix matches the saved copy of the owner's plan. 234 lines in total, UTF-8, LF, no BOM.
Why this way: the plan lived outside the repo. In the repo it is backed up and visible to the reviewer. The appendix makes the snapshot readable on its own. .gitattributes stops the LF/CRLF warnings seen at the Step 0 commit.
Problems / to improve: The appendix was copied from the chat message, so the owner should skim it once. The file name CLAUDE.md appears twice in the snapshot; kept on purpose for the word-for-word copy.
Next: Step 1, find candidates (needs SCRAPER_CONTACT in .env and the owner's OK on the Step 1 design).

## 2026-12-07 12:11 · Correction: stored size range and Stage B order
Task: Fixed two errors in the approved plan, found by the owner. This corrects the 11:08 entry, which says "long side 1,600-2,048".
Files: DECISIONS.md, docs/phase1_plan.md (fixes marked "[corrected 2026-12-07]"). No command to run.
Result: not run (documentation change).
Why this way: (1) An image with a long side under 1,600 px is not changed by scale = min(1, max(1600/long, 1024/short)), so the real stored long side is 1,024-2,048 px. The formula is unchanged. (2) If a filter runs after NMS, a box it will remove can first suppress a valid box during NMS, and both are lost (example: class X at 0.35 below its 0.5 threshold beats class Y at 0.30 above its 0.25 threshold).
Changed: Stage B order was "class-wise NMS, cross-class NMS, 60% filter, per-class thresholds, clip". Now: phrase mapping, clip + drop invalid, per-class thresholds, 60% filter, class-wise NMS, cross-class NMS. The owner chose to also move clip and the 60% filter before NMS (same reason: a whole-board box could suppress a real large box, then be dropped itself). Trade-off: none known.
Problems / to improve: The appendix in docs/phase1_plan.md keeps the owner's original wording on purpose.
Next: Step 1, after the owner's further edits and OK.

## 2026-12-07 12:22 · Deadline revision
Task: The whole assignment is now due about 02:20 IST tomorrow; Phase 1 by about 17:00 IST. Scope cut to fit, [PDF] items kept. Files: DECISIONS.md (new "Deadline revision" section), docs/phase1_plan.md (revision section; "Priority: correctness..." lines removed).
Changed: ~170 images (was 220), group = uploader (was owner-confirmed), hand-check 10 presence-only (was 20 with box quality), fewer tests, no EXIF test, fresh-venv test and pins moved to project end. Trade-off: less evidence on label quality.
Next: Step 1, find candidates.

## 2026-12-07 12:45 · Plan clarification: revision overrides, group-size rule
Task: Stated in docs/phase1_plan.md that the deadline revision overrides everything below it, including the appendix (list of ignored items). Added the group-size rule to the plan and DECISIONS.md.
Why this way: one group above ~25% would distort the 70/15/15 split. Uploader + category is tried before splitting by image, because splitting by image brings back leakage.
Next: finalize the open plan points, then Step 1.

## 2026-12-07 12:55 · Checkpoint 1: Step 0 smoke tests re-run (plan final)
Result: pycocotools loaded 1 image / 1 annotation. Chromium: HTTP 200 on Category:Printed circuit boards, custom User-Agent sent. DINO-tiny on CPU: inference 12.18 s then 10.21 s on one synthetic image, 7 boxes. git status: only Steps.txt untracked; .env and .venv ignored. SCRAPER_CONTACT is set in .env (value not printed).
Problems: the unrun draft collect_and_annotate.py was deleted at the owner's request; it is rebuilt in Step 1. DINO was slower than at 11:08 (9.1-9.4 s), so plan for about 10-12 s per image.
Next: Step 1.

## 2026-12-07 12:54 · Step 1: first scrape run failed with HTTP 429
Task: wrote `scrape` (Playwright category crawl, depth 2, Commons API metadata, filters, funnel). Run: `python collect_and_annotate.py scrape`.
Result: page 1 of Category:Printed circuit boards loaded; the next category page got HTTP 429, and the run stopped as designed. No CSV was written.
Problems / fix: likely cause is that a real browser loads about 200 thumbnails per category page. Fix: the crawl page now blocks images, media, fonts and CSS, and logs Retry-After on a 429. Not re-run yet.
Next: re-run scrape.

## 2026-12-07 13:17 · Step 1: scrape fixed and run (Issue 1)
Correction to the 12:54 entry: a 2-page probe showed only 10-17 extra requests per page (thumbnails load lazily), so "200 thumbnails" was not the cause; the limit was short-lived. Details in docs/issues.md. Fix: HTML-only page loads, one wait on 429 then stop, monitoring logs to `logs/collect.log`.
Result: `python collect_and_annotate.py scrape` in 119 s, no 429: 10 pages, 4 categories (3 skipped by name), 1,500 files (`--max-files` cap hit, warning logged). Dropped: too_small 334, too_wide 52, not_photo_type 13, file_too_large 2. Passed: 1,099 in data/candidates.csv.
Problems: download/sheets/delete code is in the same file but not run yet (Steps 2-3).
Next: Step 2, download 170 images.

## 2026-12-07 13:52 · Step 2: download, resize, dedupe (checkpoint 2)
Result: `python collect_and_annotate.py download` stored 170 images (26 + 144 after a restart), 0 rejected. Report: 170 files = 170 sources.csv rows, min short side 1,024 (original and stored), max long side 2,048, 0 exact / 0 near duplicate pairs, 0 rows missing url/author/licence. Re-run: "0 downloaded, 170 skipped". `sheets` wrote 6 contact sheets (outputs/, not committed).
Changed: downloads were about 23 s per image because Wikimedia serves some big originals at about 0.2 MB/s (Issue 3). Added `--max-mb 8`: about 8 s per image. Trade-off: the largest originals are left out.
Problems: label/validate/overlays code plus coco_utils.py and geometry.py are committed here because the script imports them; none of it has been run yet (Steps 4-7).
Next: owner picks IDs to delete (Step 3).

## 2026-12-07 14:14 · Step 3: delete 17 IDs, top up to 170
Task: `delete` with the owner's 17 IDs (file + sources.csv row removed, rejected.csv reason visual_cleanup), then `download --target 170`. Added `sheets --ids` to show only the new images.
Result: 153 left after delete; 17 downloaded, 0 rejected. Second run: "0 downloaded, 170 skipped"; 170 files = 170 rows, min short side 1,024 (original and stored), max long side 2,048, 0 exact / 0 near duplicates, 0 rows missing url/author/licence. New IDs on outputs/contact_sheets/new_sheet_01.jpg.
Next: owner reviews the 17 new images; then commit data/images/ and start Step 4.

## 2026-12-07 14:22 · Step 3 done: 6 more deleted, first image commit
Task: owner deleted 6 of the new images (no top-up, about 164 kept). Removed the temporary `data/images/` line from .gitignore and committed the images.
Result: second run `download --target 164`: "0 downloaded, 164 skipped" (the default target 170 would have topped up). 164 files = 164 rows, min short side 1,024 (original and stored), max long side 2,048, 0 exact / 0 near duplicates, 0 rows missing url/author/licence. data/images/ = 69.0 MB. 23 visual_cleanup rows in rejected.csv.
Next: Step 4, the 10-image DINO gate.

## 2026-12-07 14:45 · Step 4: DINO gate failed (Issue 4)
Task: `python collect_and_annotate.py label --gate` on 10 seeded images (data/gate_images.json, raw cache in data/dino_raw/).
Result: 9.5-25.5 s per image (mean 14.7). 111 raw boxes -> 6 after Stage B; 5 of 10 images with zero boxes; every final box checked by eye was wrong (capacitor and a coin called crystal oscillator, whole board called IC). Scratch test on 3 images: one class per prompt finds real objects but with wrong classes and 5x the time (about 5 h for 164 images on this CPU).
Problems: the gate does not pass. Details and the test table in docs/issues.md.
Next: owner chooses how to label (Kaggle GPU, accept weak labels, or fewer classes).

## 2026-12-07 16:05 · Step 4: prepare the Kaggle GPU run (owner chose option 1)
Task: `label` gets `--model tiny|base`, `--per-class` (one prompt per class) and `--stage-a-only`; one cache folder per model+mode (old gate files moved to data/dino_raw/tiny_joint/); the gate reuses data/gate_images.json; Playwright/dotenv load lazily; new `pack` command builds the upload zip. Run: `python collect_and_annotate.py pack`.
Result: import works without Playwright/dotenv; cached tiny gate re-run gives the same numbers (111 raw -> 6, 5 of 10 empty); zip = 169 files, 72.6 MB, no .env values found. Per-class smoke test (tiny, CPU, image 43181865): 42 raw boxes, all with clean class names, 47 s.
Why this way: the GPU removes the 5x cost of per-class prompts; base is tried too (owner). The zip holds only images, sources.csv, the gate list and the 3 code files.
Next: owner runs the tiny vs base gate on Kaggle.

## 2026-12-07 16:20 · Step 5/7 code: dataset.py and tests (while Kaggle runs)
Task: wrote dataset.py (splits by uploader with the 25 % group rule, norm stats, PCBDataset with seeded OpenCV resize + flip/rotate/scale/shift, collate_fn, sample images) and tests: box transform [PDF], broken COCO files, DINO-to-COCO conversion (landscape and portrait). Run: `python -m pytest -q`.
Result: 35 passed in 7.6 s. Check that the box test can fail: with the 0.5 px shift removed in memory, 2 tests fail (exact flip and combined). `python dataset.py` not run yet: it needs annotations.json.
Next: Kaggle gate results, then labels, validate, `python dataset.py`.

## 2026-12-07 16:32 · Add docs/step_log.md
Task: new per-step file (owner's request): for every step of every phase, observation, problem and solution, linked to the issue numbers in docs/issues.md. Updated when a problem is solved (not append-only). Phase 1 Steps 0-8 filled in.
Result: not run (documentation).
Next: Kaggle gate results.

## 2026-12-07 17:10 · Step 4: Kaggle gate, tiny vs base (per class)
Task: owner ran `label --gate --model tiny|base --per-class` on a Kaggle T4 GPU and downloaded gate_results.zip (checked: 44 entries, no unsafe paths); raw files copied to data/dino_raw/{tiny,base}_perclass/. Threshold sweep on the cache (scratch script, no DINO).
Result: tiny 2.7 s / base 3.1 s per image; 0 broken phrases. Final boxes at threshold 0.30/0.25/0.20: tiny 10/22/33, base 8/18/42. Overlays: real connectors found; chips, capacitors, resistors missed; whole board called IC (score 0.80+); many parts called connector.
Problems: labels still weak except connectors (docs/issues.md, Issue 4).
Next: owner decides how to go on.

## 2026-12-07 17:45 · Step 4: Stage B tuned on the gate; hand-check tools
Task: owner chose option 1 (tiny, per class, all images on Kaggle; no tiles). Added a per-class size limit (`CLASS_MAX_BOX_FRACTION`) and tuned it and the thresholds on the 10 gate images. Added the hand-check page + handcheck.csv to `overlays`, and `handcheck-report`. DECISIONS.md and README: labels reliable only for "connector".
Result: every class prompt boxes the whole board (24-99 % of the image), so the 30 % limit is set for all 5 classes, not only IC (owner had suggested IC first). Raising the threshold from 0.20 to 0.25 removed correct connectors but kept wrong ones, so all classes use 0.20. Gate: 29 boxes (CON 24, XTAL 2, IC/CAP/RES 1 each), 3 of 10 images empty. 35 tests pass.
Next: unpack the full Kaggle run, write COCO, validate (checkpoint).

## 2026-12-07 17:14 · Correction: entry times
The times in the entries headed 16:20, 16:32, 17:10 and 17:45 were estimated, not read from the clock, and are too late: the system clock shows 17:13 IST at this entry. The Kaggle gate ran at 16:26-16:33 IST (Kaggle logs show UTC, 10:56-11:02); docs/issues.md is fixed. From now on every entry time is read from the clock.

## 2026-12-07 17:28 · Steps 4-5: full labels on Kaggle, COCO written and validated (checkpoint 4)
Task: owner ran `label --model tiny --per-class --stage-a-only` on Kaggle (154 new + 10 cached, 395 s) and downloaded dino_raw_full.zip. Checked: 164 JSON files, no unsafe paths, ids and sizes match sources.csv, model tiny, 5 prompts. Then `python collect_and_annotate.py label --model tiny --per-class` (Stage B + COCO + validation) and `python collect_and_annotate.py validate`.
Result: Stage B 5,499 raw -> 3,563 (threshold) -> 2,496 (size) -> 2,375 (class NMS) -> 1,048 (cross-class NMS, 1,327 removed); 0 dropped phrases. Boxes / images: IC 87/36, CAP 94/52, RES 66/43, CON 675/141, XTAL 126/66; 14 of 164 images with zero boxes. annotations.json: 164 images, 1,048 annotations, 10 licences; annotation_scores.json: 1,048 keys. Validation: PASSED (schema, logic, pycocotools), exit code 0.
Problems: only "connector" is reliable (gate); the other counts are DINO's guesses.
Next: Step 6 overlays + hand-check, Step 7 `python dataset.py`.

## 2026-12-07 17:32 · Steps 6-7: overlays, hand-check sheet, first dataset.py run (checkpoint 5)
Task: `python collect_and_annotate.py overlays` (10 non-gate images incl. the widest and 3 portraits, outputs/handcheck.html, handcheck.csv); `python dataset.py`; `python -m pytest -q`.
Result: coordinates match on the portrait 44834091 and the widest 135211843 (boxes sit on the objects). dataset.py: validation PASSED; splits 115/25/24 (70.1/15.2/14.6 %); every class has >= 4 images in val and test; norm mean [0.488, 0.502, 0.453], std [0.304, 0.273, 0.283]; batch (8, 3, 256, 256) float32; 10 augmented samples (boxes follow flips and rotation). Box test 15 passed; all tests 35 passed.
Problems: group rule: uploader "Raymond" has 43 images (26.2 %); uploader + category still 42 (25.6 %), so the rule split that group by image: 21 train / 13 val / 9 test, i.e. 13 of 25 val images from one uploader (leakage). Simulation with the group kept whole: same 115/25/24, no leakage, >= 3 images per class in val and test. Owner decides; splits.json and norm_stats.json not committed yet.
Next: owner fills handcheck.csv and decides the group rule.

## 2026-12-07 18:14 · Step 7: split saved with the big uploader group kept whole
Task: owner chose "keep whole". Deviation logged in DECISIONS.md; `MAX_GROUP_FRAC` 0.25 -> 0.26; make_splits now also prints the top-5 uploaders per split and boxes per class per split. Run: `python dataset.py --resplit`.
Result: 115/25/24. Raymond 42/1/0 (his 1 val image is from another crawl category, so it formed its own small group); next 4 uploaders all in train. Images with the class (train/val/test): IC 28/5/3, CAP 41/7/4, RES 30/7/6, CON 101/23/17, XTAL 45/8/13. Boxes: IC 76/6/5, CAP 79/10/5, RES 52/7/7, CON 482/115/78, XTAL 97/11/18. Norm mean [0.524, 0.551, 0.495], std [0.311, 0.271, 0.288]. Batch (8, 3, 256, 256). Exit 0.
Problems: IC has only 3 test images; test numbers for IC will be very noisy.
Next: second hand-check page (20 more images).

## 2026-12-07 18:20 · Step 6: second hand-check page (20 more images)
Task: owner filled the first 10 rows of handcheck.csv. Added `overlays --second`: 20 random images (seed 42) that are not gate images and not the first 10; writes outputs/handcheck2.html and handcheck2.csv (numbered 11-30). `handcheck-report` now reads both CSVs. Run: `python collect_and_annotate.py overlays --second`.
Result: 20 images, 0 overlap with the first 10 or the gate. annotations.json, annotation_scores.json, splits.json and handcheck.csv unchanged (same file hashes before and after). Numbers not computed yet (owner's instruction).
Next: owner fills handcheck2.csv; then the 30-image report.

## 2026-12-07 18:26 · Second-round overlays in their own folder
Task: owner asked for the 20 new overlays in outputs/overlays_2/. `overlays --second` now draws there and handcheck2.html links there; the 20 copies were removed from outputs/overlays/.
Result: overlays/ 10 files, overlays_2/ 20 files, 20 page links to overlays_2/; handcheck2.csv unchanged (same hash).
Next: owner fills handcheck2.csv.

## 2026-12-07 18:46 · Step 6: 30-image hand-check; crystal oscillator dropped
Task: handcheck2.csv replaced with the owner's 20 rows (only really_present changed). `python collect_and_annotate.py handcheck-report` on all 30. Owner chose to drop "crystal oscillator": `DROPPED_CLASSES`/`LABEL_CLASSES` added (DINO prompts unchanged), Stage B re-run from the raw cache (`label --model tiny --per-class`, no DINO run), `python dataset.py --resplit`.
Result: image-level precision / recall (said / real / both): CON 52 % / 93 % (27/15/14), CAP 67 % / 30 % (9/20/6), RES 60 % / 23 % (5/13/3), IC 40 % / 12 % (5/17/2), XTAL 14 % / 67 % (14/3/2); identical to the owner's own count. After the drop: 1,017 boxes (IC 89, CAP 118, RES 70, CON 740), 939 crystal phrases dropped, 14 images empty; validation PASSED; 35 tests pass; splits.json and norm_stats.json byte-identical. Positive images train/val/test: IC 30/5/3, CAP 50/8/7, RES 32/7/6, CON 105/23/18. Always-yes F1 (val / test): IC 0.33/0.22, CAP 0.48/0.45, RES 0.44/0.40, CON 0.96/0.86.
Problems / limits: 30 images only, so each value moves 3-10 points per image. The hand-check judged the 5-class labels; after the drop CON gained 65 boxes, so CON precision on the new labels may be lower. Connector is in 91 % of train images, so presence is almost trivial for it. Hand-check method sentence for the README waits for the owner's N.
Next: owner approves the CNN target; README update.

## 2026-12-07 19:07 · Step 8: hand-check on final labels, CNN target, README, DoD
Task: owner reviewed all 30 hand-check rows and approved the CNN target. Added `handcheck-report --from-coco` (DINO classes from the current annotations.json). Recorded the target in DECISIONS.md, closed open questions 1, 4, 5, 6. Wrote the README Phase 1 section (how to run, Kaggle steps, Stage B, label quality with the owner's sentence, limits).
Result: on the final 4-class labels 4 of 30 rows changed (3 gained a correct class, 1 a wrong IC). Precision / recall: CON 54 % / 100 % (28/15/15), CAP 70 % / 35 % (10/20/7), RES 67 % / 31 % (6/13/4), IC 33 % / 12 % (6/17/2). CON and CAP precision rose slightly (52 -> 54 %, 67 -> 70 %). Final checks: `validate` PASSED, exit 0; `python dataset.py` uses the existing splits.json, batch (8, 3, 256, 256), exit 0; 35 tests pass; ruff check and format clean.
Problems / limits: 30 images only; the about 95 boxes that came back after dropping crystal may include false alarms; "CON >= 4" means 4 or more DINO connector boxes.
Next: Phase 2 plan for approval.

## Definition of done: Phase 1 report (2026-12-07 19:07)
Scraper
- At least 150 images [PDF]: **met**, 164 ("images in data/images : 164").
- Shorter side >= 1,024 px on original and stored [OURS]: **met**, min 1,024 / 1,024.
- No duplicates [OURS]: **met**, 0 exact, 0 near (dHash <= 6).
- sources.csv has URL, author, licence for every image [OURS]: **met**, 0 rows missing.
- Re-run does not re-download [OURS]: **met**, "0 downloaded, 164 skipped".
Labeling
- annotations.json strict COCO, passes jsonschema, logic checks, pycocotools [PDF]: **met**, `validate` PASSED, exit 0.
- 10 overlays viewed and judged reasonable [OURS]: **partly met**. 30 overlays reviewed by the owner; box positions are right, classes are often wrong (no class reliable; numbers above).
- Box coordinates match the stored files [OURS]: **met**, overlays on the stored copies (portrait 44834091, widest 135211843), real-size check in validation, conversion test (landscape and portrait).
- Hand-check (revised: 10 images, presence only) [OURS]: **met and extended**, 30 images, per-class precision and recall.
dataset.py
- Synthetic-box test keeps every box on its rectangle [PDF]: **met**, tests/test_geometry.py 15 passed; fails when the 0.5 px shift is removed.
- DataLoader returns a batch of the expected shape and reads splits.json [PDF]: **met**, (8, 3, 256, 256), "using existing splits.json".
Other
- ruff passes: **met**. Fresh-venv test and exact pins: **not checked** (moved to the end of the project by the deadline revision).

## Walkthrough: Phase 1 (in the order the code runs)
**collect_and_annotate.py** (one script, one subcommand per step; `main()` sets up logging to the console and `logs/collect.log`, then runs the chosen command).
1. `scrape`: `load_contact()` reads SCRAPER_CONTACT from .env (never printed) and `build_user_agent()` makes the Wikimedia User-Agent. `html_only_page()` opens a browser page that loads only HTML. `crawl()` walks categories breadth-first; `crawl_category()` visits every page of one category through `visit_page()` (pause, wait once on HTTP 429, stop on a second) and `read_category_page()` (subcategories, file titles, next page). `filter_candidates()` asks the Commons API in batches of 50 (`fetch_metadata()` via `polite_get()`), turns each record into a row (`page_to_candidate()`, `clean_text()`) and applies `reject_reason()`; drops go to rejected.csv (`add_rejection()`). `report_funnel()` prints the counts.
2. `download`: shuffles the candidates (seed 42), skips stored and blocked ones and files over `--max-mb`. `download_all()` calls `process_candidate()` per file: `get_original()` (cached in data/raw), SHA-256 duplicate check, `decode_to_bgr()` (EXIF rotation, 8-bit 3-channel, transparency on white), `check_decoded()` (real size), `resize_for_storage()` (`storage_scale()`), `dhash()` + `near_duplicate_of()`, JPEG 90 without EXIF, `source_row()` appended to sources.csv at once. `report_stored()` prints the evidence (counts, minimum sizes, `duplicate_pairs()`).
3. `sheets` and `delete`: `thumbnail()` and `cmd_sheets()` make contact sheets (`--ids` for chosen images); `delete_image()` removes a file, its raw DINO files and adds it to rejected.csv.
4. `pack`: zips images, sources.csv, the gate list and the 3 code files for Kaggle; `secret_values()` reads .env values so the zip can be scanned for them.
5. `label`: `DinoConfig` holds model and prompt mode. Stage A: `run_stage_a()` loads DINO once (`load_dino()`, GPU if available) and, for each image without a cache file, `detect()` runs every prompt (`detect_one_prompt()`) and saves the raw boxes to data/dino_raw/<tag>/<id>.json. `--stage-a-only` stops here (Kaggle). Stage B, per image (`load_finals()` -> `stage_b()`): `map_phrase()` (phrase to kept class), `single_box_filters()` (clip, threshold, `max_box_fraction()`), `classwise_nms()` and `cross_class_nms()` (both use `nms()`); `report_stage_b()` prints the counts. `build_coco()` writes strict COCO (`dino_box_to_coco()`, `coco_licenses()`) plus the scores file, then `run_validation()`. `--gate` runs only the 10 gate images (`gate_rows()`, `run_gate()`) with overlays.
6. `validate`: `run_validation()` -> `coco_utils.validate_coco()`; exit code 1 on any error.
7. `overlays` and `handcheck-report`: `pick_overlay_rows()` / `pick_second_rows()` choose images, `draw_overlay()` draws boxes, `write_handcheck_page()` and `write_handcheck_csv()` make the hand-check page and sheet. `handcheck-report` reads both sheets (`parse_codes()`), counts with `tally()` (DINO classes from the sheet or, with `--from-coco`, from `coco_class_sets()`) and prints precision and recall.

**coco_utils.py**: `check_schema()` (strict jsonschema we wrote: required fields, types, no extras), `check_references()` + `check_box()` (unique ids, known images/categories/licences, box size, inside the image, area), `check_files()` + `image_size()` (files exist, real size = JSON size, no unlisted files), `check_scores()`, `check_sources()`, `check_pycocotools()`; `validate_coco()` runs them in order and `print_report()` prints the result.

**geometry.py**: pure NumPy box maths in edge coordinates: `xyxy_to_xywh()` / `xywh_to_xyxy()`, `box_area()`, `iou_matrix()`, `clip_boxes()`, `scale_boxes()` (resize, no shift), `box_corners()` and `affine_boxes()` (4 corners with the 0.5 px edge/centre shift, min/max envelope), `transform_boxes()` (clip and drop boxes with less than 30 % visible).

**dataset.py** (`main()`): `validate_coco()` with a header-only size check; `get_splits()` loads splits.json or builds it with `make_splits()`: `make_groups()` (uploader, then uploader + category for groups above 26 %, `regroup_big()`, `print_group_sizes()`), `assign_splits()` (whole groups, largest first, into the split furthest below its target), then `class_counts()`, `uploader_table()`, `box_counts()`. `compute_norm_stats()` gives train mean/std at 256x256. `PCBDataset` reads the COCO file (`boxes_by_image()`); `raw_sample()` does `read_rgb()`, `resize_sample()` and, in training, `random_matrix()` -> `affine_matrix()` (flip, rotate, scale, shift) -> `apply_affine()` (cv2.warpAffine + `transform_boxes()`), seeded by (seed, epoch, index); `__getitem__()` adds `normalize()`. `collate_fn()` stacks images and keeps boxes as lists. `save_samples()` draws 10 augmented samples.

**tests/**: test_geometry.py (box transform test [PDF]: each transform alone and combined, exact flip, large-box IoU, non-square resize, border clipping, 30 % rule), test_coco_utils.py (broken COCO files fail each check), test_box_conversion.py (landscape and portrait DINO-to-COCO conversion).

## 2026-12-07 19:46 · Acceptance fixes: Raymond's last photo to train, CON config
Task: owner's acceptance checks. `keep_uploaders_together()` added to dataset.py (each uploader in its majority split; moves recorded under "moved" in splits.json) and applied to the existing splits.json without a new random split. `python dataset.py` recomputed norm_stats.json and wrote configs/cnn_targets.json (once, never recomputed). DECISIONS.md exception logged; README split numbers and an outputs/ note updated. Secret scan of all 24 commits: no .env value or API-key pattern found.
Result: only image 120413455 moved (val -> train); split 116/24/24; 0 uploaders in more than one split; Raymond 43/0/0; a fresh make_splits() gives the same lists. Class presence train/val/test: IC 31/4/3, CAP 51/7/7, RES 32/7/6, CON 106/22/18. Norm mean [0.527, 0.554, 0.498], std [0.311, 0.271, 0.289]. CON threshold 4 (train median 4.0); positives 59/116, 11/24, 14/24; config unchanged on a second run. Box test 15 passed, all tests 35 passed, dataset.py exit 0, ruff clean.
Problems: IC has 4 val and 3 test images, so its scores will be noisy. The 19:07 DoD report and walkthrough above still say 115/25/24 for the split; this entry supersedes those split numbers (dataset.py walkthrough: `make_splits()` now also calls `keep_uploaders_together()` and `report_splits()`, and `main()` calls `target_config()`).
Next: handoff note for Phase 2.

## 2026-12-07 19:55 · Fix outdated requirements.txt comment
Task: the comment said exact pins come at "Phase 1, Step 8"; the deadline revision moved them to the end of the project. Comment and the handoff note updated. Files: requirements.txt, docs/handoff_phase2.md (no command to run).
Result: not run (comment only).
Next: owner approves the Phase 2 plan.

## 2026-12-07 20:08 · Overlays of all 164 images (browsing only)
Task: owner asked for boxes drawn on every image. Added `overlays --all` (draws the final annotations.json boxes into outputs/overlays_all/, no hand-check files). Run: `python collect_and_annotate.py overlays --all`.
Result: 164 overlays, 1,017 boxes; 171 data files (images, annotations, scores, splits, norm stats, target config, hand-check CSVs) unchanged by hash. outputs/ is git-ignored.
Problems: the folder includes val and test images, so Stage B must not be re-tuned on what is seen there.
Next: owner approves the Phase 2 plan.

## 2026-12-07 20:35 · Handoff check and split-rule consistency fixes
Task: checked every number in docs/handoff_phase2.md against the files (all matched; command list, the post-tag commits and the split wording were incomplete). Fixed the handoff; DECISIONS.md "Label quality" row now shows the final 4-class numbers first; the exact split rule (limit 26 %, `MAX_GROUP_FRAC = 0.26`, not "about 25 %") is written the same way in DECISIONS.md, README.md and splits.json. dataset.py: only the rule text, two new splits.json keys (`max_group_frac`, `assignment`) and two docstrings ("25 %" -> 26 %, category ids 1-5 -> 1-4). Run: `python dataset.py --resplit`.
Result: train/val/test lists, `moved` (1 image) and norm_stats.json identical to before; cnn_targets.json unchanged by hash; 116/24/24, 0 uploaders in two splits; COCO validation PASSED; 35 tests passed; ruff clean.
Why this way: splits.json is written by code, so its text is fixed in dataset.py; otherwise a later `--resplit` would bring the old text back.
Next: write docs/phase2_plan.md for owner approval.

## 2026-12-07 21:15 · Private GitHub repo and push; assignment PDF kept local
Task: added remote `origin` (github.com/Tanmay0108/augle-pcb-assignment), pushed `main` and the `phase1-done` tag; .gitignore now excludes docs/Augle_AI_AI_Intern_Assignment.pdf (owner: the confidential brief is never pushed). Handoff updated. Run: `git push -u origin main`, `git push origin phase1-done`.
Result: anonymous GitHub API lookup returned 404 (not public) before the push; push exit code 0; remote `main` = local `c19b294`, tag = `9e7218d`. The PDF is in no commit.
Problems: reviewer access not shared yet (the PDF does not say which account; ask Augle).
Next: owner approves the Phase 2 plan changes.
