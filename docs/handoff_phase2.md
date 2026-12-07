# Handoff to Phase 2 (facts checked in files or git, 2026-12-07 20:33 IST)

**State:** Phase 1 accepted. Tag `phase1-done` = commit `9e7218d`; the tag stays there.
**Remote:** `origin` = https://github.com/Tanmay0108/augle-pcb-assignment (private; anonymous API lookup returns 404). `main` and the `phase1-done` tag pushed 2026-12-07. Access for the reviewer: not shared yet (reviewer's GitHub account not known). The assignment PDF in `docs/` is git-ignored and never pushed.
**After the tag:** the commits on `main` after the tag only add small things: this note (`72071ab`), a requirements.txt comment fix (`2273f2b`), `overlays --all` for browsing all 164 overlays (`bb9065c`), and a docs/split-text consistency fix (the commit that added this line). None of them changes the images, labels, split lists or norm stats.
**Data:** 164 images (`data/images/`); split 116 / 24 / 24 (train / val / test), seed 42; no uploader in two splits.
**Split rule (as `make_splits()` applies it):** group = uploader; any group above 26 % of the images (`MAX_GROUP_FRAC = 0.26`, more than 42.6 of 164) is regrouped by uploader + crawl_category (still too big: split by image, not needed); whole groups go to the split furthest below its 70/15/15 target (seed 42, largest first); an uploader left in two splits is moved into their majority split. The agreed limit was "about 25 %"; 26 % keeps the 42-image group (25.6 %) whole. 1 image moved (120413455, val -> train). Details: DECISIONS.md, "Split rule as the code applies it".
**Classes (4):** integrated circuit, capacitor, resistor, connector. Crystal oscillator dropped (hand-check precision 2/14).
**CNN target:** IC, CAP, RES = presence (>= 1 DINO box). CON = DINO drew >= 4 connector boxes; threshold 4 = train median, in `configs/cnn_targets.json` (written once by `dataset.py`, never recomputed). Positives: 59/116, 11/24, 14/24.

## Key files
- `collect_and_annotate.py`: Phase 1 commands, 9 in all: scrape, download, sheets, delete, pack, label, validate, overlays (also `--second`, `--all`), handcheck-report.
- `dataset.py`: `PCBDataset` (resize to 256x256, train-only flip/rotate/scale/shift with boxes), `collate_fn`, splits, norm stats, target config.
- `geometry.py`: box maths (edge coordinates, 0.5 px shift for warps). `coco_utils.py`: 3-layer COCO validation.
- `annotations.json` (strict COCO, 1,017 boxes) + `annotation_scores.json`; `splits.json` (lists + the rule text, `max_group_frac`, `moved`); `norm_stats.json` (train mean/std).
- `data/dino_raw/tiny_perclass/`: raw DINO output (164 files), so labels rebuild without DINO.
- `handcheck.csv`, `handcheck2.csv`: 30-image hand-check. `sources.csv`: URL, author, licence.
- `DECISIONS.md` (decisions, DoD), `docs/issues.md` (problems + evidence), `docs/step_log.md`, `journal/phase1_collection_labeling.md`.

## Label-quality limits (30-image hand-check on final labels)
- Precision / recall: CON 54 % / 100 %, CAP 70 % / 35 %, RES 67 % / 31 %, IC 33 % / 12 %. No class is reliable.
- Labels measure DINO, not the truth; about 95 boxes returned after the crystal drop may be false alarms.
- IC has only 4 val and 3 test images: noisy scores.

## Postponed
- Exact pins: `requirements.txt` has names only; pins are written at the project end.
- Fresh-venv test; sharing repo access with the reviewer.
- Not installed yet: tensorboard, chromadb, sentence-transformers, openai, streamlit.
- `docs/phase2_3_plan.md` is an old uncommitted draft (outdated times and numbers). It is superseded for Phase 2 by a new Phase 2 plan; its Phase 3 part stays a draft. Kept, not deleted.

## Gotchas
- Windows PowerShell 5.1: no `&&`; write files with `-Encoding utf8`; Python inline code with quotes breaks, use script files.
- No GPU: torch 2.15.0+cpu, `cuda` False; code picks GPU if present. Python 3.12.10, transformers 5.26.0, OpenCV 5.1.0.
- Kaggle (GPU T4): upload `outputs/kaggle_upload.zip` from `pack` (no .env), turn on GPU + Internet, `pip install transformers==5.26.0 jsonschema`, copy `/kaggle/input` (read-only) to `/kaggle/working`. Kaggle logs are UTC.
- `.env` holds SCRAPER_CONTACT, GROQ_API_KEY, OPENROUTER_API_KEY; scan of all commits found none of them.

## Next step
Owner approves the Phase 2 plan; then install the Phase 2 packages and start `train.py`.
