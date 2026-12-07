# Handoff to Phase 2 (facts checked in files or git, 2026-12-07 19:50 IST)

**State:** Phase 1 accepted. Tag `phase1-done` = commit `9e7218d`. No git remote yet.
**Data:** 164 images (`data/images/`); split 116 / 24 / 24 (train / val / test) by uploader, seed 42; no uploader in two splits.
**Classes (4):** integrated circuit, capacitor, resistor, connector. Crystal oscillator dropped (hand-check precision 2/14).
**CNN target:** IC, CAP, RES = presence (>= 1 DINO box). CON = DINO drew >= 4 connector boxes; threshold 4 = train median, in `configs/cnn_targets.json` (written once by `dataset.py`, never recomputed). Positives: 59/116, 11/24, 14/24.

## Key files
- `collect_and_annotate.py`: Phase 1 commands (scrape, download, label, validate, overlays, handcheck-report, pack).
- `dataset.py`: `PCBDataset` (resize to 256x256, train-only flip/rotate/scale/shift with boxes), `collate_fn`, splits, norm stats, target config.
- `geometry.py`: box maths (edge coordinates, 0.5 px shift for warps). `coco_utils.py`: 3-layer COCO validation.
- `annotations.json` (strict COCO, 1,017 boxes) + `annotation_scores.json`; `splits.json`; `norm_stats.json` (train mean/std).
- `data/dino_raw/tiny_perclass/`: raw DINO output (164 files), so labels rebuild without DINO.
- `handcheck.csv`, `handcheck2.csv`: 30-image hand-check. `sources.csv`: URL, author, licence.
- `DECISIONS.md` (decisions, DoD), `docs/issues.md` (problems + evidence), `docs/step_log.md`, `journal/phase1_collection_labeling.md`.

## Label-quality limits (30-image hand-check on final labels)
- Precision / recall: CON 54 % / 100 %, CAP 70 % / 35 %, RES 67 % / 31 %, IC 33 % / 12 %. No class is reliable.
- Labels measure DINO, not the truth; about 95 boxes returned after the crystal drop may be false alarms.
- IC has only 4 val and 3 test images: noisy scores.

## Postponed
- Exact pins: `requirements.txt` has names only (its comment still says "Phase 1, Step 8"; pins moved to the project end).
- Fresh-venv test; private GitHub repo and push.
- Not installed yet: tensorboard, chromadb, sentence-transformers, openai, streamlit.
- `docs/phase2_3_plan.md` is an uncommitted draft, not approved.

## Gotchas
- Windows PowerShell 5.1: no `&&`; write files with `-Encoding utf8`; Python inline code with quotes breaks, use script files.
- No GPU: torch 2.15.0+cpu, `cuda` False; code picks GPU if present. Python 3.12.10, transformers 5.26.0, OpenCV 5.1.0.
- Kaggle (GPU T4): upload `outputs/kaggle_upload.zip` from `pack` (no .env), turn on GPU + Internet, `pip install transformers==5.26.0 jsonschema`, copy `/kaggle/input` (read-only) to `/kaggle/working`. Kaggle logs are UTC.
- `.env` holds SCRAPER_CONTACT, GROQ_API_KEY, OPENROUTER_API_KEY; scan of all commits found none of them.

## Next step
Owner approves the Phase 2 plan; then install the Phase 2 packages and start `train.py`.
