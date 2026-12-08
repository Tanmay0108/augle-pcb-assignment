# Handoff after Phase 3 (2026-12-08)

Checked in git and files on 2026-12-08. All three phases are done.

## State
- Branch `main`, pushed; the last code commit is `a7348b7`, later commits change documents only (README review fixes `34e768b`, this note).
- Tags (local and GitHub): `phase1-done` = `9e7218d`, `phase2-done` = `0711a83`, `phase3-done` = `d73a702` (set after the fresh-clone check passed; do not move tags).
- `python -m pytest -q`: 139 passed. `ruff check .`: "All checks passed!". `ruff format --check .`: "41 files already formatted".
- Fresh clone from GitHub with the README steps and an empty model cache (2026-12-08): validation, dataset.py, 139 tests, overfit gate, training (all 28 metrics.jsonl lines identical), ingest, demo 4 of 4, Streamlit start. Not re-run: scrape, download, DINO labeling, test evaluation (runs once by design). Its logs are kept outside the repo (folder `Augle_fresh_clone_test_logs_2026-12-08` in the owner's Downloads).
- requirements.txt: 135 exact pins, final re-pin from the clean venv (identical); colorama keeps `; sys_platform == "win32"`.

## Phase 3 in one paragraph
`llm_auditor.py`: 198 chunks (1 overview, 4 class, 164 image, 28 epoch, 1 run summary) from annotations.json and results/phase2/metrics.jsonl, bge-small-en-v1.5 embeddings in ChromaDB (`chroma_db/`, git-ignored, rebuilt by `ingest`), retrieval 2 summary + 2 detail chunks (named image or epoch fetched by id), two tools (`auditor_tools.py`: find_small_boxes, class_distribution), Groq `openai/gpt-oss-120b` with OpenRouter `nvidia/nemotron-3-ultra-550b-a55b:free` as backup, a no-AI fallback (chunks + tool result) when both fail, the `demo` command with checks. `auditor_app.py`: Streamlit chat (UI only). Logged runs in `results/phase3/`: demo_log.md (live, 2026-12-08 14:37:32, 4 of 4), demo_log_force_fail_groq.md (14:41:13, 4 of 4, Nemotron answered), extra_questions_log.md (14:30:40, unchecked; the camera answer is wrong).

## Where to read
- `journal/phase3_auditor.md`: every task in order, the Walkthrough (files and functions in run order, reviewer questions) and the Definition-of-done reports (Phase 3: all 12 met; Final: all met except sharing the repo).
- `docs/issues.md`: Issue 5 (first demo 2 of 4, solved), Issue 6 (extra-question weak spots, partly solved; camera answer and missing label-quality warning kept as limits by the owner).
- `docs/step_log.md`: Phase 3 Steps 0-9.
- `DECISIONS.md`: settled decisions; old entries are kept and the change log at the end says what replaced them (the latest change-log entry wins).
- README: summary at the top, OpenCV preprocessing section, Phase 3 section, Code quality, Fresh-clone check.

## Open items
1. **One-sitting end-to-end run** (agreed, postponed by the owner): in a temporary `git worktree` copy (reuse the existing `.venv`), run label (from the cached DINO output in `data/dino_raw/`) -> validate -> dataset.py -> train -> ingest -> demo; save one log outside the repo; put a short excerpt in the README saying the scrape and DINO itself were not re-run; delete the copy and check that no key is left. Do not run it in the project folder: `label` writes the current date into `annotations.json` (`date_created`), and the run would also overwrite `logs/collect.log`, `logs/train_main_ap_s42.log`, `norm_stats.json` (line endings), `results/phase3/demo_log.*` and `demo_cache.json`. Ask the owner before running.
2. **Share the private repo with the reviewer** (PDF Submission Note): the reviewer's GitHub account is not known; ask Augle.

## Gotchas
- Windows: model answers may contain characters cp1252 cannot print (U+202F); `llm_auditor.py` sets UTF-8 output, ad-hoc scripts must too. PowerShell 5.1 has no `&&`; use `git commit -F <file>`.
- `.env` keys (GROQ_API_KEY, OPENROUTER_API_KEY, SCRAPER_CONTACT): never print, log or commit; scan staged files before every commit.
- Limits: Groq 1,000 requests a day and 8,000 tokens a minute (20 s pause between demo questions); OpenRouter free models 50 requests a day, failed requests count.
- Harmless warnings: Hugging Face symlink warning on Windows; ruff "Failed to write cache file".
- The assignment PDF in `docs/` is git-ignored and must never be pushed.
