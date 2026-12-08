# Handoff to Phase 3 (checked in files and git, 2026-12-08 10:45 IST; LLM choice added 11:00)

Marked **[unverified]** where a fact could not be checked from here.

## State
- Tags (local and on GitHub): `phase1-done` = `9e7218d`, `phase2-done` = `0711a83`. Commits after the tag: random-level correction (`fb9e9db`), README fixes (`76d93f4`), this note.
- Remote: private repo github.com/Tanmay0108/augle-pcb-assignment. Tests: **72 passed** (`python -m pytest -q`). Untracked only: run logs of git-ignored runs, `Steps.txt`, old draft `docs/phase2_3_plan.md`, a modified `logs/collect.log`.
- Main Phase 2 result: run `main_ap_s42` (seed 42, fixed before any test use), best epoch 18, `results/phase2/best.pt`. Test set used once; `python train.py --evaluate` refuses to run again.

## What Phase 2 produced (results/phase2/)
- `eval_report.md/.json` (per class vs always-yes and random-order AP), `metrics.jsonl` (28 lines), `run_config.json`, `best.pt`, `curves.png`, `augmented_samples.png`, `tensorboard_samples_epoch18.png`, `shuffle_test.json`; `extra/` = seeds 43-44, no-skip runs, first run, diagnostic, first report.
- `metrics.jsonl` schema 2, one line per epoch: schema, run, seed, epoch, lr, train_loss, val_loss, val_f1 / val_ap (keys IC, CAP, RES, CON), val_macro_f1, val_macro_ap, select_ap, grad_norm, is_best, epoch_time_s. Files in `extra/first_run_valloss_s42` and `extra/diag_noes_s42` are schema 1 (no select_ap).
- Outcome: F1 at 0.5 below always-yes for every class; on test only RES above the random-order level (weak); labels come from DINO.

## What exists for Phase 3
- `auditor_tools.py`: `find_small_boxes` (area from each bbox; area < 0.25 % of the image or short side < 32 px) and `class_distribution` (per class, optional split); 5 tests in `tests/test_auditor_tools.py`. On annotations.json: 28 small boxes in 17 images; imbalance ratio 10.57.
- Installed and pinned in requirements.txt (126 pins): chromadb 1.5.9, sentence-transformers 6.3.0, openai 3.65.0. **streamlit not installed, not pinned.** bge-small-en-v1.5 is in the Hugging Face cache. `scripts/check_llm_models.py` + `docs/llm_model_check.md`: live tool-calling test of 7 models. `journal/phase3_auditor.md` exists (1 entry). `llm_auditor.py` not written.

## PDF Phase 3 requirements
1. An LLM workflow that ingests the COCO JSON and the training metrics log; chunk and embed them into a vector store.
2. Natural-language questions about the dataset's statistical health; retrieval must ground answers with relevant chunks from the annotation data.
3. The LLM can call a custom Python tool that parses the JSON and computes areas (e.g. suspiciously small boxes, class imbalance); at least two distinct tool-call scenarios in the final demo.
- Deliverable `llm_auditor.py`: "Complete RAG pipeline with tool-calling implementation and demo queries". README needs an end-to-end demo with logged outputs. Grading: LLM & Agentic Logic 25 %.

## Settled Phase 3 decisions (DECISIONS.md) and what is unverified
- Embeddings bge-small-en-v1.5 (local); vector store ChromaDB 1.x; plain `openai` SDK with another base_url, no LangChain; UI Streamlit chat with expanders, **terminal path first** (owner).
- LLM chain (decided 2026-12-08, tested): **main Groq `openai/gpt-oss-120b`**, **fallback OpenRouter `nvidia/nemotron-3-ultra-550b-a55b:free`**; spare `nvidia/nemotron-3.5-super-vl:free`; Ollama dropped. Both keys work; both models called the right tool with the right arguments in 3 / 3 runs and answered from the tool result. Groq qwen3.8-27b failed (invented tool names). Limits: Groq 1,000 requests/day and 8,000 tokens/min for gpt-oss-120b (keep prompts small); OpenRouter free 50 requests/day, 20/min, failed requests count (18 used on 2026-12-08). **[unverified]** the reported further Groq cut on 14 Dec (one blog); how long the free models stay available.
- Demo script: (1) small boxes (find_small_boxes), (2) class imbalance (class_distribution), (3) best validation score and epoch, retrieval only, answered with `select_ap`. Answers show the chunks they used; cached answers as a safety net.
- Phase 3 DoD: tools tested without the LLM; COCO JSON + metrics log chunked, embedded, stored [PDF]; 2 tool-call questions + 1 retrieval-only, live, logged [PDF]; grounded answers [PDF]; fallback chain works when the main model is forced to fail; Streamlit starts and answers.

## Open items
Reviewer access (not shared; account unknown, ask Augle) [unverified from here]; clean-venv test; final re-pin (after streamlit); README Phase 3 section and file map (add llm_auditor.py); deadline in DECISIONS.md (02:20 on 2026-12-08) has passed [owner to confirm the new one].

## Gotchas
- Windows PowerShell 5.1: no `&&`; inline Python with quotes breaks (use a script file); `git commit -m` with quotes splits the message, use `git commit -F <file>`; write files with `-Encoding utf8`; pip's "new version" notice shows as a red error with exit code 0.
- No GPU (torch 2.15.0+cpu). Install new packages with `-c requirements.txt` so no pinned version changes.
- `.env` keys by name only: SCRAPER_CONTACT, GROQ_API_KEY, OPENROUTER_API_KEY. Never print, log or commit values; scan staged files before each commit.
- Phase 3 reads `results/phase2/metrics.jsonl`, not `runs/` (git-ignored). The assignment PDF in `docs/` is git-ignored and must never be pushed.

## Next step
Write `docs/phase3_plan.md` for the owner's approval. No code before approval.
