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
