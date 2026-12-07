# Phase 3 journal: LLM auditor

Plan: Phase 3 part of docs/phase2_3_plan.md (draft; terminal path first, Streamlit after). Started early, while Phase 2 runs, on the owner's request.

## 2026-12-07 22:15 · Auditor tool functions (no LLM yet)
Task: auditor_tools.py with plain functions over annotations.json: `find_small_boxes` (areas computed from each bbox; flags area < 0.25 % of the image or short side < 32 px, our default since the PDF gives none; smallest first, DINO score attached, list capped at 20) and `class_distribution` (boxes / images per class, shares, empty images, imbalance ratio; whole set or one split). Tests: tests/test_auditor_tools.py (5). Run: `python -m pytest -q tests/test_auditor_tools.py`.
Result: 5 passed. On annotations.json: 28 small boxes in 17 images (connector 26, capacitor 2); 1,017 boxes, imbalance ratio 10.57 (connector 740 / resistor 70), 14 images without boxes.
Why this way: tools stay testable without an LLM; llm_auditor.py will only describe and call them.
Next: Phase 2 decision first; then the RAG ingestion (chunks of annotations.json and metrics.jsonl into ChromaDB with bge-small).
