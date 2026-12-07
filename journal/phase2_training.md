# Phase 2 journal: CNN training

Plan: docs/phase2_plan.md (approved 2026-12-07 21:40 IST). Decisions: DECISIONS.md.

## 2026-12-07 21:44 · Phase 2 plan approved
Task: plan revised after the owner's 13-point review plus 5 PDF points and 4 owner additions; DECISIONS.md updated to match (PDF summary, CNN 0.31M, loss γ = 1, patience 3 / 10, epoch cap 100, seeds rule, pins, repo, retagged DoD). Files: docs/phase2_plan.md, DECISIONS.md (no command).
Result: not run yet (docs only).
Why this way: build the smallest end-to-end version first, gate on `--overfit 8`, first full run finished by 23:00 IST.
Next: install tensorboard + scikit-learn and pin requirements.txt.

## 2026-12-07 21:50 · Step 1: tensorboard + scikit-learn, exact pins
Task: installed tensorboard 2.22.0 and scikit-learn 1.9.1 (13 new packages incl. dependencies); requirements.txt now = `pip freeze` with exact pins. Files: requirements.txt. Run: `pip install -r requirements.txt`.
Result: 69 pins, all `==`; package metadata check: only colorama is Windows-only (pytest, tqdm, typer) and carries `; sys_platform == "win32"`; `pip install --dry-run -r requirements.txt` exit 0.
Changed: was package names only; benefit: the [PDF] "pin exact versions" is met now, not only at the end. Trade-off: re-pin needed after the Phase 3 installs and from a clean venv at the end.
Next: dataset.py targets, image cache, draw_boxes.
