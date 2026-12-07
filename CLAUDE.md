# CLAUDE.md

Project: Augle A.I. intern assignment (AI/ML track), PCB components.
Pipeline: scrape PCB images -> auto-label with Grounding DINO-tiny (COCO JSON) -> train a custom PyTorch CNN -> Streamlit RAG auditor with tool calling.

Read DECISIONS.md before planning anything. It lists what is settled and what is still open. Do not reopen settled decisions without asking.

## How to work with me
- I am a beginner. Explain in simple English and say what each file and function does.
- Plan first, then code. Do one phase per session. Wait for my OK before implementing.
- Be critical. If my idea is wrong, say so and suggest a better one.
- If something is not specified, say it is not specified. Do not invent requirements.
- After each task, tell me how to run it and what output I should see.
- Before calling any task done, check it against the "Definition of done" in DECISIONS.md. Say which criteria are met, which are not, and which were not checked. Never claim a criterion is met without seeing the output.
- Before calling any task or phase done, check it against "Definition of done" in DECISIONS.md. Say which criteria are met and which are not. Do not claim a criterion is met without seeing the output.

## Environment (Windows, no GPU)
- Python 3.12, 64-bit, from python.org. Virtual environment in `.venv`.
- Create: `py -3.12 -m venv .venv`, then activate in PowerShell: `.venv\Scripts\Activate.ps1`
- requirements.txt lists packages only. Pin exact versions with `pip freeze` after installing in a clean venv.
- Keep the Python version in README.md.
- Secrets (GROQ_API_KEY, OPENROUTER_API_KEY) go in `.env`. Never commit `.env`. Keep it in `.gitignore`.
- Everything runs on CPU. Write code that uses a GPU if available, otherwise CPU.

## Deliverables (file names are fixed by the assignment)
collect_and_annotate.py, dataset.py, train.py, llm_auditor.py, requirements.txt, README.md

The PDF says what each named file must contain:
- dataset.py holds the Dataset class and all OpenCV preprocessing logic.
- train.py holds the CNN architecture, training loop, LR scheduler and tracking hooks.
- llm_auditor.py holds the RAG pipeline, tool calling and demo queries.
Keep that core logic inside those named files. Do not move it into other modules.

## Code structure and quality
- PEP-8. Type hints. A short docstring on every function saying what it does, its inputs and its output.
- Small functions that do one job. No function over about 40 lines unless there is a good reason.
- Inside each named file, group code in clear sections (config, helpers, main logic, a `main()` entry point).
- Shared helpers that several files need may live in small helper modules, for example COCO validation, bounding-box geometry, and plain auditor tool functions. The named files import them.
- No hidden global state. Pass config in as arguments. Constants (thresholds, paths, seeds, image size) sit at the top of the file.
- Fixed random seeds everywhere, so runs are reproducible.
- No pretrained backbone and no ResNet. The CNN is written from scratch.
- Manual training loop only. No Trainer wrappers.
- The COCO file must describe the exact image files stored in the repo. Resize first, then label that file. Never label one size and store another.
- COCO JSON must be validated (jsonschema, logic checks, pycocotools) before Phase 2 starts.
- Every geometric augmentation must transform boxes too. Add a small test for this.
- Auditor tools are plain functions that can be tested without an LLM.

## Journal (one file per phase, append-only)
Folder `journal/`. Files: `phase1_collection_labeling.md`, `phase2_training.md`, `phase3_auditor.md`. Create each file when its phase starts.
After EVERY task (code written, changed, deleted, or a run completed), append one entry. Never edit or delete old entries. If an old entry was wrong, add a new entry that says so.

Entry template:
```
## YYYY-MM-DD HH:MM · <short title>
Task: what was done.
Files: which files changed, and the command to run them.
Result: real numbers from an actual run. If not run yet, write "not run yet".
Why this way: short reason for the choice.
Changed: (only if something changed) what it was before, why it changed, the benefit and any trade-off.
Problems / to improve: what went wrong or could be better.
Next: the next step.
```
Rules:
- Only real results from real runs. Never write a result you did not see.
- Log failures and bugs too, with the fix.
- Keep each entry to about 5-10 lines. No secrets or API keys.
- When a decision changes, also update DECISIONS.md.
- At the end of each phase, add a final "Walkthrough" section to that phase's journal file. It explains, in plain words, the role of each file and what each function does, in the order the code runs.

## Git
- Make a small commit after each finished task. Put the code and its journal entry in the SAME commit.
- Commit messages are short and say what and why, for example "Add COCO schema validation (phase 1)".
- Before committing, check that no `.env`, API key, large weight file or full-size original image is staged.
- After each phase, create a tag such as `phase1-done`.

## Do not
- Do not add SAM or masks unless I ask.
- Do not use LangChain.
- Do not commit API keys, `.env`, model weights over 50 MB, or full-size original images.
- Do not scrape Pexels, Unsplash, Bing, Google or DuckDuckGo images.
