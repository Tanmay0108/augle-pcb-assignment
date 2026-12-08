# Augle A.I. intern assignment: PCB components

Pipeline: scrape PCB images → auto-label with Grounding DINO-tiny (COCO JSON)
→ train a custom PyTorch CNN → Streamlit RAG auditor with tool calling.

## Summary
- **What it does:** 164 PCB photos from Wikimedia Commons, labelled
  automatically by Grounding DINO-tiny (4 classes, 1,017 boxes, strict
  COCO JSON); a small CNN written from scratch (0.31M parameters) predicts
  which parts DINO labelled in a photo; an LLM auditor answers questions
  about the dataset with retrieval (ChromaDB) and two Python tools.
- **Demo:** after "Setup", `python llm_auditor.py ingest`, then
  `python llm_auditor.py demo` (or `streamlit run auditor_app.py`).
- **The labels are weak:** a 30-image hand-check found no reliable class
  (recall IC 12 %, RES 31 %, CAP 35 %; connector precision 54 %).
- **The CNN is weak:** on the 24 test photos, F1 at 0.5 is below the
  always-yes baseline for every class; only RES ranks photos above the
  random level (AP 0.42 vs 0.34), and that is weak evidence.
- **The auditor:** the 4 demo questions pass 4 of 4 (2 tool calls, 2
  answers from retrieved chunks), also with Groq forced to fail (OpenRouter
  answers); of 8 extra questions, one (the camera) is answered wrongly and
  two have smaller flaws (a warning not repeated; two arrows reversed).
- **Reproducibility:** a fresh clone gave identical training metrics and
  the same demo result; the scrape and DINO labelling were not re-run.
- **Code checks:** 139 tests pass; `ruff check .` reports "All checks
  passed!".

**Contents:** [Environment](#environment) · [Setup](#setup) ·
[Files](#files) · [Phase 1: data, labels, OpenCV preprocessing](#phase-1-data-collection-and-labeling) ·
[Phase 2: CNN](#phase-2-training-a-cnn-from-scratch) ·
[Phase 3: LLM auditor](#phase-3-llm-auditor) ·
[Code quality](#code-quality) ·
[Fresh-clone check](#fresh-clone-check-2026-12-08) ·
[Image licences](#image-licences)

> Status: all three phases done. A fresh clone from GitHub, set up with
> the steps below, re-ran the COCO validation, `dataset.py`, the tests,
> the training (identical metrics) and the Phase 3 demo; the scrape, the
> download and the DINO labelling were not re-run (see "Fresh-clone
> check").
>
> The three phases were not run as one end-to-end run: the raw DINO
> detections were made on a Kaggle GPU (on this laptop's CPU, labelling
> takes several hours). Each phase below shows logged output from its own
> real run.

## Environment
- Python **3.12.10** (64-bit, python.org), Windows, CPU only.
  Code uses a GPU if one is available, otherwise the CPU.
- `requirements.txt` has exact pins (`pip freeze` on Windows, 135 packages,
  all `==`). `colorama` is needed only on Windows and carries the marker
  `; sys_platform == "win32"`, so pip skips it elsewhere. Final re-pin on
  2026-12-08 from the fresh clone's clean venv: its `pip freeze` was
  identical to these 135 pins (`pip check` clean).

## Setup
Windows (PowerShell), the setup used for every result in this README:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium        # only needed for the Phase 1 scraper
Copy-Item .env.example .env        # then fill in the values
```

Linux / macOS (not tested; same steps in a POSIX shell):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Linux: install the CPU build of torch first; plain PyPI may download the
# much larger CUDA build. On macOS skip this line (PyPI torch is CPU there).
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
playwright install --with-deps chromium   # Phase 1 scraper only
cp .env.example .env
```
The CPU index has `torch 2.15.0+cpu` (checked); it satisfies the
`torch==2.15.0` pin in requirements.txt.

On Windows, the first `python llm_auditor.py ingest` downloads the
embedding model and Hugging Face may warn that symlinks are not supported
("activate Developer Mode"); this is harmless, the cache just uses a
little more disk.

`.env` holds `SCRAPER_CONTACT` (needed by Wikimedia's robot policy) and the
LLM keys for Phase 3 (`GROQ_API_KEY`, `OPENROUTER_API_KEY`; both free
accounts). It is never committed. Without a key, that provider is skipped
with a message.

## Files
| File | Role |
|---|---|
| `collect_and_annotate.py` | Phase 1: scrape, label with DINO, write and validate COCO JSON |
| `dataset.py` | Phase 1/2: Dataset class and all OpenCV preprocessing |
| `train.py` | Phase 2: CNN, loss, training loop, LR scheduler, early stopping, TensorBoard hooks, test evaluation, figures |
| `metrics.py` | Phase 2 helper: per-class precision / recall / F1 / AP, baselines, report and curves |
| `geometry.py` | Shared helper: box maths (format conversion, IoU, clipping, moving boxes with an affine transform) |
| `coco_utils.py` | Shared helper: 3-layer COCO validation (jsonschema, logic checks, pycocotools) |
| `auditor_tools.py` | Phase 3 helper: plain tool functions over annotations.json (small boxes, class distribution), tested without an LLM |
| `llm_auditor.py` | Phase 3: chunks, embeddings and ChromaDB store, retrieval, tool calling, Groq / OpenRouter chain, demo queries and their checks |
| `auditor_app.py` | Phase 3: Streamlit chat (UI only; everything else comes from `llm_auditor.py`) |
| `tests/` | pytest tests: box transform test, COCO validation, DINO-to-COCO conversion, targets, loss, training loop, metrics, auditor tools, chunks and retrieval, LLM chain (fake models), demo checks |
| `results/phase3/` | Logged demo runs (`demo_log.md`, forced-failure run, extra questions), the answer cache and a retrieval-log sample |

## Phase 1: data collection and labeling

### Result
- **164 PCB photos** from Wikimedia Commons in `data/images/` (69 MB):
  short side at least 1,024 px, long side at most 2,048 px, aspect at most
  2:1, JPEG quality 90, no EXIF, 0 exact or near (dHash) duplicates.
  `sources.csv` has URL, author and licence for every file.
- **`annotations.json`**: strict COCO, 4 classes (integrated circuit,
  capacitor, resistor, connector), 1,017 boxes; DINO scores in
  `annotation_scores.json`. Passes jsonschema, logic checks and the
  pycocotools load.
- **`splits.json`**: 116 / 24 / 24 images (train / val / test), seed 42;
  every uploader is in one split only. The rule (`make_splits()` in
  `dataset.py`):
  1. One group per uploader.
  2. A group above 26 % of the images (`MAX_GROUP_FRAC = 0.26`, i.e. more
     than 42.6 of 164) is regrouped by uploader + Commons category; a group
     still above 26 % would be split by image (not needed).
  3. Whole groups go to the splits: shuffled with seed 42, largest first,
     each into the split furthest below its 70/15/15 target.
  4. An uploader left in two splits has the extra images moved into the
     split holding most of their images (listed under `moved`; 1 image).

  `norm_stats.json`: train-split RGB mean/std.
  `configs/cnn_targets.json`: the Phase 2 connector threshold (>= 4
  boxes = train median), written once and never recomputed.

### How to run (in order)
```powershell
python collect_and_annotate.py scrape            # crawl Commons -> data/candidates.csv
python collect_and_annotate.py download          # -> data/images/, sources.csv
python collect_and_annotate.py sheets            # contact sheets for the visual check
python collect_and_annotate.py delete <ids...>   # remove non-PCB photos (blocked in rejected.csv)
python collect_and_annotate.py download --target 164   # re-run check: "0 downloaded, 164 skipped"
python collect_and_annotate.py label --model tiny --per-class   # Stage B + COCO + validation
python collect_and_annotate.py validate          # 3-layer check, exit code 0
python collect_and_annotate.py overlays          # 10 overlays + hand-check page/CSV
python collect_and_annotate.py overlays --second # 20 more (outputs/overlays_2/)
python collect_and_annotate.py handcheck-report --from-coco
python dataset.py                                # validate, splits, norm stats, one batch
python -m pytest -q                              # all tests (139 now) incl. the box transform test
```
The raw DINO output is committed in `data/dino_raw/tiny_perclass/`, so
`label` above re-uses it and does not run DINO again.
The `outputs/` folder is not in git: its pages and images (hand-check
pages, overlays, contact sheets, augmented samples) are regenerated with
`overlays` and `overlays --second` (and `sheets`, `python dataset.py`).

### Logged output (scrape, download, cleanup, labeling, validation)
Lines from `logs/collect.log` (the last one re-run on 2026-12-08):
```text
2026-12-07 13:16:25 INFO wrote 1099 candidates to candidates.csv
2026-12-07 14:12:30 INFO stored 170/170: 21848966_transformer_soldered.jpg (1920x1080 -> 1820x1024)
2026-12-07 14:20:35 INFO === start: delete 62629560 39485963 21848966 44626699 40550625 99525844 ===
2026-12-07 18:44:54 INFO DINO stage A: 0 to run, 164 cached
2026-12-07 18:44:55 INFO wrote 164 images, 1017 annotations
2026-12-08 14:45:15 INFO === start: validate ===
COCO validation: PASSED (schema, logic, pycocotools)
```
170 photos were stored, 6 were removed in the visual check, and the label
run re-used the 164 cached raw DINO outputs from the Kaggle GPU.

### How the raw DINO output was made (Kaggle GPU)
One prompt per class costs 5 DINO passes per image: about 2-5 hours on
the laptop CPU, 7 minutes on a free Kaggle T4 GPU. The GPU does not change
DINO's output (same boxes on CPU and GPU for a test image), only the time.
1. `python collect_and_annotate.py pack` writes `outputs/kaggle_upload.zip`
   (images, `sources.csv`, gate list, 3 code files; `.env` is never
   included and every file is scanned for `.env` values).
2. Upload it as a private Kaggle dataset; notebook with GPU T4 and
   Internet on; `pip install transformers==5.26.0 jsonschema`; copy the
   dataset to `/kaggle/working/augle` and run there:
   `python collect_and_annotate.py label --model tiny --per-class --stage-a-only`
3. Zip `data/dino_raw/tiny_perclass/`, download it and extract it into the
   same folder here.

### Post-processing (Stage B)
In this order: phrase to class (phrases of dropped classes are removed and
logged); clip to the image and drop empty boxes; score >= 0.20; size
limit (30 % of the image for every class, because DINO boxes the whole
board for every prompt); class-wise NMS; cross-class NMS (IoU >= 0.9, the
higher score wins). Small boxes are never dropped; images with zero boxes
are kept (14 of 164). Thresholds and size limits were tuned on 10 "gate"
images only. "Crystal oscillator" was dropped after the hand-check.

### OpenCV preprocessing and augmentation (`dataset.py`, `geometry.py`)
All image work uses OpenCV, and the boxes are moved with the same matrix
as the pixels.
- **Read:** `cv2.imread`, then BGR to RGB (`read_rgb`).
- **Resize:** straight to 256 x 256 with `cv2.INTER_AREA`
  (`resize_sample`); the aspect ratio is not kept. Boxes are scaled by
  256 / width and 256 / height (`scale_boxes`). Each photo is resized once
  and cached; augmentation runs after the resize.
- **Normalisation:** pixel / 255, minus the mean, divided by the standard
  deviation of the 116 training photos at 256 x 256 (`norm_stats.json`:
  mean R 0.527, G 0.5535, B 0.49765; std 0.31118, 0.27148, 0.28907); the
  result is a (3, 256, 256) float tensor (`normalize`).
- **Augmentation, train split only** (val and test get none). Drawn per
  photo from a generator seeded with (seed, epoch, index), so a run repeats
  exactly (`AugConfig`, `random_params`):

  | Transform | Range |
  |---|---|
  | Horizontal flip | probability 0.5 |
  | Vertical flip | probability 0.5 |
  | Rotation about the centre | uniform -15 to +15 degrees |
  | Scale | uniform 0.9 to 1.1 |
  | Shift | uniform -10 % to +10 % of the image size, x and y separately |

  The parts form one 2 x 3 matrix in this order: flip, then rotate and
  scale, then shift (`affine_matrix`). `cv2.warpAffine` applies it
  (bilinear, black border; `apply_affine`).
- **Boxes:** the 4 corners of each box are moved with the same matrix and
  the new box is their min / max envelope (`affine_boxes`; after a
  rotation it is a little looser than the part). Boxes are clipped to the
  image (`clip_boxes`); a box is dropped with its label when less than
  30 % of its moved area stays inside (`transform_boxes`,
  `MIN_VISIBLE = 0.3`). The CNN targets come from the un-augmented boxes,
  so augmentation never changes a label.
- **Box transform test** (`tests/test_geometry.py`, 15 tests pass):
  synthetic black images with white rectangles go through the same code;
  each moved box must match the bounding box of the white pixels with
  every edge within 1 px, for each transform alone (both flips, rotation
  -15 and +15 degrees, scale 0.9 and 1.1, a shift) and all combined; IoU
  >= 0.98 on one large rectangle; a non-square 400 x 300 resize; clipping
  at the border; and the 30 % rule (40 % visible is kept, 20 % is dropped
  with its label). Real training photos before and after augmentation are
  shown under Phase 2, "Tracking".

### Label quality (read this first)
The labels measure **what DINO sees, not the truth**: any model trained on
them learns to agree with DINO. **No class is reliable.**

The 30-image hand-check was prepared with AI assistance (an AI model viewed the overlays and listed the parts); the owner then reviewed all 30 rows.

It checks, per image, whether each part type is really present (10 random
images plus 20 more, none of them used to tune thresholds). Numbers on the
final 4-class labels:

| Class | DINO said | Really present | Both | Precision | Recall |
|---|---|---|---|---|---|
| connector | 28 | 15 | 15 | 54 % | 100 % |
| capacitor | 10 | 20 | 7 | 70 % | 35 % |
| resistor | 6 | 13 | 4 | 67 % | 31 % |
| integrated circuit | 6 | 17 | 2 | 33 % | 12 % |

- Connector: DINO finds the real connectors, but about half of its
  "connector" calls are wrong (buttons, coils, sub-boards).
- Integrated circuit, capacitor, resistor: most real parts are missed, so
  "absent" in the labels is often wrong.
- "Crystal oscillator" was dropped: right in 2 of 14 calls (14 %).
- When the crystal class was dropped, about 95 boxes came back (crystal
  boxes no longer removed other boxes on the same spot: connector
  675 -> 740, capacitor 94 -> 118). They **may include false alarms**.
- 30 images is a small sample: one image moves a value by 3-10 points.
- Phase 2 target for connectors, "CON >= 4", means **"DINO drew 4 or more
  connector boxes"**, not "4 real connectors".

### Limits
- Boxes only, no masks (the PDF allows boxes and/or masks).
- `dataset.py` resizes straight to 256x256, so the aspect ratio is
  distorted; rotation (up to 15 degrees) makes boxes a little loose
  (corner envelope).
- One uploader has 43 of 164 photos (26.2 %). The agreed group limit was
  "about 25 %"; the code uses 26 % so that their 42 photos from one
  category (25.6 %) stay in one group instead of being spread photo by
  photo over train, val and test. Their 43rd photo is from another
  category, so it formed its own 1-image group, was placed in val and was
  moved to train by step 4. All 43 are in train (DECISIONS.md, "Split
  rule as the code applies it").

## Phase 2: training a CNN from scratch

### What the model predicts, and why classification
For each photo the CNN gives 4 probabilities, one per question:

| Output | Question | Rule used for the training labels |
|---|---|---|
| IC | Would DINO draw an integrated-circuit box here? | at least 1 IC box in annotations.json |
| CAP | ... a capacitor box? | at least 1 capacitor box |
| RES | ... a resistor box? | at least 1 resistor box |
| CON | Would DINO draw **4 or more** connector boxes? | at least 4 connector boxes (4 = train median, `configs/cnn_targets.json`) |

So the model learns to **agree with DINO**, not the truth. Classification
instead of box prediction: DINO's labels miss most real parts (hand-check
recall IC 12 %, RES 31 %, CAP 35 %), so a box model would learn to miss
them too, and 116 training photos are few for a detector trained from
scratch. The Dataset still reads and yields the full COCO boxes
(`dataset.PCBDataset`); only the CNN head uses the image-level targets,
which are made from the un-augmented annotations so augmentation never
changes a label. Split: 116 / 24 / 24 photos (train / val / test).

### How to run
```powershell
python -m pytest -q              # all tests
python train.py --overfit 8      # sanity gate: memorise 8 photos
python train.py                  # main model, seed 42 -> runs/main_ap_s42/
python train.py --seed 43        # extra seeds (43, 44)
python train.py --no-skip        # ablation without skip connections
python train.py --evaluate       # test set, once -> results/phase2/eval_report.md
python train.py --figures        # results/phase2/curves.png, augmented_samples.png
tensorboard --logdir runs        # curves and augmented images, per epoch
```
On this laptop (CPU only) one epoch takes about 3-6 s (the first about
10-18 s, while the image cache fills); a full run takes 1-2 minutes.

### Architecture: depth, kernel sizes, skip connections
Written from scratch (no pre-built or pretrained network), 308,852
parameters. RF = receptive field, the size of the input patch one output
cell can see.

| Layer | Output (C x H x W) | Parameters | RF |
|---|---|---|---|
| input | 3 x 256 x 256 | 0 | 1 px |
| stem: conv 3x3 stride 2, BatchNorm, ReLU | 16 x 128 x 128 | 464 | 3 px |
| residual block 1 (16 -> 16) | 16 x 64 x 64 | 4,960 | 15 px |
| residual block 2 (16 -> 32) | 32 x 32 x 32 | 14,528 | 39 px |
| residual block 3 (32 -> 64) | 64 x 16 x 16 | 57,728 | 87 px |
| residual block 4 (64 -> 128) | 128 x 8 x 8 | 230,144 | 183 px |
| global average + max pooling, dropout 0.3, linear 256 -> 4 | 4 | 1,028 | whole image |

Each residual block: conv 3x3 stride 2, BatchNorm, ReLU, conv 3x3,
BatchNorm, plus a skip path (1x1 conv stride 2 + BatchNorm, because the
shape changes), added, ReLU.
- **Depth.** Labelled parts at 256x256 have a median short side of 21 px
  (CON) to 60 px (IC); the 10th percentile is 10-32 px and the median long
  side of IC boxes is 101 px. After block 1 the RF is 15 px (the smallest
  parts), after block 3 it is 87 px (a typical IC) and after block 4 it is
  183 px (the largest parts plus surrounding board). A fifth stage would
  add parameters without a part size that needs it.
- **Kernel sizes.** 3x3 everywhere: two 3x3 layers see a 5x5 patch with 18
  instead of 25 weights per channel pair and add one more ReLU. The stem is
  3x3 stride 2 rather than 7x7 + max-pool, so small parts are not blurred
  away in the first layer. 1x1 kernels only in the skip paths.
- **Skip connections.** They let the gradient pass straight through each
  block. Measured with the same rules and seeds 42-44 without skips (val
  only, the test set was not used): best val `select_ap` 0.526-0.594 with
  skips (mean 0.570) and 0.538-0.602 without (mean 0.562). **Within noise:
  this data gives no evidence that skips help or hurt at this depth.**
  They were kept because the architecture was fixed before this ablation
  and removing them did not raise the selection score; keeping them is not
  evidence that they help.
- **Size.** 116 noisy-labelled photos do not need more width: a 1.22M
  version with the same depth and receptive fields was rejected. Against
  overfitting: augmentation (train only), AdamW weight decay 1e-2, dropout
  0.3, BatchNorm, early stopping.

### Loss
Class-weighted focal binary cross-entropy, written by hand
(`train.focal_bce`): positive weight per class = negatives / positives on
the train split (IC 2.74, CAP 1.27, RES 2.63, CON 0.97), focal factor
(1 - p_t)^gamma with gamma = 1 (mild class imbalance, noisy labels).
Unit tests check it equals PyTorch's BCE when gamma = 0 (with and without
weights), a hand-computed value, and finite gradients for logits of +-50.

### Training loop: gradients and device placement
- `model.train()` for training batches; `model.eval()` and
  `torch.no_grad()` for validation and test (BatchNorm uses its stored
  statistics, dropout is off).
- Each batch: `optimizer.zero_grad()` -> forward -> loss ->
  `loss.backward()` -> gradient clipping (norm 5.0, a safety net; the
  pre-clip norm is logged) -> `optimizer.step()`.
- AdamW (lr 1e-3; no weight decay on BatchNorm and bias), batch 16,
  `drop_last` on train (no 4-image batch), at most 100 epochs.
- Device: GPU if available, else CPU; model, batches and loss weights are
  moved to the same device and checkpoints load with `map_location`.
  **train.py's GPU path was never run on a GPU** (no GPU on this
  laptop; only the DINO labeling ran on a GPU, on Kaggle).
- Reproducibility: fixed seeds (Python, NumPy, torch, DataLoader), fixed
  thread count, deterministic algorithms. Two runs with seed 42 give the
  identical first-epoch loss (0.7278413133961814).

### Model selection rule (changed after the first run)
The approved rule was: early stopping, the LR scheduler and best.pt all
watch **val loss**. The first full run stopped at epoch 11 and kept
**epoch 1**, whose val loss (0.4357) never beat a model that answers 0.5
for everything (0.4184); a 60-epoch run without early stopping showed val
loss never improves after epoch 1 and that the scheduler cut the learning
rate to its floor by epoch 30. Val AP in that run was only slightly above
the random level: mean of epochs 20-60, macro 0.41 vs 0.39 (RES 0.51 vs
0.38 and CON 0.58 vs 0.52 above it, CAP 0.37 vs 0.38 and IC 0.18 vs 0.27
not). So the case for the new rule rests mainly on the failure of val
loss, not on strong AP evidence. Evidence:
`results/phase2/extra/first_run_valloss_s42/` and `.../diag_noes_s42/`.

The rule was then changed, **before the test set was used**:
- early stopping and best.pt watch `select_ap`, the mean val AP of CAP,
  RES and CON (higher is better; a gain must be at least 0.01; epochs 1-5
  are ignored). IC is left out because it has 4 val positives and stayed at
  or below the random level in every epoch; it is still trained, logged and
  reported.
  This is a judgment made after seeing val results;
- the LR scheduler (ReduceLROnPlateau, patience 3) watches train loss.
  **The scheduler never lowered the learning rate** in any run, because
  train loss kept improving within every 4-epoch window;
- **seed 42 was fixed as the main result before any test use**; seeds 43
  and 44 are reported only as a range.

The test evaluation ran once. Its reload check first reported a mismatch
caused by a rounding difference in the check itself (the reloaded model
reproduced its val loss exactly); after the fix it was re-run to correct
that line, with identical test numbers (first report kept in
`results/phase2/extra/first_eval_reload_check_bug/`).

### Tracking
- TensorBoard (`runs/<run>/`): loss, learning rate, gradient norm, val F1
  and AP per class every epoch, and 8 augmented training images with their
  boxes every epoch. For the main run the event file holds 28 image entries
  for 28 epochs; `results/phase2/tensorboard_samples_epoch18.png` is the one
  from epoch 18.
- `results/phase2/metrics.jsonl`: one line per epoch (schema 2: losses,
  per-class val F1 / AP, `select_ap`, learning rate, gradient norm,
  `is_best`). Phase 3 reads it.

![Training curves of the main run](results/phase2/curves.png)

`curves.png`: loss, learning rate and val AP per class for the main run;
the dashed line in each AP panel is the mean AP of 10,000 random orders
(the random level for 24 photos), the dotted line the best epoch (18).

![Augmentation check: before and after](results/phase2/augmented_samples.png)

`augmented_samples.png`: 8 training photos before (left, original boxes)
and after (right) the epoch-18 augmentation, including flips and
rotations of more than 12 degrees. The boxes move with their parts.
**Rotated boxes are a bit looser than the part**, because a rotated box is
replaced by the upright box around its 4 corners (corner envelope). Some
boxes sit on the wrong kind of part (for example resistors labelled
connector): that is a DINO label error, not a geometry error. The exact
check is the box transform test (`tests/test_geometry.py`: every box edge
within 1 px after each transform).

### Results
**Summary.** On the 24 test photos, the yes/no answers (F1 at 0.5) are
below the always-yes baseline for every class. Only RES ranks photos
better than random order (all three seeds), and that is weak evidence;
CAP, CON and IC do not. The model learns to agree with DINO, not the truth.

All numbers measure agreement with DINO's labels, not the truth. 24 val
and 24 test photos, so one photo can move a score by 0.1 or more.
**Val scores are flattered**, because the best epoch was picked on val.

**Ranking quality: AP vs the random level.** AP measures how well the
model sorts the photos (1.0 = all photos with the part first). The
random level is the mean AP of 10,000 random orders on the same photos;
"random orders as good" is the share of those random orders that reach
the model's test AP (a shuffle test; with 4 classes tested, one small
value can be luck).

| Class | Val AP (seed 42) | Val random level | Test AP (seed 42) | Test AP, seeds 42-44 | Test random level | Random orders as good (seed 42) | Test positives |
|---|---|---|---|---|---|---|---|
| RES | 0.55 | 0.38 | 0.42 | 0.39-0.52 | 0.34 | 21 % | 6 / 24 |
| CAP | 0.47 | 0.38 | 0.35 | 0.27-0.35 | 0.38 | 53 % | 7 / 24 |
| CON | 0.75 | 0.52 | 0.57 | 0.54-0.58 | 0.63 | 74 % | 14 / 24 |
| IC | 0.19 | 0.27 | 0.18 | 0.10-0.18 | 0.23 | 50 % | 3 / 24 |

**Yes/no answers at threshold 0.5 (test): F1 vs always-yes.**

| Class | TP / FP / FN / TN (seed 42) | Precision | Recall | F1 (seed 42) | F1, seeds 42-44 | Always-yes F1 |
|---|---|---|---|---|---|---|
| RES | 3 / 7 / 3 / 11 | 0.30 | 0.50 | 0.37 | 0.35-0.37 | 0.40 |
| CAP | 2 / 4 / 5 / 13 | 0.33 | 0.29 | 0.31 | 0.00-0.31 | 0.45 |
| CON | 8 / 6 / 6 / 4 | 0.57 | 0.57 | 0.57 | 0.42-0.61 | 0.74 |
| IC | 1 / 12 / 2 / 9 | 0.08 | 0.33 | 0.12 | 0.00-0.12 | 0.22 |

What this shows:
- **F1 at 0.5 is below the always-yes baseline for every class, in every
  seed.**
- **RES is the only class above the random level on test, in all three
  seeds** (0.39-0.52 vs 0.34). Even so, 21 % of random orders reach the
  main model's 0.42, so this is weak evidence, not proof of learning.
- **CAP, CON and IC are not better than random on test** (all three seeds
  at or below the random level). CAP and CON were above random on val,
  which did not carry over to test.
- On val (where the best epoch was picked, so flattered), CAP and RES were
  above the random level in all three seeds, CON in seeds 42 and 44 but at
  the random level in seed 43 (0.53 vs 0.52), and IC below it in all three,
  in line with DINO's IC labels (33 % precision, 12 % recall in the
  hand-check).
- The random level is the mean AP of random orders, not the share of
  positives: on 24 photos random orders score higher (test RES 0.34, not
  0.25). Earlier notes that used the share overstated the gaps.

Full per-run tables: `results/phase2/eval_report.md`; shuffle test:
`results/phase2/shuffle_test.json`.

### Logged output (main run and evaluation)
```text
09:03:55 run main_ap_s42 on cpu
09:04:12 epoch   1  lr 1.00e-03  train 0.7278  val 0.4357  select_ap 0.419  grad 10.48  8.8s
09:04:15 epoch   2  lr 1.00e-03  train 0.6524  val 0.4528  select_ap 0.554  grad 7.73  3.2s
...
09:05:06 epoch  18  lr 1.00e-03  train 0.3707  val 0.4712  select_ap 0.591  grad 2.15  2.5s  *best
09:05:10 epoch  19  lr 1.00e-03  train 0.3594  val 0.4127  select_ap 0.582  grad 2.43  2.9s
...
09:05:37 epoch  28  lr 1.00e-03  train 0.3174  val 0.5274  select_ap 0.470  grad 2.14  2.7s
09:05:37 early stop: best epoch 18

09:18:06 main_ap_s42: best epoch 18, reload check ok, test loss 0.5969
09:18:06 main_ap_s43: best epoch 6, reload check ok, test loss 0.6905
09:18:06 main_ap_s44: best epoch 16, reload check ok, test loss 0.5890
```
Full logs: `logs/train_main_ap_s42.log`, `logs/train_evaluate.log`.

### Checks that the code is correct
- Overfit gate: 8 photos memorised, 32 / 32 labels right, loss 0.30 ->
  0.00007 (`python train.py --overfit 8`, final code, 2026-12-08,
  `logs/train_overfit8.log`; the first gate on 2026-12-07, under the first
  selection rule, gave 0.00017).
- Same seed, same first-epoch loss; best.pt reloads with identical outputs;
  every parameter tensor gets a finite, non-zero gradient (train mode,
  batch 16, with and without skips); early-stopping and scheduler logic on
  fake sequences; loss vs PyTorch's BCE; CON target 3 boxes -> 0,
  4 -> 1; metrics on hand-computed cases.

### Limits
- Labels come from DINO; scores measure agreement with DINO.
- 24 val and 24 test photos: every score is noisy; the selection rule was
  chosen after seeing val results.
- The model's yes/no threshold (0.5) is badly placed for most classes
  (low F1); only its ranking was used for selection.
- The scheduler never fired, so it played no part in these runs.

## Phase 3: LLM auditor

A question about the dataset is answered by an LLM that reads retrieved
chunks of the COCO file and the training log, and can call two Python
tools that parse the COCO JSON.

```text
annotations.json + metrics.jsonl --> 198 chunks (short English sentences)
   --> bge-small-en-v1.5 vectors --> ChromaDB (chroma_db/, rebuilt by ingest)
question --> 4 chunks (2 summary + 2 detail) --> Groq openai/gpt-oss-120b
   --> optional tool call (find_small_boxes / class_distribution) --> answer
       citing [C1]-[C4] and [tool: name]
   any failure --> the whole question again on OpenRouter Nemotron
```

### How to run
Needs `GROQ_API_KEY` and `OPENROUTER_API_KEY` in `.env` (free accounts).
```powershell
python llm_auditor.py ingest                    # build chroma_db/ (198 chunks)
python llm_auditor.py retrieve "<question>"     # the 4 chunks only, no LLM
python llm_auditor.py ask "<question>"          # chunks + tools + answer
python llm_auditor.py demo                      # the 4 demo questions, checked and logged
python llm_auditor.py demo --force-fail groq    # the same with Groq made to fail
python llm_auditor.py ask "<q>" --force-fail groq --force-fail openrouter   # no-AI fallback
python llm_auditor.py demo --cached             # replay the saved answers (marked as cached)
python llm_auditor.py questions "<q1>" "<q2>"   # extra questions, logged separately, not checked
streamlit run auditor_app.py                    # chat in the browser (http://localhost:8501)
```
`ask`, `demo` and `questions` build the store first if it is missing.
Every retrieval is appended to `logs/retrieval.log` (git-ignored; a sample
is in `results/phase3/retrieval_log_sample.log`): time, question, and per
chunk its rank, id, type, similarity and full text.

### What is embedded
Chunks are sentences written from the data, not raw JSON slices: a slice
cuts objects in half, and numbers inside JSON match questions badly.

| Chunk | Count | Built from | What it says |
|---|---|---|---|
| overview | 1 | annotations.json, splits.json | counts, the 4 classes, the 14 image ids without boxes, the label quality warning (DINO labels; hand-check precision / recall) |
| class | 4 | annotations.json | boxes, images, share of all boxes, median width / height / area % (each calculated separately), smallest and largest box, "box accuracy was not measured" |
| image | 164 | annotations.json, splits.json, scores | size, split, boxes per class, smallest box, number of suspiciously small boxes (or "Size check passed."), mean DINO score |
| epoch | 28 | metrics.jsonl | lr, losses, per-class val AP and F1, select_ap, new best yes / no; epochs 1-5 say they are warm-up |
| run summary | 1 | metrics.jsonl, run_config.json | best validation score (select_ap) from the last `is_best` line, why training stopped, the whole-run trend |

Embeddings: bge-small-en-v1.5 (local, normalized, query prefix from the
model card), passed to ChromaDB ourselves (cosine distance). `ingest`
stops if a chunk is longer than the model's 512 tokens; the largest is
342. Retrieval takes 2 summary chunks (overview, class, run summary) and
2 detail chunks (image, epoch), so the 164 image chunks cannot push out
the summaries. An image id or "epoch N" named in the question is fetched
directly by id, because similarity search cannot tell numbers apart (for
"val loss at epoch 7" it ranked epoch 11 above epoch 7).

### The two tools
Plain functions in `auditor_tools.py`, tested without an LLM.
- `find_small_boxes`: computes every box's area from its bbox and flags
  boxes whose area is below 0.25 % of the image or whose short side is
  below 32 px (our threshold; the assignment gives none). Returns every
  flagged image with its count and up to 10 boxes.
- `class_distribution(split)`: boxes and images per class, their shares
  and the imbalance ratio (largest / smallest class).

The model sees one JSON schema per tool. A bad value (for example
`split="x"`) goes back to the model as the tool result; an unknown tool
name or unreadable arguments count as a model failure.

### LLM chain
- Main: Groq `openai/gpt-oss-120b` (reasoning effort low, at most 1,000
  answer tokens). Fallback: OpenRouter
  `nvidia/nemotron-3-ultra-550b-a55b:free` (at most 2,500). Both called
  the right tool with the right arguments in a test of 7 free models
  (`docs/llm_model_check.md`). Plain `openai` SDK, no LangChain.
- No SDK retries, 60 s timeout. The whole question restarts on the next
  model on a missing key, 401, 404, 400, 429, 5xx, timeout, connection
  error, an empty answer, an answer cut at the token limit, an unknown
  tool or broken arguments. At most 2 tool rounds, then one call without
  tools forces an answer.
- If every model fails, the question still gets an answer without AI: a
  note that no AI model answered, the 4 retrieved chunks, and, for a
  question about small boxes or class counts / imbalance (found by
  keywords), that tool's result written out as sentences. Such an answer
  never passes the demo checks.
- Rules for the model (system prompt in `llm_auditor.py`): call the tool
  for small boxes and class counts / imbalance even if a chunk shows
  counts, otherwise answer from the chunks; use only facts the chunks or
  tools state; cite sources in square brackets; repeat chunk warnings;
  list every flagged image; an unlabelled class is "not labelled", never
  "the boards have none".
- Free limits: Groq 1,000 requests a day and 8,000 tokens a minute (hence
  a fixed 20 s pause between demo questions); OpenRouter free models 50
  requests a day.

### How the demo is checked
The expected answers are worked out from the files at run time, never
typed in: Q1 and Q2 from the tool result the model actually got (its own
split and limits), Q3 from the last `is_best` line of metrics.jsonl, Q4
from the raw resistor bboxes in annotations.json. Checks: the right tool
(or no tool), the numbers with normal rounding, and for Q1 no image that
is not in the tool result. Citations and whether a warning is repeated
are checked by eye. Only a normal run that passes all 4 writes
`results/phase3/demo_log.md` and the answer cache; failed and
forced-failure runs and extra questions get their own files.

### Logged demo output

From `results/phase3/demo_log.md` (live run 2026-12-08 14:37:32, `python llm_auditor.py demo`, 4 of 4 passed; chunk texts and full tool results are in that file):

```text
Q1. Are there suspiciously small bounding boxes, and in which images?
model:  groq openai/gpt-oss-120b (2.44 s, 3745 tokens in / 435 out)
chunks: [C1] image-200737141 0.73; [C2] image-16480629 0.719; [C3] class-integrated circuit 0.68; [C4] class-resistor 0.67
tool:   find_small_boxes({"max_area_frac":0.0025,"min_side_px":32}) -> 28 boxes in 17 images, per class {"connector": 26, "capacitor": 2}
answer:
  Yes. The dataset contains 28 boxes that meet the “suspiciously small” criteria (area < 0.25 % of the image or short side < 32 px) across 17 images. The images with such boxes are:
  
  - 61379325_cherry_keyboard_g83_6105rlnde_controller.jpg  
  - 200737141_solum_el016f6w4a_newton_pro_1_6_efr32bg2.jpg  
  - 153000956_aeg_sr_4353_board_2_4297.jpg  
  - 9552737_dell_dell_charger_pcb.jpg  
  - 65946815_ati_500nm_fixed_pipeline_mach64_gt_b_3d.jpg  
  - 134466327_light_dimmer_circuit_pcb.jpg  
  - 16480629_nb_1_memext_obj8_pcb_01.jpg  
  - 81747643_audio_analogue_maestro_power_supply_8630.jpg  
  - 124399403_32_out_board.jpg  
  - 121430909_4g_systems_xs_stick_w21v_case_opened_059.jpg  
  - 87834681_circuit_board_closeup_6901771187.jpg  
  - 43181865_bt_hume_hub_3_0_type_a_circuit_board.jpg  
  - 134631580_hp_deskjet_d1560_motherboard_fr.jpg  
  - 159515027_calvin_klein_ck_one_speaker_board_with_a.jpg  
  - 30484400_dragon32_soundextensionmodule_pcb_top.jpg  
  - 126113418_arduino_superheterodyne_receiver_5155751.jpg  
  - 44834091_barcode_scanner_casio_dt_800m70e_electro.jpg  
  
  [tool: find_small_boxes]
checks: tool: expected find_small_boxes, called ['find_small_boxes'] -> ok; flagged boxes 28 -> found; flagged images 17 -> found; images named 17 of 17, not in tool result: none => PASS

Q2. Is the dataset class-imbalanced?
model:  groq openai/gpt-oss-120b (1.24 s, 3398 tokens in / 116 out)
chunks: [C1] overview 0.621; [C2] epoch-main_ap_s42-18 0.613; [C3] epoch-main_ap_s42-13 0.612; [C4] run-summary-main_ap_s42 0.589
tool:   class_distribution({"split":"all"}) -> split all, imbalance ratio 10.57
answer:
  Yes. The dataset is heavily class‑imbalanced: connectors make up about 73 % of all boxes, while the other three classes together account for only ~27 % (integrated circuits 8.8 %, capacitors 11.6 %, resistors 6.9 %). The imbalance ratio is 10.57 × [tool: class_distribution].
checks: tool: expected class_distribution, called ['class_distribution'] -> ok; imbalance ratio 10.57 -> found => PASS

Q3. What was the best validation score and in which epoch?
model:  groq openai/gpt-oss-120b (0.88 s, 1597 tokens in / 61 out)
chunks: [C1] run-summary-main_ap_s42 0.796; [C2] epoch-main_ap_s42-18 0.763; [C3] epoch-main_ap_s42-6 0.763; [C4] overview 0.54
tool:   none
answer:
  The best validation score (select_ap = 0.5905) was achieved at epoch 18[C1].
checks: tool: expected no tool, called none -> ok; best validation score (select_ap) 0.5905 -> found; epoch 18 -> found => PASS

Q4. How big is a typical resistor box?
model:  groq openai/gpt-oss-120b (0.8 s, 1226 tokens in / 91 out)
chunks: [C1] class-resistor 0.847; [C2] image-147173506 0.786; [C3] image-83316368 0.762; [C4] class-integrated circuit 0.704
tool:   none
answer:
  A typical resistor box (median values) is about **350 px wide**, **278 px high**, covering roughly **4.9 % of the image area**. Sizes come from automatic Grounding DINO boxes; box accuracy was not measured. [C1]
checks: tool: expected no tool, called none -> ok; median width px 350.375 -> found; median height px 278.125 -> found => PASS
```

### Fallback test (Groq forced to fail)

From `results/phase3/demo_log_force_fail_groq.md` (live run 2026-12-08 14:41:13, `python llm_auditor.py demo --force-fail groq`, 4 of 4 passed). Groq is given a model name that does not exist, so its real API error starts the fallback:

```text
Q1. Are there suspiciously small bounding boxes, and in which images?
  attempt: groq forced-failure/model-does-not-exist -> NotFoundError: Error code: 404 - The model `forced-failure/model-does-not-exist` does not 
  attempt: openrouter nvidia/nemotron-3-ultra-550b-a55b:free -> ok
  answered by: openrouter nvidia/nemotron-3-ultra-550b-a55b:free (63.24 s)
  checks: tool: expected find_small_boxes, called ['find_small_boxes'] -> ok; flagged boxes 28 -> found; flagged images 17 -> found; images named 17 of 17, not in tool result: none => PASS
Q2. Is the dataset class-imbalanced?
  attempt: groq forced-failure/model-does-not-exist -> NotFoundError: Error code: 404 - The model `forced-failure/model-does-not-exist` does not 
  attempt: openrouter nvidia/nemotron-3-ultra-550b-a55b:free -> ok
  answered by: openrouter nvidia/nemotron-3-ultra-550b-a55b:free (16.68 s)
  checks: tool: expected class_distribution, called ['class_distribution'] -> ok; imbalance ratio 10.57 -> found => PASS
Q3. What was the best validation score and in which epoch?
  attempt: groq forced-failure/model-does-not-exist -> NotFoundError: Error code: 404 - The model `forced-failure/model-does-not-exist` does not 
  attempt: openrouter nvidia/nemotron-3-ultra-550b-a55b:free -> ok
  answered by: openrouter nvidia/nemotron-3-ultra-550b-a55b:free (2.54 s)
  checks: tool: expected no tool, called none -> ok; best validation score (select_ap) 0.5905 -> found; epoch 18 -> found => PASS
Q4. How big is a typical resistor box?
  attempt: groq forced-failure/model-does-not-exist -> NotFoundError: Error code: 404 - The model `forced-failure/model-does-not-exist` does not 
  attempt: openrouter nvidia/nemotron-3-ultra-550b-a55b:free -> ok
  answered by: openrouter nvidia/nemotron-3-ultra-550b-a55b:free (9.45 s)
  checks: tool: expected no tool, called none -> ok; median width px 350.375 -> found; median height px 278.125 -> found => PASS
```

### Extra questions (not checked automatically)

Asked with `questions` (live run 2026-12-08 14:30:40; answers, chunks and tool calls in `results/phase3/extra_questions_log.md`; asked before the last code change, which only treats answers cut at the token limit as failures and did not affect these answers). The verdicts are ours, from reading each answer against its chunks:

| Question | Tool | Verdict |
|---|---|---|
| Did the model improve during training? | none | Mostly right: best score 0.5905 at epoch 18 and early stopping after that peak; "rose over the run" leaves out that select_ap went up and down. |
| Who made these labels? | none | Right (Grounding DINO-tiny, not people), but the label quality warning is not repeated. |
| Compare epochs 6 and 18. | none | Values right: both epochs fetched by id and every table value matches the chunks; but two loss arrows in the summary are written in reverse order, and "threshold effects" is a guess not in the chunks. |
| What is labelled in image 200737141? | none | Right: 4 connector boxes. |
| How big are the ICs usually? | none | Right: about 382 x 366 px, 8.6 % of the image; warning repeated. |
| What camera took these photos? | none | **Wrong**: names "Canon PowerShot S45" and "Canon CanoScan 8800F" from file names that name the photographed device (a camera's power-supply board, a scanner unit), not the camera that took the photo. |
| What was the validation loss at epoch 50? | none | Right: only 28 epochs were logged, so not in the data. |
| How many crystal oscillator boxes are there? | none | Right: the dataset has no crystal oscillator class (it does not say the boards have none). No tool call in this run. |

### Streamlit app
`streamlit run auditor_app.py` opens a chat. The sidebar has the 4 demo
questions as buttons, two switches (make Groq fail, so OpenRouter
answers; make OpenRouter fail too, so the no-AI fallback answers) and the
status of both API keys. Each answer shows the model
that answered, its time and tokens, and three expandable panels: the 4
retrieved chunks (rank, id, type, similarity, how it was found, full
text), the tool calls (arguments and full JSON result) and the model
attempts. Each question is answered on its own: earlier questions are not
sent to the model. The embedding model and the store are loaded once per
server, not per question. Questions asked in the app are written to
`logs/retrieval.log` with source `streamlit` (one is in
`results/phase3/retrieval_log_sample.log`).

Checked on 2026-12-08: the server started headless and answered its
health check after 10 s; driven by Streamlit's test runner, the app
answered "How big is a typical capacitor box?" with Groq in 1.09 s, with
no errors and the three panels shown. With both switches on, "How big is
a typical resistor box?" showed the warning "No AI model could answer",
the 4 chunks and both failed attempts, with no error. The Groq-only
switch was not tried in the app; that code path is the logged fallback
test above.

### Limits
- Labels come from Grounding DINO, so the answers describe DINO's boxes,
  not the true parts on the boards.
- Similarity search cannot rank or filter by numbers. "Which image has the
  most boxes?" has no tool and was answered "cannot be identified from the
  available data".
- The model does not always follow its rules: the camera answer above was
  read wrongly from file names, and the label quality warning was not
  repeated for "Who made these labels?" (both open, `docs/issues.md`,
  Issue 6). Answers can also differ between runs: the crystal-oscillator
  question called the tool in one run and not in another (the answer was
  right both times).
- Free tiers can change limits or remove models at any time; the answer
  cache (`demo --cached`) is the safety net for a live demo.

## Code quality
```powershell
ruff check .            # PEP-8 and more: rules E, W, F, I, N, UP, B; line length 79 (pyproject.toml)
ruff format --check .
python -m pytest -q
```
Result on 2026-12-08: "All checks passed!", "41 files already
formatted", "139 passed".

## Fresh-clone check (2026-12-08)
The repository was cloned from GitHub into an empty folder (commit
`a7348b7`) and set up exactly as in "Setup" (new venv, `pip install -r
requirements.txt`, `playwright install chromium`, `.env` from
`.env.example`), with an empty Hugging Face model cache. Results:

| Step | Result |
|---|---|
| `pip install -r requirements.txt`, `pip check` | installed, "No broken requirements found" |
| `python collect_and_annotate.py validate` | "COCO validation: PASSED (schema, logic, pycocotools)", exit code 0 |
| `python dataset.py` | split 116 / 24 / 24, one batch; no tracked file changed (only line endings of norm_stats.json) |
| `python -m pytest -q` | 139 passed (the model cache was still empty: tests need no download) |
| `python train.py --overfit 8` | "OVERFIT GATE PASS: 32/32 labels right, loss 0.00007" |
| `python train.py` | best epoch 18, early stop after epoch 28; all 28 lines of metrics.jsonl identical to `results/phase2/metrics.jsonl` (every value except the epoch time) |
| `python llm_auditor.py ingest` | bge-small downloaded (22 files), 198 chunks, largest 342 tokens |
| `python llm_auditor.py demo` | 4 of 4 passed (Groq), the same input token counts as the committed run |
| `python llm_auditor.py demo --cached` | the saved answers, marked "NOT a live run" |
| `streamlit run auditor_app.py` | health check "ok" after 2.9 s |

Not re-run in the clone: the Phase 1 scrape and download (they fetch the
photos from Wikimedia again) and the DINO labeling (Kaggle GPU); the
test-set evaluation
(`--evaluate` runs only once by design).

## Image licences
Every image comes from Wikimedia Commons. URL, author and licence for each
file are listed in `sources.csv`.
