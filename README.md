# Augle A.I. intern assignment: PCB components

Pipeline: scrape PCB images → auto-label with Grounding DINO-tiny (COCO JSON)
→ train a custom PyTorch CNN → Streamlit RAG auditor with tool calling.

> Status: Phase 1 (data collection and labeling) and Phase 2 (CNN training)
> done. Phase 3 (LLM auditor) in progress.

## Environment
- Python **3.12.10** (64-bit, python.org), Windows, CPU only.
  Code uses a GPU if one is available, otherwise the CPU.
- `requirements.txt` has exact pins (`pip freeze` on Windows, 126 packages,
  all `==`). `colorama` is needed only on Windows and carries the marker
  `; sys_platform == "win32"`, so pip skips it elsewhere. A final re-pin
  from a clean venv is still to do.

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

`.env` holds `SCRAPER_CONTACT` (needed by Wikimedia's robot policy) and the
LLM keys for Phase 3. It is never committed.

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
| `llm_auditor.py` | Phase 3: RAG pipeline, tool calling, demo queries (not written yet) |
| `tests/` | pytest tests: box transform test, COCO validation, DINO-to-COCO conversion, targets, loss, training loop, metrics, auditor tools |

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
python -m pytest -q                              # all tests (72 now) incl. the box transform test
```
The raw DINO output is committed in `data/dino_raw/tiny_perclass/`, so
`label` above re-uses it and does not run DINO again.
The `outputs/` folder is not in git: its pages and images (hand-check
pages, overlays, contact sheets, augmented samples) are regenerated with
`overlays` and `overlays --second` (and `sheets`, `python dataset.py`).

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

### Label quality (read this first)
The labels measure **what DINO sees, not the truth**: any model trained on
them learns to agree with DINO. **No class is reliable.**

The 30-image hand-check was prepared with AI assistance (an AI model viewed the overlays and listed the parts), and every row was reviewed by the owner.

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
  **The GPU path was only tested on CPU** (no GPU on this laptop).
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
_To be written._

## Image licences
Every image comes from Wikimedia Commons. URL, author and licence for each
file are listed in `sources.csv`.
