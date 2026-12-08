# Phase 2 plan: train the CNN (revised after review, waiting for final OK)

First draft 2026-12-07 (after commit `c19b294`). Revised 2026-12-07 21:30
IST with the owner's review: points 1-13, PDF points 14-18 and 4 owner
additions (optional no-skip run, split numbers, Windows-only pins, time
stop). No code is written until the owner approves this version.

- **Scope:** Phase 2 only. Phase 3 stays a draft in `docs/phase2_3_plan.md`
  (superseded for Phase 2 by this file; kept). For Phase 3 the terminal path
  comes first, Streamlit after.
- **Tags:** [PDF] = written in the assignment PDF (read from the local copy
  in `docs/`, which is git-ignored and never pushed). [OURS] = our own
  addition. "Not specified" = the PDF says nothing; the choice is ours.
  Optional items are marked **(optional)** and are the first to be cut.
- **Time stop:** the first full training run (Step 5) must be **finished by
  23:00 IST** (2026-12-07). If it is not, every optional item is dropped
  (extra seeds, no-skip run, tuned-threshold column) and work goes straight
  to evaluation and the README. Deadline for everything: about 02:20 IST.
- **Other times:** none are estimated. Step 4 measures one epoch first.

## 0. Starting point (checked in files today)
- **GitHub (review point 1): done.** Private repo
  `github.com/Tanmay0108/augle-pcb-assignment` (anonymous API lookup: 404,
  so not public); `main` and tag `phase1-done` (`9e7218d`) pushed; the
  assignment PDF is git-ignored and in no commit. Still open: share access
  with the reviewer (the PDF does not say which account; ask Augle). Every
  finished step is pushed; `phase2-done` is pushed at the end.
- 164 images; split 116 / 24 / 24 (train / val / test); seed 42
  (`splits.json`, checked today).
- Targets (DECISIONS.md, "CNN target"): IC, CAP, RES = at least 1 DINO box
  of the class; CON = DINO drew >= 4 connector boxes (`connector_min_boxes`
  in `configs/cnn_targets.json`, never recomputed).
- Positive images per class (train / val / test): IC 31 / 4 / 3,
  CAP 51 / 7 / 7, RES 32 / 7 / 6, CON (>= 4) 59 / 11 / 14.
- Labelled box sizes after the resize to 256x256 (median short side):
  CON 21 px, CAP 28 px, RES 46 px, IC 60 px; median long side of IC boxes
  101 px; 0-4 % of boxes have a short side under 8 px. So the settled
  256x256 input keeps the labelled parts visible.
- Measured on this laptop (CPU, 10 threads): one training step on a batch
  of 16 takes 0.13 s for the 0.31M model (0.27 s for the 1.22M model);
  decoding and resizing the 116 train images takes 1.7 s (no cache). A full
  epoch is not measured yet (Step 4).
- To install (approved): `tensorboard`, `scikit-learn`.

## 1. File layout (review point 4)
The PDF's deliverables table: train.py = "Training loop, custom CNN
architecture, LR scheduler, and W&B / TensorBoard hooks"; the custom loss
and early stopping are part of the training loop (PDF Phase 2, item 03).
The PDF grades "Decoupled functions".

| File | What goes in it | Tag |
|---|---|---|
| `train.py` | CNN (`ResBlock`, `PCBNet`), hand-written loss (`focal_bce`), `EarlyStopping`, train / eval loops, LR scheduler, checkpoint save/load, tracking hooks (TensorBoard + metrics.jsonl), `main()` with the run modes | [PDF] file list |
| `metrics.py` (new, small) | Pure functions: per-class F1 / precision / recall / AP (scikit-learn), TP/FP/FN/TN counts, always-yes baseline, eval report writing (JSON + Markdown). No torch model inside | [OURS] decoupling |
| `dataset.py` | Targets from annotations.json + splits.json + `configs/cnn_targets.json`; target vector in each sample; in-memory image cache; `draw_boxes()` (shared by `save_samples()` and the TensorBoard images) | [PDF] Dataset + OpenCV logic |
| `tests/test_train.py` | Loss vs plain BCE, early-stopping logic, checkpoint reload, gradient check, same-seed loss on 8 images | [OURS] |
| `tests/test_metrics.py` | F1 / AP on tiny hand-computed cases; always-yes baseline formula | [OURS] |
| `tests/test_targets.py` | Targets for known images; CON edge (3 boxes → 0, 4 → 1); cached sample identical to uncached | [OURS] |

`geometry.py` and `coco_utils.py` stay as they are.

## 2. Dataset (dataset.py)
- **Parser** [PDF: "read and yield samples from the COCO JSON format"]:
  unchanged from Phase 1; each sample still yields the COCO boxes and labels
  (resized and, on train, augmented with the boxes).
- **Targets** [OURS]: `load_target_config()` reads
  `configs/cnn_targets.json` and stops with an error if it is missing (never
  recomputed). `image_targets(coco, config)` gives each image a 4-vector
  [IC, CAP, RES, CON]: IC/CAP/RES = 1 if the image has at least 1 box of that
  class; CON = 1 if it has at least `connector_min_boxes` connector boxes.
  Images with no boxes get [0, 0, 0, 0].
- **Targets come from the un-augmented annotations**, computed once per
  image, so augmentation can never change a label.
- **Augmentation only on train** [OURS; standard practice, not in the
  PDF]: `PCBDataset(train=True)` uses the existing flip / rotate (±15°) /
  scale (0.9-1.1) / shift (±10 %); val and test use `train=False` (resize
  only). Unchanged from Phase 1.
- **Keeping labelled objects in the frame** (review point 13: no guard):
  there is no random crop; parts can only leave the frame through shift,
  scale and rotation (a box is dropped when less than 30 % stays visible).
  Measured on the train split (20 epochs of the real random draws, boxes
  only): at least one box dropped in 6.8 % of draws; every box of a present
  IC/CAP/RES class dropped in 0.1 %; a CON-positive image left with fewer
  than 4 visible connector boxes in 0.5 %. That is far below the label noise
  (hand-check precision 33-70 %), so no redraw guard is added. The
  measurement goes in the README.
- **Image cache** [OURS]: decode and resize each image to 256x256 once and
  keep it in memory (116 train images ≈ 23 MB). Augmentation runs after the
  resize, so the output is identical; a test checks this.
- **Batch:** `collate_fn` also stacks the targets into a (B, 4) float
  tensor. DataLoader: `num_workers=0`, seeded generator, shuffle on train
  only, `drop_last=True` on train only (review point 12).

## 3. CNN (train.py) [PDF: "custom CNN architecture — do NOT use a pre-built ResNet or similar off-the-shelf backbone"]
Written from scratch: no torchvision models, no pretrained weights. The PDF
asks to justify "skip connections", so hand-written residual blocks are
allowed (review point 15). **Model size approved: 0.31M parameters.**

**Layer table (widths 16-16-32-64-128).** Every block is: conv 3x3 stride
2 → BN → ReLU → conv 3x3 → BN, plus a skip (1x1 conv stride 2 + BN, because
the shape changes), add, ReLU. RF = receptive field, the size of the input
patch one output cell can see.

| # | Layer | Output (C x H x W) | Params | RF (px) |
|---|---|---|---|---|
| 0 | input | 3 x 256 x 256 | 0 | 1 |
| 1 | stem: conv 3x3 s2 (3→16), BN, ReLU | 16 x 128 x 128 | 464 | 3 |
| 2 | block 1 (16→16) | 16 x 64 x 64 | 4,960 | 15 |
| 3 | block 2 (16→32) | 32 x 32 x 32 | 14,528 | 39 |
| 4 | block 3 (32→64) | 64 x 16 x 16 | 57,728 | 87 |
| 5 | block 4 (64→128) | 128 x 8 x 8 | 230,144 | 183 |
| 6 | global average pool + global max pool, joined | 256 | 0 | whole image |
| 7 | dropout 0.3, linear 256→4 | 4 logits | 1,028 | |
| | **total** | | **308,852** | |

The rejected 1M option (widths 16-32-64-128-256) had the same depth,
kernels and receptive fields: 1,223,956 parameters. Both counts were checked
by building the layers in a scratch script.

**Why these choices** (go into the README [PDF: justify depth, kernel
sizes, skip connections])
- **Depth (stem + 4 blocks, 9 conv layers):** each stage halves the size
  (256 → 8). After block 1 the RF is 15 px, about the smallest labelled
  parts (10th percentile short side 10-32 px); after block 3 it is 87 px,
  about a typical IC (median long side 101 px); after block 4 it is 183 px,
  enough for the largest parts plus some board around them. Another stage
  would add parameters without a part size that needs it.
- **Kernels:** 3x3 everywhere. Two 3x3 layers see a 5x5 patch with 18
  instead of 25 weights per channel pair and add one more ReLU. The stem is
  3x3 stride 2 rather than ResNet's 7x7 + max-pool, so small parts are not
  blurred away in the first layer. 1x1 kernels only in the skip paths, to
  match the channel count.
- **Skips:** residual adds let the gradient pass straight through each
  block, which makes training easier and more stable. With only 4 blocks
  the gain may be small; the optional no-skip run (below) checks it.
- **Head:** average pooling suits "how much of the image shows connectors"
  (the CON count target); max pooling suits "is there at least one IC"
  (presence targets). Joining both costs 512 parameters.

**Overfitting with 116 training images.** The model can memorise 116
images, and the labels are noisy (hand-check precision 33-70 %).
Regularisation: augmentation (train only), AdamW weight decay 1e-2 (not on
BN or bias), dropout 0.3 before the linear layer, BN, early stopping on
validation loss. The smaller width was chosen for the same reason: same
depth, kernels and receptive fields as the 1M option, 4x fewer parameters.

**Seeds and the no-skip run** (owner addition 1, review point 8)
- **Main model, seed 42:** always run (the first full run, Step 5).
- **Main model, seeds 43 and 44 (optional):** run only if the epoch time
  measured in Step 4 allows it and the 23:00 time stop is met. Then all 3
  seeds are reported as mean and min–max (3 values are too few for a
  standard deviation). They measure training randomness only; all use the
  same 24 val images, so val-sampling noise remains, and the README says so.
- **No-skip variant (optional, last):** 1 seed (42), `--no-skip` (the add
  and the 1x1 skip convs removed; 297,364 parameters, 3.7 % fewer;
  everything else identical). Compared with the main seed-42 run on
  validation only (loss curve, per-class AP); never evaluated on test. It
  runs after the test evaluation of the main model, so it cannot influence
  any choice. One seed is weak evidence; the README says so, or says "not
  run" if time ran out.

## 4. Loss: class-weighted focal BCE, written by hand [PDF: "custom loss function"]
- For logit z and label y: log p = logsigmoid(z), log(1-p) = logsigmoid(-z)
  (numerically stable); BCE = -(w_c·y·log p + (1-y)·log(1-p));
  p_t = p if y = 1 else 1-p; loss = mean over batch and classes of
  (1-p_t)^γ · BCE.
- **Class weights from the train split:** w_c = negatives / positives on
  the 116 train images: IC 85/31 = 2.74, CAP 65/51 = 1.27, RES 84/32 = 2.63,
  CON 57/59 = 0.97. Computed by code at start and saved in the run config.
  The weight multiplies the positive term only (the same role as PyTorch's
  `pos_weight`).
- **γ = 1 (approved):** the class imbalance is mild (27-51 % positives) and
  the labels are noisy; a large γ puts more weight on hard examples, and
  many hard examples here are wrong labels.
- **Unit tests** [OURS]: (a) γ = 0, w = 1 equals
  `F.binary_cross_entropy_with_logits`; (b) γ = 0 with weights equals it
  with `pos_weight = w`; (c) one hand-computed value (z = 0, y = 1, γ = 2:
  0.25·ln 2); (d) γ > 0 is never larger than BCE; (e) logits of ±50 give
  finite loss and gradients.

## 5. Training-loop correctness [PDF: "manual PyTorch training loop (no Trainer wrappers)"; graded 30 %: "Correct management of gradients, device placement, and backpropagation"]
This item is what the largest grading criterion checks (review point 14).
- `model.train()` for the training pass; `model.eval()` +
  `torch.no_grad()` for validation and test (BN uses its running stats,
  dropout is off).
- Per batch: `optimizer.zero_grad(set_to_none=True)` → forward → loss →
  `loss.backward()` → `clip_grad_norm_(max_norm=5.0)` → `optimizer.step()`.
  The pre-clip gradient norm is logged; 5.0 is a safety net, not a tuning
  knob.
- `scheduler.step(val_loss)` once per epoch, after validation.
- Device: `cuda` if available, else `cpu` (project rule). Model, batch and
  loss weights moved to the same device; checkpoints loaded with
  `map_location`.
- Batches: 16 images, `drop_last=True` on train → 7 steps per epoch
  (116 = 7 x 16 + 4; reshuffled each epoch, so a different 4 drop each
  time). Epoch loss = sum of per-sample losses / number of samples.
- `dataset.set_epoch(epoch)` each epoch, so augmentations differ per epoch
  but repeat across runs.
- Reproducibility [OURS; evidence for the graded "full reproducibility"]:
  seeds for `random`, NumPy and torch; seeded DataLoader generator; fixed
  `torch.set_num_threads`; `torch.use_deterministic_algorithms(True,
  warn_only=True)`.
- **Gradient check** [OURS; evidence for the graded "gradients ...
  backpropagation"]: a test that, after one backward step, every parameter
  has a finite, non-zero gradient (no detached or dead layer).
- **README section** [OURS]: how gradients are handled (zeroing, clipping,
  logged norm), where tensors live (device), and the backward/step order.

## 6. LR schedule, early stopping, best.pt [PDF: "LR Scheduler, and Early Stopping logic"]

> **Changed 2026-12-08 after the first run (before any test use):** early
> stopping and best.pt now watch `select_ap` (mean val AP of CAP, RES, CON;
> min gain 0.01; epochs 1-5 ignored) and the scheduler watches train loss,
> because val loss never beat a constant 0.5 model. Details: DECISIONS.md,
> change log 2026-12-08. The table below is the original approved version.
| Setting | Value | Reason |
|---|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 1e-2 (not on BN/bias) | Common default values, not tuned (24 val images are too few to tune on) |
| Batch size | 16, `drop_last=True` on train | 7 steps per epoch; no 4-image batch with noisy BN statistics (review point 12) |
| Scheduler | ReduceLROnPlateau on val loss: factor 0.5, **patience 3**, `threshold_mode='abs'`, `threshold=1e-4`, min lr 1e-5 | PyTorch's default is a *relative* threshold (`'rel'`, checked in torch 2.15.0); `'abs'` makes the scheduler and early stopping agree on what "better" means (review point 6) |
| Early stopping | val loss, **patience 10**, min improvement 1e-4 (absolute) | Was "about 6". With 3 / 10 the LR is halved at bad epochs 4 and 8 and the run stops at 10, so the lower LR gets time to help (review point 6) |
| Epoch limit | **100** | Only 7 steps per epoch; early stopping ends the run sooner (review point 7) |
| best.pt | saved when val loss improves: weights, epoch, val loss, run config, class names, CON threshold, norm stats | Lets evaluation rebuild the model without guessing settings [OURS] |

With 24 validation images, val loss is noisy; early stopping reacts to that
noise. `best.pt` keeps the best weights, so the longer patience only costs
CPU time. Reported as a limit, not hidden.

## 7. Tests that prove it works [OURS]
| Check | How | Pass rule |
|---|---|---|
| Overfit 8 images | `python train.py --overfit 8`: first 8 train images, no augmentation, no dropout, no weight decay | All 32 labels right at 0.5 and loss below 5 % of its first value (sanity rule, not a performance target) |
| Same seed, same first-epoch loss [OURS; evidence for "full reproducibility"] | pytest on 8 images (fast); plus two full `--epochs 1` runs | Identical loss values (exact on CPU, same thread count); both numbers in the journal |
| best.pt reloads | pytest: save, load into a fresh model, `torch.equal` on outputs for a fixed input; in evaluation: reloaded best.pt recomputes the logged best val loss | Identical outputs; val loss equal to 1e-6 |
| Early-stopping logic | pytest on a fake loss sequence: 1.0, 0.8, 0.85, 0.79, then 10 worse values | Best epoch 4, stop after epoch 14; a change under 1e-4 does not count as better |
| Gradient check | pytest: one batch, one backward step | Every parameter has a finite, non-zero gradient |
| Loss | item 4 | as listed |
| Metrics | `tests/test_metrics.py` | F1 / AP match hand-computed tiny cases; always-yes F1 = 2p / (1 + p) |
| Targets and cache | `tests/test_targets.py` | Known images give the expected vectors; 3 connector boxes → 0, 4 → 1; cached sample = uncached sample |

Existing tests (35, including the box transform test) must still pass.

## 8. Tracking [PDF: "Track loss/metric curves and log augmented sample images at each epoch checkpoint"]
- **TensorBoard** (`runs/<run>/`), every epoch:
  - Curves [PDF: loss/metric curves]: train loss, val loss, val F1 and AP
    per class; also learning rate, gradient norm and macro F1 / AP (extra).
  - Images [PDF: augmented sample images each epoch]: the same 8 training
    images, augmented for that epoch; boxes drawn on them with
    `draw_boxes()` from dataset.py [OURS].
  - Open with `tensorboard --logdir runs`.
- **Event files are not committed** (review point 10, measured): one
  256x256 sample is 114 KB as PNG on average, so 8 images x 100 epochs ≈
  89 MB per run. Instead `results/phase2/` gets `curves.png` (loss and
  per-class metric curves, drawn from metrics.jsonl) and
  `augmented_samples.png` (one grid) for the README.
- **metrics.jsonl** [OURS; the Phase 3 RAG reads it]: one JSON line per
  epoch, fixed schema (version 1), class keys IC, CAP, RES, CON; macro
  fields are extras:

```json
{"schema": 1, "run": "<name>", "seed": <int>, "epoch": <int, from 1>,
 "lr": <float>, "train_loss": <float>, "val_loss": <float>,
 "val_f1": {"IC": <float>, "CAP": <float>, "RES": <float>, "CON": <float>},
 "val_ap": {"IC": <float>, "CAP": <float>, "RES": <float>, "CON": <float>},
 "val_macro_f1": <float>, "val_macro_ap": <float>, "grad_norm": <float>,
 "is_best": <bool>, "epoch_time_s": <float>}
```

  F1 uses threshold 0.5. A run also writes `run_config.json` (all settings,
  seed, class weights, parameter count, package versions).
- **Console logs** [OURS; feeds the PDF's "end-to-end demo run in the
  README with logged outputs"] (review point 16): the console output of the
  main run and of the evaluation is saved to `logs/` (log files are not
  git-ignored) and quoted in the README.

## 9. Evaluation [OURS; the PDF names no metric]
- **Headline = per-class scores with counts** (review point 9): for each
  class, positives / negatives, TP / FP / FN / TN, precision, recall, F1 at
  0.5 and average precision (AP, threshold-free), next to the always-yes
  baseline. Macro F1 / AP are shown only as an extra, with a warning: IC has
  3 test positives, so one IC image moves macro by about a quarter of its
  swing.
- **Test set used once:** `python train.py --evaluate` runs after every
  choice is fixed (main model = with skips, decided before any run). It
  evaluates the main model's seed-42 run, plus seeds 43-44 if they were run
  (reported as mean and min–max; nothing is chosen on test). It refuses to
  run if `results/phase2/eval_report.json` already exists. Threshold tuning
  and the no-skip comparison use validation only.
- **Always-yes baseline**, recomputed by code (`metrics.py`) on the
  116 / 24 / 24 split. Values from the counts (arithmetic, not a model
  result): F1 = 2p / (1 + p), p = share of positives; a random score has
  AP ≈ p. (Corrected 2026-12-08: on 24 photos random orders score higher
  than p; the random level now used is the mean AP of 10,000 random orders,
  see DECISIONS.md.)

| Class | Val positives | Always-yes F1 (val) | Test positives | Always-yes F1 (test) |
|---|---|---|---|---|
| IC | 4 / 24 | 0.29 | 3 / 24 | 0.22 |
| CAP | 7 / 24 | 0.45 | 7 / 24 | 0.45 |
| RES | 7 / 24 | 0.45 | 6 / 24 | 0.40 |
| CON | 11 / 24 | 0.63 | 14 / 24 | 0.74 |

- **Thresholds:** 0.5 by default. A per-class threshold tuned on val (4 to
  11 positives per class) is shown only as an extra column, marked noisy
  **(optional)**.
- **No numeric targets** (the PDF gives none). With 3-7 test positives per
  class, one image moves F1 by 0.1 or more. All scores measure agreement
  with DINO, not with the truth.
- **Phase 3 link:** the demo question "best validation score and epoch" is
  answered with val loss (the selection criterion) from metrics.jsonl.

## 10. Windows / CPU [OURS]
- `num_workers=0` (Windows); image cache (item 2) keeps loading cheap.
- Step 4 measures one full epoch (train + val) before deciding on the
  extra seeds. No time estimate before that.
- No keep-awake code (review point 5: Windows-only, and the measured parts
  point to seconds per epoch). Instruction instead: laptop plugged in, lid
  open, during the runs.
- Runs go in the background with output to a log file in `logs/`.

## 11. Exact pins in requirements.txt [PDF: "Strict versioning of every dependency (pin exact versions)"] (review point 2, owner addition 3)
- **Step 1:** after installing `tensorboard` and `scikit-learn`, write
  `pip freeze` into requirements.txt (UTF-8). `pip freeze` lists every
  installed package, including dependencies, which matches "every
  dependency". `torch==2.15.0` is written without `+cpu`, so it installs
  from PyPI.
- **Windows-only packages are marked, not left bare.** Checked today in the
  installed package metadata: `colorama` is required only on Windows (by
  pytest, tqdm and typer). It is written as
  `colorama==0.4.6; sys_platform == "win32"`, so pip skips it on Linux/Mac.
  The same metadata check is repeated after installing the new packages;
  any other Windows-only package gets the same marker (or is removed if
  nothing needs it).
- **Final re-pin** from a clean venv at the end of the project stays (Final
  Definition of done).
- **Linux note for the README** (review point 18, not verified here):
  on Linux, `pip` may download the much larger CUDA build of torch; the
  README gives the PyTorch CPU index URL as an option.

## 12. What gets committed [OURS]
- `results/phase2/` (written by `--evaluate`): `run_config.json`,
  `metrics.jsonl` and `best.pt` of the main seed-42 run (about 1.3 MB),
  `eval_report.json` + `eval_report.md`, `curves.png`,
  `augmented_samples.png`.
- `results/phase2/extra/`: `metrics.jsonl` + `run_config.json` of seeds 43
  and 44 and of the no-skip run, if they were run (no extra `best.pt`).
- `logs/`: console logs of the main run and the evaluation.
- `requirements.txt` with exact pins (item 11).
- `.gitignore`: keep `*.pt` and `runs/` ignored, add one exception
  `!results/phase2/best.pt`. TensorBoard event files are never committed.
- Code, tests, README Phase 2 section, journal, step log, DECISIONS.md
  updates. The assignment PDF is never committed.

## 13. Steps, owner checkpoints and time stop [OURS]
0. **Done:** private GitHub repo, `main` + `phase1-done` pushed.
1. Install `tensorboard` + `scikit-learn`; exact pins with Windows-only
   markers (item 11); create `journal/phase2_training.md`; Phase 2 section
   in `docs/step_log.md`.
2. dataset.py: targets, cache, `draw_boxes()`, collate; tests. Run
   `python -m pytest -q` and `python dataset.py`.
3. metrics.py and train.py: model, loss, early stopping, loops, tracking,
   checkpoints; tests (including the gradient check).
4. Sanity runs: `--overfit 8`; two `--epochs 1` runs (same loss); measure
   one epoch. **Checkpoint: owner sees these and decides on seeds 43-44.**
5. **First full run: main model, seed 42, in the background. Time stop:
   finished by 23:00 IST.**
6. (optional) Main model, seeds 43 and 44, if Step 4 and the time stop
   allow.
7. **Checkpoint: owner sees the validation curves.** Then `--evaluate`
   (test once) → `results/phase2/`. **Checkpoint: owner sees the report.**
8. (optional, last) No-skip run, seed 42, validation only.
9. README Phase 2: depth, kernels, skips (with the no-skip result or "not
   run"); gradients / device / backprop section; why classification and
   what the model predicts; per-class results next to the baseline;
   augmentation measurement; console-log excerpt; Linux torch note. DoD
   report, journal walkthrough, DECISIONS.md, tag `phase2-done`, push.

Each step: short journal entry (3-5 lines) and its code in one commit, then
`git push`.

## 14. Definition of done (Phase 2) and where it is covered
| DoD item | Tag | Covered by |
|---|---|---|
| Dataset / DataLoader from scratch reads and yields COCO samples | [PDF] | Item 2 |
| Custom CNN, no pre-built backbone | [PDF] | Item 3 |
| Manual loop with custom loss, LR scheduler and early stopping in use | [PDF] | Items 4-6 |
| TensorBoard loss/metric curves and augmented sample images each epoch | [PDF] | Item 8 |
| Boxes drawn on the logged sample images | [OURS] | Item 8 |
| README justifies depth, kernel sizes and skip connections | [PDF] | Items 3, 13 (Step 9) |
| Loss falls; early stopping or the epoch limit ends the run; best.pt saved | [OURS] | Items 5-6, Steps 4-5 |
| Same seed gives the same first-epoch loss | [OURS; evidence for graded reproducibility] | Item 7, Step 4 |
| Every parameter gets a finite, non-zero gradient | [OURS; evidence for graded backprop] | Items 5, 7 |
| metrics.jsonl gets one line per epoch | [OURS] | Item 8 |
| Per-class results next to the always-yes baseline | [OURS] | Item 9 |
| requirements.txt pinned, Windows-only packages marked | [PDF] pins / [OURS] markers | Item 11 |
| Runs end-to-end from a clean venv on CPU | [OURS] | Final check (deadline revision) |

## 15. Decisions taken in the review (were open questions)
1. Model size: **0.31M** (308,852 parameters) instead of "about 1M".
2. Metrics library: **scikit-learn** (AP, F1).
3. TensorBoard event files: **not committed** (about 89 MB per run); PNGs
   instead.
4. Focal **γ = 1**.
5. Seeds: main model seed 42 always; seeds 43-44 only if the measured epoch
   time and the 23:00 stop allow; no-skip run optional, 1 seed, val only,
   last.

Still open, outside this plan: which GitHub account gets access (ask
Augle).

## 16. Not specified by the PDF (chosen here, can change)
Metrics (per-class F1 at 0.5, AP; macro as extra), epoch limit, batch
size, learning rate, weight decay, dropout, γ, gradient clip value, model
width, seeds, the output folder names, the prediction task itself (review
point 3: the PDF never says what the CNN must predict).

## Risks
- **Classification, not boxes** (review point 3): the data is COCO boxes,
  but the CNN predicts 4 image-level values. The PDF does not say what the
  CNN must predict; a reviewer may expect boxes (DECISIONS.md open question
  2). The README explains why: DINO's image-level recall is only 12-35 % for
  IC / RES / CAP, so a box model would learn DINO's misses, and 116 images
  are few for training a detector from scratch. It also says what the model
  predicts: "DINO would draw at least 1 box of this class" (IC / CAP / RES)
  and "DINO would draw 4 or more connector boxes" (CON). The Dataset still
  yields the full COCO boxes.
- Labels are noisy (DINO), so scores measure agreement with DINO.
- IC has 4 val and 3 test positives: its scores are very noisy.
- The no-skip run may show no clear difference (or not run at all); the
  README then says so instead of claiming skips help.
- Time: the 23:00 stop leaves about 3 h 20 min for Phase 3 and the final
  checks. If it is missed: drop the optional items first (seeds 43-44,
  no-skip run, tuned-threshold column). Never cut a [PDF] item.
