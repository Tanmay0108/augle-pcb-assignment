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

## 2026-12-07 22:02 · Step 2: CNN targets, image cache, draw_boxes (dataset.py)
Task: `load_target_config()` (error if the config is missing), `image_targets()` (IC/CAP/RES presence, CON >= connector_min_boxes, from un-augmented annotations), `PCBDataset(target_cfg=, cache=)` with a `target` per sample, `collate_fn` stacks targets, `draw_boxes()` shared with TensorBoard. Tests: tests/test_targets.py (7). Run: `python -m pytest -q`, `python dataset.py`.
Result: 42 passed (35 old + 7 new): CON 3 boxes -> 0, 4 -> 1; per-split positives equal cnn_targets.json (CON 59/116, 11/24, 14/24; IC/CAP/RES 31/51/32, 4/7/7, 3/7/6); cached = uncached samples. `python dataset.py`: batch targets (8, 4); boxes per image [4, 10, 12, 0, 3, 11, 6, 4], same as before the cache. ruff clean.
Next: train.py minimal end-to-end (model, loss, loop, early stopping, best.pt, metrics.jsonl), then the overfit-8 gate.

## 2026-12-07 21:55 · Step 3a: minimal train.py end-to-end + overfit-8 gate
Task: train.py with PCBNet (stem + 4 residual blocks, 308,852 parameters), hand-written `focal_bce`, `EarlyStopping`, manual loop (train/eval modes, no_grad, zero_grad -> backward -> clip 5.0 -> step), ReduceLROnPlateau (patience 3, abs threshold), best.pt by val loss, metrics.jsonl, logs/train_<run>.log. Tests: tests/test_train.py (13). Run: `python train.py --overfit 8`.
Result: overfit gate PASS: 32/32 labels right, loss 0.00017 (first 0.30334, limit 0.01517), 300 epochs of 1 step, 0.2-0.3 s each. Tests: all passed (see the count in the commit run); parameter counts 308,852 / 297,364; loss = BCE at gamma 0 (with and without pos_weight); early stop at epoch 14 with best 4; best.pt reload identical; every parameter tensor has a finite, non-zero gradient (train mode, batch 16, with and without skips); same seed -> identical first-epoch loss.
Correction: the Step 2 entry says 22:02 and the Step 1 entry 21:50; the commit times were 21:49 and 21:46 (times were guessed, not read from the clock).
Next: metrics.py (F1/AP, baseline, report) and TensorBoard curves + augmented images, then the 1-epoch timing and repro runs.

## 2026-12-07 22:01 · Step 3b + 4: metrics.py, TensorBoard, --evaluate; repro runs; main run started
Task: metrics.py (per-class counts / precision / recall / F1 / AP via scikit-learn, always-yes baseline, seed summary, report JSON + Markdown); train.py: per-epoch val metrics in metrics.jsonl, TensorBoard curves (loss, per-class F1/AP, lr, grad norm; macro under "extra/") and 8 augmented training images with boxes per epoch; `--evaluate` (test once, refuses if eval_report.json exists, checks reloaded best.pt against its logged val loss, publishes to results/phase2/). Tests: tests/test_metrics.py (7) + schema test. Run: `python train.py --epochs 1 --run-name repro_a` (and repro_b), then `python train.py`.
Result: 63 tests passed, ruff clean. Two 1-epoch runs on the full train split: train_loss 0.7278413133961814 in both (val_loss 0.43567416071891785, grad norm 10.482024329049247, identical); first epoch 16.3-17.5 s (includes filling the image cache). Main run (main_s42) started 22:01 in the background.
Correction: in the 21:5x Step 3a entry, the Step 1 commit time is 21:45 (not 21:46) and "all passed" was 55 tests.
Next: Phase 3 installs (chromadb, sentence-transformers, openai; bge-small) and tool functions while main_s42 runs; owner decides on seeds 43-44 from the measured epoch time.

## 2026-12-07 22:13 · Step 5: first full run main_s42 (finished 22:03, before the 23:00 stop): degenerate best epoch
Task: `python train.py` (seed 42, 0.31M model, settings as approved). Files: runs/main_s42/ (git-ignored), logs/train_main_s42.log.
Result: 11 epochs, early stop with best epoch 1 (val loss 0.4357); val loss rose every epoch after 1 (0.45 -> 0.50) while train loss fell (0.73 -> 0.45); LR halved at epochs 6 and 10. Epoch time 18.3 s (first, cache fill), then median 6.1 s; 80 s in total. TensorBoard events 8.3 MB for 11 epochs.
Problem: the epoch-1 model is the near-constant one: with weights = neg/pos the best constant prediction is p = 0.5, whose loss is 0.4184 on val and 0.4347 on train (computed with focal_bce). Best val loss 0.4357 never beat it, and train loss only reached 0.4234, so the network had barely started learning when early stopping fired. Its val F1 at epoch 1 equals the always-yes F1 for IC (0.29) and CON (0.63). Val AP rose above the positive share from epoch 3 (IC 0.38, CAP 0.51, RES 0.52, CON 0.64 vs 0.17 / 0.29 / 0.29 / 0.46), so some ranking signal exists. Test set not touched.
Next: diagnostic 60-epoch run without early stopping (`--no-early-stop`, val only); owner decides how to change the stopping/selection rule. Phase 3: chromadb 1.5.9, sentence-transformers 6.3.0, openai 3.65.0 installed with requirements.txt as constraints (no pinned version changed; not yet pinned); bge-small-en-v1.5 downloaded (384-d).

## 2026-12-07 22:18 · Diagnostic run diag_noes_s42 (60 epochs, no early stopping, val only)
Task: `python train.py --epochs 60 --no-early-stop --run-name diag_noes_s42` to see what happens with more training. Test set not touched.
Result: min val loss still epoch 1 (0.4357); after epoch 1 val loss never below 0.478 (constant model 0.4184). Val macro AP settles at 0.41 (mean of epochs 20-60; one spike 0.513 at epoch 3) vs 0.30 for a random score; per class at epoch 60: IC 0.18 (random 0.17: no signal), CAP 0.37 (0.29), RES 0.51 (0.29), CON 0.56 (0.46). LR halved at epochs 6, 10, ..., 30 and stuck at the 1e-5 floor from epoch 30; train loss only 0.35-0.40.
Problem: val loss (24 images, noisy labels) never improves, so it steers both early stopping and the scheduler wrongly: early stop picks the near-constant epoch-1 model, and the scheduler starves training. Ranking quality (AP) does improve for RES, CON and CAP.
Next: owner decides the stopping / scheduling signal (settled decision: val loss).

## 2026-12-08 09:03 · Selection rule changed: select_ap for early stopping / best.pt, train loss for the scheduler
Task: owner chose option A plus 4 points. train.py: `select_score()` (mean val AP of CAP, RES, CON; IC left out but still logged), `EarlyStopping` with mode "max", min gain 0.01 and a 5-epoch warm-up; ReduceLROnPlateau steps with train loss; metrics.jsonl schema 2 (adds `select_ap`); last.pt saved at the end (overfit gate uses it); runs named main_ap_s<seed>; `--evaluate` checks reloaded best.pt against logged val loss and select_ap. First run + diagnostic copied to results/phase2/extra/ as evidence. DECISIONS.md, plan item 6 and step log updated.
Result: 71 tests passed (new: max mode + warm-up, select score without IC, scheduler halves the LR at the 4th flat epoch); ruff clean. Overfit gate PASS again: 32/32, loss 0.00007 (first 0.30334).
Why this way: val loss never beat a constant 0.5 model; ranking (AP) improves; train loss is steadier than any score on 24 val images. Seed 42 fixed as the main result before training.
Problems: decided after seeing val results (test untouched). Clock shows 2026-12-08 09:0x, past the 02:20 deadline in DECISIONS.md.
Next: train main_ap_s42, show curves, then seeds 43-44.

## 2026-12-08 09:09 · Runs main_ap_s42 (main), main_ap_s43, main_ap_s44 with the new selection rule
Task: `python train.py` (seed 42, declared main result), then `--seed 43` and `--seed 44`. Files: runs/main_ap_s4x/ (git-ignored), logs/train_main_ap_s4x.log. Test set not touched.
Result: s42: 28 epochs, best epoch 18, select_ap 0.591 (val AP CAP 0.47, RES 0.55, CON 0.75, IC 0.19; random 0.29 / 0.29 / 0.46 / 0.17); train loss 0.728 -> 0.317; val loss 0.413 at epoch 19 (first time below the constant 0.418). s43: 16 epochs, best 6, select_ap 0.526 (CAP 0.55, RES 0.50, CON 0.53, IC 0.23). s44: 26 epochs, best 16, select_ap 0.594 (CAP 0.55, RES 0.54, CON 0.70, IC 0.17). In all three runs CAP, RES and CON are above random on val and IC is at random. The scheduler never lowered the LR (train loss kept improving within every 4-epoch window). About 2.7-6 s per epoch.
Problems: val select_ap jumps 0.43-0.59 between epochs (24 images); s43 picked epoch 6, right after the warm-up. A first attempt to run s43 and s44 in parallel started only s43 (shell variable not visible to the second job); s44 was rerun alone.
Next: owner checkpoint on the val curves, then `python train.py --evaluate` (test once).

## 2026-12-08 09:18 · Step 6: test evaluation (once) of main_ap_s42 (+ seeds 43-44 as a range)
Task: `python train.py --evaluate` (owner OK). Files: results/phase2/ (eval_report.md/.json, best.pt, metrics.jsonl, run_config.json; seeds 43-44 metrics and configs in extra/), logs/train_evaluate.log; .gitignore exception for results/phase2/best.pt.
Result (test, 24 images; AP vs random level = share of positives): seed 42: RES 0.42 vs 0.25, CAP 0.35 vs 0.29, CON 0.57 vs 0.58, IC 0.18 vs 0.12. Over seeds 42-44: RES 0.39-0.52 (above random in all), CAP 0.27-0.35, CON 0.54-0.58, IC 0.10-0.18. F1 at 0.5 below the always-yes F1 for every class (seed 42: IC 0.12 vs 0.22, CAP 0.31 vs 0.45, RES 0.37 vs 0.40, CON 0.57 vs 0.74). Only RES is clearly learned on test; CON was above random on val but not on test.
Problem (bug, fixed): the first evaluation reported "reload check MISMATCH" (1.98e-05, 2.63e-06, 2.88e-06). Cause: training averages per-class APs rounded to 4 decimals, the check averaged unrounded APs; reloaded val loss matched exactly (diff 0). The check now uses the training code path; the evaluation was re-run only to fix that line: test and val metrics and baselines identical in both runs (compared by code). First report kept in results/phase2/extra/first_eval_reload_check_bug/.
Next: README Phase 2 section (honest results, rule change, scheduler never fired, no-skip "not measured" unless run), curves PNG, phase2-done tag.

## 2026-12-08 10:04 · Figures and geometry check: augmented_samples.png, curves.png, TensorBoard images
Task: `python train.py --figures` writes results/phase2/curves.png (loss, learning rate, per-class val AP with random level and best epoch; matplotlib) and augmented_samples.png (8 before/after pairs at epoch 18: 2 horizontal flips, 1 vertical, 1 double flip, strong rotations, then most boxes). dataset.py: `random_params()` split out of `random_matrix()` (same draw order), `PCBDataset.aug_params()`, `before_after()`. TensorBoard event file of main_ap_s42 read back; epoch-18 image saved as results/phase2/tensorboard_samples_epoch18.png. requirements.txt re-pinned (126 pins, colorama still the only Windows-only package).
Result: TensorBoard holds 28 augmented-image entries for 28 epochs (steps 1-28, each once), plus 14 scalar series. 8 pairs viewed, 2 enlarged 2x: boxes follow their parts after flips and rotations (e.g. 17784356, flip H + rot -12.3: box moves from the right tab's hole to the left tab's hole); rotated boxes are looser than the parts (corner envelope). Some boxes are on the wrong kind of part (resistors labelled connector), a DINO label error, not geometry. First-epoch loss after the refactor still 0.7278413133961814; 71 tests passed. Chart labels first collided (titles, random-level labels); fixed and re-checked by eye.
Next: README Phase 2 section, Walkthrough, DoD report.

## 2026-12-08 10:14 · README Phase 2, no-skip runs, shuffle test, random-order level
Task: README Phase 2 section (prediction task, architecture with receptive fields vs part sizes, loss, gradients/device, rule change, tracking, figures, results tables, logged output, checks, limits). No-skip runs `python train.py --no-skip --seed 4x` (val only) and a 10,000-shuffle test on seed 42's test scores; `metrics.random_order_ap()` (mean AP of random orders) now gives the dashed random level in curves.png; evidence in results/phase2/extra/noskip_ap_s4x/ and results/phase2/shuffle_test.json.
Result: skips vs no skips, best val select_ap: 0.526-0.594 (mean 0.570) vs 0.538-0.602 (mean 0.562): within noise. Random-order AP on 24 photos is higher than the share of positives (test: RES 0.34 vs 0.25, CAP 0.38 vs 0.29, CON 0.63 vs 0.58, IC 0.23 vs 0.13). Shuffle test (seed 42, test): RES AP 0.42, 21 % of random orders as good; CAP 53 %, IC 50 %, CON 74 %. On test only RES is above the random level in all 3 seeds; CAP, CON, IC are at or below it. 72 tests passed.
Changed: "random level" was the share of positives (too low for 24 photos); now the random-order mean in the figure and README. The owner's suggested sentence "RES is the only class with evidence of learning" was written as "only class above random in all three seeds, but weak evidence (21 %)". eval_report.md keeps its "Always-yes AP" column (= share of positives), explained in the README.
Next: Walkthrough and DoD report, tag phase2-done.

## 2026-12-08 10:15 · Phase 2 Definition-of-done report
Checked against DECISIONS.md "Definition of done", Phase 2 (tags as corrected on 2026-12-07). "Met" only where the output was seen.
dataset.py
- Dataset / DataLoader reads and yields COCO samples; targets from annotations.json, splits.json, configs/cnn_targets.json [PDF + OURS]: **met**. `python dataset.py`: batch images (8, 3, 256, 256), targets (8, 4); tests/test_targets.py: per-split positives equal cnn_targets.json.
train.py
- Runs end-to-end from a clean venv on CPU [OURS]: **not checked** (moved to the final check).
- Manual loop with custom loss, LR scheduler and early stopping, all in use [PDF]: **met**, with one honest note: the scheduler is in the loop but never lowered the learning rate in any run (train loss kept improving).
- Loss falls; early stopping or the epoch limit ends the run; best.pt saved [OURS]: **met**. main_ap_s42: train loss 0.728 -> 0.317, early stop after epoch 28, best epoch 18, results/phase2/best.pt.
- Every parameter gets a finite, non-zero gradient [OURS]: **met** (test, train mode, batch 16, with and without skips).
- metrics.jsonl one line per epoch [OURS]: **met** (28 lines for 28 epochs, schema 2).
- TensorBoard loss and metric curves and augmented sample images each epoch [PDF]: **met**. Event file read back: 28 image entries for 28 epochs (steps 1-28), 14 scalar series; epoch-18 image viewed. Boxes drawn on the samples [OURS]: **met**, 8 before/after pairs viewed (2 enlarged); boxes follow their parts after flips and rotations.
- Same seed, same first-epoch loss [OURS]: **met** (0.7278413133961814 in 4 separate runs, including after the dataset.py refactor).
- Per-class results with counts next to the always-yes baseline [OURS]: **met** (results/phase2/eval_report.md; README tables with the random-order level).
- requirements.txt exact pins, Windows-only packages marked [PDF + OURS]: **met** (126 pins, all `==`, colorama with `sys_platform == "win32"`; `pip install --dry-run -r requirements.txt` exit 0). Final re-pin from a clean venv still to do.
- README explains depth, kernel sizes and skip connections [PDF]: **met** (receptive fields 15/39/87/183 px vs part sizes; skips measured: within noise).
- README explains gradients and device placement, why classification and what the model predicts [OURS]: **met**; states that the GPU path was only tested on CPU.
Outcome, plainly: F1 at 0.5 is below always-yes for every class and seed; on test only RES is above the random level (all 3 seeds, but 21 % of random orders reach seed 42's AP); CAP, CON and IC are not better than random on test.

## Walkthrough: Phase 2 (in the order the code runs)
**Words used below.** *Epoch*: one pass over all 116 training photos. *Batch*: a group of 16 photos processed together. *Logit*: the raw number the network outputs; the *sigmoid* turns it into a probability between 0 and 1. *Loss*: one number saying how wrong the predictions are; training tries to make it smaller. *Gradient*: for every weight, which way and how much to change it to lower the loss; *backpropagation* (`loss.backward()`) computes all gradients. *Optimizer* (AdamW): changes the weights using the gradients. *Learning rate*: the size of that change. *Scheduler*: lowers the learning rate when progress stalls. *Early stopping*: ends training when the chosen score stops improving. *Checkpoint* (best.pt): the saved weights. *Augmentation*: random flips, rotations, scaling and shifts of training photos so the model sees more variety. *Seed*: the start value of the random generator; the same seed gives the same run. *Val / test*: 24 photos each, never trained on; val picks the best epoch, test is used once at the end. *AP*: how well the model sorts photos (1.0 = all photos with the part first). *F1*: quality of the yes/no answers at a 0.5 cut-off.

**1. `python train.py` (train.py `main()`)**
`parse_args()` reads the options; `setup_logging()` prints to the screen and to logs/train_<run>.log; a `TrainConfig` holds every setting (seed, batch size, learning rate ...). Then `fit()` runs the training.

**2. Setting up (`fit()` -> `setup_run()`)**
- `set_seeds()`: fixes all random generators and the CPU thread count, so a run can be repeated exactly.
- `pick_device()`: GPU if there is one, else CPU (only CPU was available here).
- `build_datasets()` (train.py) uses dataset.py: `load_coco()` reads annotations.json; `load_target_config()` reads configs/cnn_targets.json (the "4 or more connectors" rule); `PCBDataset` is created for train (with augmentation) and val (without). Inside it, `image_targets()` turns each photo's box counts into the 4 answers, e.g. IC 2, CAP 2, RES 0, CON 5 boxes -> [1, 1, 0, 1].
- `class_weights()`: rarer classes get a bigger weight in the loss (negatives / positives, e.g. IC 2.74).
- `PCBNet` builds the network: a stem layer and 4 `ResBlock`s, then pooling and a linear layer giving 4 logits. `count_parameters()` counts its 308,852 weights.
- `make_optimizer()` (AdamW; no weight decay on BatchNorm and bias), `make_scheduler()` (ReduceLROnPlateau), `make_loader()` (DataLoader: batches of 16, shuffled on train, last incomplete batch dropped, seeded). `run_config()` writes run_config.json with all settings and versions.

**3. One epoch (`run_epoch()`)**
- `set_epoch()` changes the augmentation for this epoch.
- `train_one_epoch()`: `model.train()`; for each batch the DataLoader calls `PCBDataset.__getitem__()` for 16 photos: `raw_sample()` takes the photo from `resized()` (read and shrunk to 256x256 once, then kept in memory, the *cache*), draws this epoch's augmentation with `random_params()` / `random_matrix()` -> `affine_matrix()`, warps the photo and moves its boxes with `apply_affine()` (geometry.py), then `normalize()`; `collate_fn()` stacks the 16 photos and their targets. Then: `zero_grad()` clears old gradients -> the network predicts -> `focal_bce()` computes the loss -> `loss.backward()` computes the gradients -> `clip_grad_norm_()` caps them at 5.0 -> `optimizer.step()` updates the weights.
- `predict()`: `model.eval()` and `no_grad()` (no learning, dropout off) on the 24 val photos; returns val loss, probabilities and targets.
- `metrics.epoch_summary()` gives val F1 and AP per class (via `class_metrics()`, `confusion_counts()`, `precision_recall_f1()`, `average_precision()`, `macro()`); `select_score()` averages the val AP of CAP, RES and CON into `select_ap`.

**4. After each epoch (still in `fit()`)**
- `EarlyStopping.step()` (with `improved()`): is `select_ap` at least 0.01 better than the best so far? Epochs 1-5 never count. If yes, `save_checkpoint()` writes best.pt with `checkpoint_info()` (settings needed to rebuild the model).
- `scheduler.step(train_loss)`: would halve the learning rate after 4 epochs without train-loss progress (never happened).
- `sample_images()` draws 8 augmented training photos with their boxes (`draw_boxes()`); `Tracker.log_epoch()` writes one line to metrics.jsonl and, with `log_scalars()`, the curves and the images to TensorBoard. `log_progress()` prints the epoch line.
- `should_stop`: after 10 epochs without improvement training ends; last.pt is saved too.

**5. `python train.py --overfit 8`**: `overfit_gate()` trains on 8 photos without augmentation, dropout or weight decay; `report_overfit()` loads last.pt with `load_checkpoint()` and checks that all 32 answers are right and the loss fell below 5 % of its start. Proves the network and loop can learn at all.

**6. `python train.py --evaluate` (once)**: `evaluate()` refuses to run if a report exists. `eval_sets()` builds val and test datasets without augmentation; for each run `evaluate_run()` reloads best.pt, `predict()`s val and test, computes `class_metrics()`, and checks the reloaded model reproduces its logged val loss and select_ap. `targets_of()` + `metrics.always_yes()` give the always-yes baseline, `metrics.seed_summary()` the range over seeds; `metrics.write_report()` (with `markdown_table()`, `fmt()`) writes eval_report.md/.json; `publish()` copies best.pt, metrics.jsonl and run_config.json to results/phase2/. `default_eval_runs()` lists seed 42 first (the main result).

**7. `python train.py --figures`**: `make_figures()` computes the constant-0.5 loss line and `metrics.random_order_ap()` (mean AP of 10,000 random orders), then `metrics.plot_curves()` (with `_loss_panel()`, `_ap_panel()`, `_style()`, `_mark_best()`) draws curves.png; `pairs_grid()` picks samples with `pick_pairs()` (flips, strong rotations), labels them with `caption()` (uses `PCBDataset.aug_params()`) and joins `dataset.before_after()` pairs into augmented_samples.png.

**8. metrics.py on its own**: pure functions on arrays, no network inside, so they are tested without training (tests/test_metrics.py).

**9. Tests (tests/)**: test_train.py (parameter counts, loss vs PyTorch BCE, early stopping and scheduler logic, checkpoint reload, gradients, same seed, metrics.jsonl schema), test_metrics.py (hand-computed F1 / AP, baselines, random-order AP), test_targets.py (targets, CON 3 vs 4 boxes, cache), plus the Phase 1 tests (box transform test, COCO validation).

## 2026-12-08 10:32 · Correction: random level everywhere = mean AP of random orders
Task: owner approved the corrected wording and asked for consistency. DECISIONS.md (Evaluation row + change-log entry), README (rule-change paragraph, val statements), eval_report.md (new "Random-order AP" column; re-rendered from the saved eval_report.json, labels only, no model run, per-run numbers unchanged by code check), metrics.py (`baselines()`; evaluate uses it), step log, results/phase2/extra/README.md, plan note. Run: `python -m pytest -q`.
Result: corrected val random levels IC 0.27, CAP 0.38, RES 0.38, CON 0.52 (were 0.17 / 0.29 / 0.29 / 0.46); test IC 0.23, CAP 0.38, RES 0.34, CON 0.63 (were 0.12 / 0.29 / 0.25 / 0.58). 72 tests passed.
Correction of earlier entries: the diagnostic entry ("val macro AP settles at 0.41 ... vs 0.30"; per class "CAP 0.37 (0.29), RES 0.51 (0.29), CON 0.56 (0.46)") and the selection-rule entries overstated the gaps. Against the corrected level (mean of epochs 20-60): macro 0.41 vs 0.39; RES 0.51 vs 0.38 and CON 0.58 vs 0.52 above, CAP 0.37 vs 0.38 and IC 0.18 vs 0.27 not. The rule change rests mainly on val loss never beating the constant model and on the LR collapse, not on strong AP evidence. The seeds entry ("In all three runs CAP, RES and CON are above random on val") is wrong for CON seed 43 (0.53 vs 0.52, at the level). The test entry's "RES 0.42 vs 0.25 ... CAP 0.35 vs 0.29" used the share; the corrected comparison is RES 0.42 vs 0.34, CAP 0.35 vs 0.38.
Next: Phase 3 plan when the owner asks.

## 2026-12-08 10:42 · README fixes: pins, Linux/macOS setup, Files table, overfit numbers, summary
Task: README: pins line now says 126 exact pins (colorama Windows-only marker; final clean-venv re-pin still to do); Linux/macOS setup with the CPU torch index URL (`pip index versions torch --index-url https://download.pytorch.org/whl/cpu` lists 2.15.0+cpu; not run on Linux/macOS); Files table adds geometry.py, coco_utils.py, auditor_tools.py, tests/; overfit gate line names both runs; 3-line summary on top of the Phase 2 results. logs/train_overfit8.log committed as evidence.
Result: overfit log (final code, 2026-12-08 09:02): 32/32, loss 0.00007 (first 0.30334); the first gate (2026-12-07 21:55, first selection rule) gave 0.00017. No code changed.
Next: docs/handoff_phase3.md.

## 2026-12-08 10:44 · Handoff to Phase 3
Task: docs/handoff_phase3.md (one page): state, Phase 2 outputs, what exists for Phase 3, PDF Phase 3 requirements, settled decisions and unverified points, open items, gotchas, next step. Every fact checked in files or git: tags and remote tags, last commit, `git status`, 72 tests passed, tracked file list, metrics.jsonl keys (schema 2, 28 lines), installed packages, requirements pins, bge-small cache folder, .env key names (values not read), Ollama program present.
Result: marked unverified: Groq model ids, tool calling, limits, OpenRouter model, API keys working, Ollama models, reviewer access, new deadline.
Next: owner runs /clear; then the Phase 3 plan for approval.
