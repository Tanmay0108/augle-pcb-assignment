# Evidence kept from runs before the selection rule changed

- `first_run_valloss_s42/`: the first full run (seed 42) with early stopping,
  the LR scheduler and best.pt all watching **val loss**. It stopped at epoch
  11 and picked epoch 1, whose val loss (0.4357) never beat a model that
  answers 0.5 for everything (0.4184).
- `diag_noes_s42/`: 60 epochs without early stopping (val only). Val loss
  never improved after epoch 1; val AP was only slightly above the random
  level (macro 0.41 vs 0.39, mean AP of random orders; first written as
  0.41 vs 0.30 using the share of positives), and
  the scheduler cut the learning rate to its floor by epoch 30.

After these runs (and before any use of the test set) the rule changed:
early stopping and best.pt watch `select_ap` (mean val AP of CAP, RES, CON),
the scheduler watches train loss. See DECISIONS.md, change log 2026-12-08.
These files use metrics.jsonl schema 1 (no `select_ap` field).
