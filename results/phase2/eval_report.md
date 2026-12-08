# Phase 2 evaluation report

Scores measure agreement with DINO's labels, not the truth. Threshold 0.5. The test set was used once. Per-class scores are the headline; IC has only 3 test positives, so its scores are very noisy. Always-yes AP = share of positives; Random-order AP = mean AP of 10,000 random orders, the random level for 24 photos (higher). Re-rendered 2026-12-08 from the saved eval_report.json to add the Random-order AP column (computed from the labels only); no model was run.

## main_ap_s42: test (best epoch 18)

| Class | Positives | TP | FP | FN | TN | Precision | Recall | F1 @0.5 | AP | Always-yes F1 | Always-yes AP | Random-order AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IC | 3 / 24 | 1 | 12 | 2 | 9 | 0.08 | 0.33 | 0.12 | 0.18 | 0.22 | 0.12 | 0.23 |
| CAP | 7 / 24 | 2 | 4 | 5 | 13 | 0.33 | 0.29 | 0.31 | 0.35 | 0.45 | 0.29 | 0.38 |
| RES | 6 / 24 | 3 | 7 | 3 | 11 | 0.30 | 0.50 | 0.37 | 0.42 | 0.40 | 0.25 | 0.34 |
| CON | 14 / 24 | 8 | 6 | 6 | 4 | 0.57 | 0.57 | 0.57 | 0.57 | 0.74 | 0.58 | 0.63 |

Extra (macro, IC weighs 25 %): F1 0.34, AP 0.38.

## main_ap_s42: val (best epoch 18)

| Class | Positives | TP | FP | FN | TN | Precision | Recall | F1 @0.5 | AP | Always-yes F1 | Always-yes AP | Random-order AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IC | 4 / 24 | 3 | 14 | 1 | 6 | 0.18 | 0.75 | 0.29 | 0.19 | 0.29 | 0.17 | 0.27 |
| CAP | 7 / 24 | 1 | 2 | 6 | 15 | 0.33 | 0.14 | 0.20 | 0.47 | 0.45 | 0.29 | 0.38 |
| RES | 7 / 24 | 2 | 1 | 5 | 16 | 0.67 | 0.29 | 0.40 | 0.55 | 0.45 | 0.29 | 0.38 |
| CON | 11 / 24 | 9 | 6 | 2 | 7 | 0.60 | 0.82 | 0.69 | 0.75 | 0.63 | 0.46 | 0.52 |

Extra (macro, IC weighs 25 %): F1 0.39, AP 0.49.

## main_ap_s43: test (best epoch 6)

| Class | Positives | TP | FP | FN | TN | Precision | Recall | F1 @0.5 | AP | Always-yes F1 | Always-yes AP | Random-order AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IC | 3 / 24 | 0 | 7 | 3 | 14 | 0.00 | 0.00 | 0.00 | 0.10 | 0.22 | 0.12 | 0.23 |
| CAP | 7 / 24 | 2 | 7 | 5 | 10 | 0.22 | 0.29 | 0.25 | 0.27 | 0.45 | 0.29 | 0.38 |
| RES | 6 / 24 | 3 | 8 | 3 | 10 | 0.27 | 0.50 | 0.35 | 0.39 | 0.40 | 0.25 | 0.34 |
| CON | 14 / 24 | 10 | 9 | 4 | 1 | 0.53 | 0.71 | 0.61 | 0.58 | 0.74 | 0.58 | 0.63 |

Extra (macro, IC weighs 25 %): F1 0.30, AP 0.33.

## main_ap_s43: val (best epoch 6)

| Class | Positives | TP | FP | FN | TN | Precision | Recall | F1 @0.5 | AP | Always-yes F1 | Always-yes AP | Random-order AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IC | 4 / 24 | 2 | 6 | 2 | 14 | 0.25 | 0.50 | 0.33 | 0.23 | 0.29 | 0.17 | 0.27 |
| CAP | 7 / 24 | 5 | 8 | 2 | 9 | 0.38 | 0.71 | 0.50 | 0.55 | 0.45 | 0.29 | 0.38 |
| RES | 7 / 24 | 4 | 9 | 3 | 8 | 0.31 | 0.57 | 0.40 | 0.50 | 0.45 | 0.29 | 0.38 |
| CON | 11 / 24 | 7 | 10 | 4 | 3 | 0.41 | 0.64 | 0.50 | 0.53 | 0.63 | 0.46 | 0.52 |

Extra (macro, IC weighs 25 %): F1 0.43, AP 0.45.

## main_ap_s44: test (best epoch 16)

| Class | Positives | TP | FP | FN | TN | Precision | Recall | F1 @0.5 | AP | Always-yes F1 | Always-yes AP | Random-order AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IC | 3 / 24 | 0 | 6 | 3 | 15 | 0.00 | 0.00 | 0.00 | 0.15 | 0.22 | 0.12 | 0.23 |
| CAP | 7 / 24 | 0 | 5 | 7 | 12 | 0.00 | 0.00 | 0.00 | 0.30 | 0.45 | 0.29 | 0.38 |
| RES | 6 / 24 | 2 | 3 | 4 | 15 | 0.40 | 0.33 | 0.36 | 0.52 | 0.40 | 0.25 | 0.34 |
| CON | 14 / 24 | 5 | 5 | 9 | 5 | 0.50 | 0.36 | 0.42 | 0.54 | 0.74 | 0.58 | 0.63 |

Extra (macro, IC weighs 25 %): F1 0.20, AP 0.38.

## main_ap_s44: val (best epoch 16)

| Class | Positives | TP | FP | FN | TN | Precision | Recall | F1 @0.5 | AP | Always-yes F1 | Always-yes AP | Random-order AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IC | 4 / 24 | 3 | 14 | 1 | 6 | 0.18 | 0.75 | 0.29 | 0.17 | 0.29 | 0.17 | 0.27 |
| CAP | 7 / 24 | 2 | 0 | 5 | 17 | 1.00 | 0.29 | 0.44 | 0.55 | 0.45 | 0.29 | 0.38 |
| RES | 7 / 24 | 2 | 4 | 5 | 13 | 0.33 | 0.29 | 0.31 | 0.54 | 0.45 | 0.29 | 0.38 |
| CON | 11 / 24 | 4 | 3 | 7 | 10 | 0.57 | 0.36 | 0.44 | 0.70 | 0.63 | 0.46 | 0.52 |

Extra (macro, IC weighs 25 %): F1 0.37, AP 0.49.

## Test over seeds (mean, min-max)

- IC: F1 0.04 (0.00-0.12), AP 0.14 (0.10-0.18)
- CAP: F1 0.19 (0.00-0.31), AP 0.31 (0.27-0.35)
- RES: F1 0.36 (0.35-0.37), AP 0.44 (0.39-0.52)
- CON: F1 0.53 (0.42-0.61), AP 0.56 (0.54-0.58)
