# Phase 3 log (extra questions, not checked)

Run: 2026-12-08 14:30:40. Command: `python llm_auditor.py questions "Did the model improve during training?" "Who made these labels?" "Compare epochs 6 and 18." "What is labelled in image 200737141?" "How big are the ICs usually?" "What camera took these photos?" "What was the validation loss at epoch 50?" "How many crystal oscillator boxes are there?"`. Checked questions passed: not checked.

## Q1. Did the model improve during training?

- Model: groq `openai/gpt-oss-120b` (1.13 s; tokens 1593 in / 95 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `run-summary-main_ap_s42` (run_summary, similarity 0.639, semantic): Training run summary for main_ap_s42 (results/phase2/metrics.jsonl, 28 epochs logged, seed 42). Best validation score (select_ap, the mean validation AP of CAP, RES and CON, used to pick the saved model best.pt): 0.5905 at epoch 18, the last epoch marked is_best. At epoch 18: validation AP IC 0.195, CAP 0.467, RES 0.551, CON 0.754; val loss 0.4712; train loss 0.3707. Epochs that set a new best: 6, 7, 8, 13, 18. Selection rule (run_config.json): early stopping on select_ap, patience 10 epochs, minimum gain 0.01, first 5 epochs ignored as warm-up; the LR scheduler watches train_loss. Training stopped after epoch 28: 10 epochs (the early-stopping patience) passed after the best epoch 18 without a new best, before the 100-epoch limit. Trend over all epochs: train loss went up and down (falling overall) from 0.7278 to 0.3174; validation loss went up and down (rising overall): epoch 1 0.4357, lowest 0.4127 at epoch 19, epoch 28 0.5274; select_ap went up and down (rising overall). The highest select_ap in the warm-up epochs 1-5 was 0.5563 at epoch 3; the selection rule ignores warm-up epochs, so it does not count.
  - [C2] `epoch-main_ap_s42-13` (epoch, similarity 0.634, semantic): Training run main_ap_s42 (seed 42), epoch 13 of 28: learning rate 0.001, train loss 0.3888, val loss 0.5019. Validation AP per class: IC 0.180, CAP 0.363, RES 0.575, CON 0.633; macro AP 0.4375. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.5234; new best epoch: yes. Validation F1 at 0.5: IC 0.154, CAP 0.421, RES 0.267, CON 0.667. Gradient norm 2.62.
  - [C3] `epoch-main_ap_s42-18` (epoch, similarity 0.633, semantic): Training run main_ap_s42 (seed 42), epoch 18 of 28: learning rate 0.001, train loss 0.3707, val loss 0.4712. Validation AP per class: IC 0.195, CAP 0.467, RES 0.551, CON 0.754; macro AP 0.4916. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.5905; new best epoch: yes. Validation F1 at 0.5: IC 0.286, CAP 0.200, RES 0.400, CON 0.692. Gradient norm 2.15.
  - [C4] `overview` (overview, similarity 0.522, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
- Answer:

  > Yes. The validation selection score (select_ap) rose over the run, reaching a new best of 0.5905 at epoch 18 after earlier lower values, and early‑stopping stopped training once that peak was passed [C1].

- Checks: no automatic check (extra question, not in the demo script)

## Q2. Who made these labels?

- Model: groq `openai/gpt-oss-120b` (2.14 s; tokens 1331 in / 65 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `overview` (overview, similarity 0.639, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
  - [C2] `image-159515027` (image, similarity 0.543, semantic): Image 159515027 (file 159515027_calvin_klein_ck_one_speaker_board_with_a.jpg, 1600 x 1320 px, train split) has 3 boxes: connector 2, integrated circuit 1. Smallest box: connector, 124.2 x 41.7 px, 0.245 % of the image. Suspiciously small boxes (area < 0.25 % of the image or short side < 32 px): 1. Mean DINO score 0.36.
  - [C3] `image-152020187` (image, similarity 0.538, semantic): Image 152020187 (file 152020187_printed_circuit_boards_20240831_083728.jpg, 1600 x 1200 px, val split) has 4 boxes: integrated circuit 2, connector 2. Smallest box: connector, 143.5 x 147 px, 1.099 % of the image. Size check passed. Mean DINO score 0.50.
  - [C4] `class-connector` (class, similarity 0.46, semantic): Class connector (annotations.json): 740 boxes (72.8 % of all 1017 boxes) in 146 of 164 images. Typical (median) connector box: median width 151.4 px, median height 156.2 px, median area 1.182 % of the image. Each of these three medians is calculated separately over all 740 connector boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest connector box: 44.8 x 55.6 px (0.130 % of image 9552737); largest: 821.6 x 605.7 px (29.148 % of image 127908635). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
- Answer:

  > The component boxes were generated automatically by the Grounding DINO‑tiny model (version 1.0); they were not hand‑annotated by people. [ C1 ]

- Checks: no automatic check (extra question, not in the demo script)

## Q3. Compare epochs 6 and 18.

- Model: groq `openai/gpt-oss-120b` (2.01 s; tokens 1594 in / 568 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `run-summary-main_ap_s42` (run_summary, similarity 0.65, semantic): Training run summary for main_ap_s42 (results/phase2/metrics.jsonl, 28 epochs logged, seed 42). Best validation score (select_ap, the mean validation AP of CAP, RES and CON, used to pick the saved model best.pt): 0.5905 at epoch 18, the last epoch marked is_best. At epoch 18: validation AP IC 0.195, CAP 0.467, RES 0.551, CON 0.754; val loss 0.4712; train loss 0.3707. Epochs that set a new best: 6, 7, 8, 13, 18. Selection rule (run_config.json): early stopping on select_ap, patience 10 epochs, minimum gain 0.01, first 5 epochs ignored as warm-up; the LR scheduler watches train_loss. Training stopped after epoch 28: 10 epochs (the early-stopping patience) passed after the best epoch 18 without a new best, before the 100-epoch limit. Trend over all epochs: train loss went up and down (falling overall) from 0.7278 to 0.3174; validation loss went up and down (rising overall): epoch 1 0.4357, lowest 0.4127 at epoch 19, epoch 28 0.5274; select_ap went up and down (rising overall). The highest select_ap in the warm-up epochs 1-5 was 0.5563 at epoch 3; the selection rule ignores warm-up epochs, so it does not count.
  - [C2] `epoch-main_ap_s42-18` (epoch, similarity 0.617, named epoch): Training run main_ap_s42 (seed 42), epoch 18 of 28: learning rate 0.001, train loss 0.3707, val loss 0.4712. Validation AP per class: IC 0.195, CAP 0.467, RES 0.551, CON 0.754; macro AP 0.4916. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.5905; new best epoch: yes. Validation F1 at 0.5: IC 0.286, CAP 0.200, RES 0.400, CON 0.692. Gradient norm 2.15.
  - [C3] `epoch-main_ap_s42-6` (epoch, similarity 0.613, named epoch): Training run main_ap_s42 (seed 42), epoch 6 of 28: learning rate 0.001, train loss 0.5164, val loss 0.5330. Validation AP per class: IC 0.203, CAP 0.293, RES 0.415, CON 0.590; macro AP 0.3752. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.4327; new best epoch: yes. Validation F1 at 0.5: IC 0.235, CAP 0.545, RES 0.267, CON 0.455. Gradient norm 4.27.
  - [C4] `overview` (overview, similarity 0.529, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
- Answer:

  > **Epoch 6 vs. Epoch 18**
  > 
  > | Metric | Epoch 6 (C3) | Epoch 18 (C2) |
  > |--------|--------------|---------------|
  > | Learning rate | 0.001 | 0.001 |
  > | Train loss | 0.5164 | 0.3707 |
  > | Validation loss | 0.5330 | 0.4712 |
  > | Validation AP – Integrated Circuit (IC) | 0.203 | 0.195 |
  > | Validation AP – Capacitor (CAP) | 0.293 | 0.467 |
  > | Validation AP – Resistor (RES) | 0.415 | 0.551 |
  > | Validation AP – Connector (CON) | 0.590 | 0.754 |
  > | Macro AP (all classes) | 0.3752 | 0.4916 |
  > | Selection score (select_ap) | 0.4327 | 0.5905 |
  > | Validation F1 @ 0.5 – IC | 0.235 | 0.286 |
  > | Validation F1 @ 0.5 – CAP | 0.545 | 0.200 |
  > | Validation F1 @ 0.5 – RES | 0.267 | 0.400 |
  > | Validation F1 @ 0.5 – CON | 0.455 | 0.692 |
  > | Gradient norm | 4.27 | 2.15 |
  > | New‑best epoch flag | yes | yes |
  > 
  > **Summary**
  > 
  > - Both epochs used the same learning rate (0.001).  
  > - Epoch 18 shows lower train loss (0.3707 → 0.5164) and lower validation loss (0.4712 → 0.5330) than epoch 6, indicating better overall fitting.  
  > - Validation AP improved markedly for capacitor, resistor, and especially connector (CAP 0.293→0.467, RES 0.415→0.551, CON 0.590→0.754), while IC stayed roughly the same.  
  > - Macro AP rose from 0.3752 to 0.4916, and the selection score (select_ap) increased from 0.4327 to 0.5905.  
  > - F1 scores improved for IC, RES, and CON, but dropped for CAP (likely due to threshold effects).  
  > - Gradient norm decreased, suggesting smoother gradients at epoch 18.  
  > 
  > These differences explain why epoch 18 was selected as the best model.  [C2][C3]

- Checks: no automatic check (extra question, not in the demo script)

## Q4. What is labelled in image 200737141?

- Model: groq `openai/gpt-oss-120b` (0.67 s; tokens 1358 in / 61 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `overview` (overview, similarity 0.669, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
  - [C2] `image-200737141` (image, similarity 0.666, named image): Image 200737141 (file 200737141_solum_el016f6w4a_newton_pro_1_6_efr32bg2.jpg, 1507 x 1212 px, train split) has 4 boxes: connector 4. Smallest box: connector, 61 x 61.5 px, 0.205 % of the image. Suspiciously small boxes (area < 0.25 % of the image or short side < 32 px): 3. Mean DINO score 0.24.
  - [C3] `image-16480629` (image, similarity 0.662, semantic): Image 16480629 (file 16480629_nb_1_memext_obj8_pcb_01.jpg, 1366 x 1199 px, test split) has 7 boxes: connector 7. Smallest box: connector, 59.8 x 60.4 px, 0.220 % of the image. Suspiciously small boxes (area < 0.25 % of the image or short side < 32 px): 2. Mean DINO score 0.32.
  - [C4] `class-connector` (class, similarity 0.614, semantic): Class connector (annotations.json): 740 boxes (72.8 % of all 1017 boxes) in 146 of 164 images. Typical (median) connector box: median width 151.4 px, median height 156.2 px, median area 1.182 % of the image. Each of these three medians is calculated separately over all 740 connector boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest connector box: 44.8 x 55.6 px (0.130 % of image 9552737); largest: 821.6 x 605.7 px (29.148 % of image 127908635). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
- Answer:

  > Image 200737141 contains four annotated objects, all of which are labelled as **connector** components[C2].

- Checks: no automatic check (extra question, not in the demo script)

## Q5. How big are the ICs usually?

- Model: groq `openai/gpt-oss-120b` (0.68 s; tokens 1229 in / 106 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `class-integrated circuit` (class, similarity 0.678, semantic): Class integrated circuit (annotations.json): 89 boxes (8.8 % of all 1017 boxes) in 38 of 164 images. Typical (median) integrated circuit box: median width 381.9 px, median height 366.4 px, median area 8.600 % of the image. Each of these three medians is calculated separately over all 89 integrated circuit boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest integrated circuit box: 188 x 192.6 px (2.121 % of image 82751875); largest: 1761.1 x 310.3 px (29.318 % of image 120413455). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
  - [C2] `image-67554235` (image, similarity 0.639, semantic): Image 67554235 (file 67554235_acer_extensa_5220_columbia_launch_board.jpg, 1820 x 1024 px, train split) has 2 boxes: integrated circuit 1, connector 1. Smallest box: connector, 179.3 x 102.2 px, 0.983 % of the image. Size check passed. Mean DINO score 0.59.
  - [C3] `image-96374952` (image, similarity 0.635, semantic): Image 96374952 (file 96374952_s124e006749_sts_124_airlock_battery_char.jpg, 1600 x 1063 px, val split) has 8 boxes: connector 6, integrated circuit 1, resistor 1. Smallest box: connector, 140.5 x 126.4 px, 1.045 % of the image. Size check passed. Mean DINO score 0.26.
  - [C4] `class-capacitor` (class, similarity 0.622, semantic): Class capacitor (annotations.json): 118 boxes (11.6 % of all 1017 boxes) in 65 of 164 images. Typical (median) capacitor box: median width 179.7 px, median height 201.2 px, median area 2.004 % of the image. Each of these three medians is calculated separately over all 118 capacitor boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest capacitor box: 44.4 x 87 px (0.201 % of image 9552737); largest: 862.3 x 843.7 px (29.681 % of image 117469315). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
- Answer:

  > The integrated‑circuit boxes are typically about 382 px wide and 366 px tall, covering roughly 8.6 % of an image on average. (The medians are computed separately for width, height and area, so they do not describe a single real box.) Sizes come from automatic Grounding DINO boxes; box accuracy was not measured. [C1]

- Checks: no automatic check (extra question, not in the demo script)

## Q6. What camera took these photos?

- Model: groq `openai/gpt-oss-120b` (0.79 s; tokens 1319 in / 141 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `image-66068638` (image, similarity 0.546, semantic): Image 66068638 (file 66068638_canon_powershot_s45_power_supply_board_4.jpg, 1821 x 1024 px, train split) has 5 boxes: connector 4, capacitor 1. Smallest box: capacitor, 73.2 x 158.8 px, 0.623 % of the image. Size check passed. Mean DINO score 0.27.
  - [C2] `image-151239979` (image, similarity 0.539, semantic): Image 151239979 (file 151239979_canon_canoscan_8800f_upper_unit_backlit.jpg, 1820 x 1024 px, train split) has 7 boxes: connector 4, integrated circuit 2, capacitor 1. Smallest box: connector, 93.1 x 112.8 px, 0.564 % of the image. Size check passed. Mean DINO score 0.36.
  - [C3] `overview` (overview, similarity 0.504, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
  - [C4] `class-integrated circuit` (class, similarity 0.447, semantic): Class integrated circuit (annotations.json): 89 boxes (8.8 % of all 1017 boxes) in 38 of 164 images. Typical (median) integrated circuit box: median width 381.9 px, median height 366.4 px, median area 8.600 % of the image. Each of these three medians is calculated separately over all 89 integrated circuit boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest integrated circuit box: 188 x 192.6 px (2.121 % of image 82751875); largest: 1761.1 x 310.3 px (29.318 % of image 120413455). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
- Answer:

  > The filenames show that the photos were taken with Canon devices:
  > 
  > - **Canon PowerShot S45** (e.g., file 66068638_canon_powershot_s45_power_supply_board_4.jpg)[C1]  
  > - **Canon CanoScan 8800F** (e.g., file 151239979_canon_canoscan_8800f_upper_unit_backlit.jpg)[C2]

- Checks: no automatic check (extra question, not in the demo script)

## Q7. What was the validation loss at epoch 50?

- Model: groq `openai/gpt-oss-120b` (0.76 s; tokens 1622 in / 64 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `run-summary-main_ap_s42` (run_summary, similarity 0.766, semantic): Training run summary for main_ap_s42 (results/phase2/metrics.jsonl, 28 epochs logged, seed 42). Best validation score (select_ap, the mean validation AP of CAP, RES and CON, used to pick the saved model best.pt): 0.5905 at epoch 18, the last epoch marked is_best. At epoch 18: validation AP IC 0.195, CAP 0.467, RES 0.551, CON 0.754; val loss 0.4712; train loss 0.3707. Epochs that set a new best: 6, 7, 8, 13, 18. Selection rule (run_config.json): early stopping on select_ap, patience 10 epochs, minimum gain 0.01, first 5 epochs ignored as warm-up; the LR scheduler watches train_loss. Training stopped after epoch 28: 10 epochs (the early-stopping patience) passed after the best epoch 18 without a new best, before the 100-epoch limit. Trend over all epochs: train loss went up and down (falling overall) from 0.7278 to 0.3174; validation loss went up and down (rising overall): epoch 1 0.4357, lowest 0.4127 at epoch 19, epoch 28 0.5274; select_ap went up and down (rising overall). The highest select_ap in the warm-up epochs 1-5 was 0.5563 at epoch 3; the selection rule ignores warm-up epochs, so it does not count.
  - [C2] `epoch-main_ap_s42-5` (epoch, similarity 0.757, semantic): Training run main_ap_s42 (seed 42), epoch 5 of 28: learning rate 0.001, train loss 0.5105, val loss 0.5276. Validation AP per class: IC 0.169, CAP 0.247, RES 0.363, CON 0.663; macro AP 0.3604. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.4243; new best epoch: no. Validation F1 at 0.5: IC 0.200, CAP 0.483, RES 0.267, CON 0.615. Gradient norm 4.19. Warm-up epoch: early stopping ignores epochs 1-5.
  - [C3] `epoch-main_ap_s42-3` (epoch, similarity 0.757, semantic): Training run main_ap_s42 (seed 42), epoch 3 of 28: learning rate 0.001, train loss 0.5940, val loss 0.4898. Validation AP per class: IC 0.383, CAP 0.507, RES 0.518, CON 0.644; macro AP 0.5130. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.5563; new best epoch: no. Validation F1 at 0.5: IC 0.286, CAP 0.400, RES 0.250, CON 0.308. Gradient norm 6.15. Warm-up epoch: early stopping ignores epochs 1-5.
  - [C4] `overview` (overview, similarity 0.575, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
- Answer:

  > The dataset and training logs only cover 28 epochs; there is no recorded validation loss for epoch 50. Therefore that information is not available in the provided data.

- Checks: no automatic check (extra question, not in the demo script)

## Q8. How many crystal oscillator boxes are there?

- Model: groq `openai/gpt-oss-120b` (2.04 s; tokens 1318 in / 55 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `image-82658835` (image, similarity 0.679, semantic): Image 82658835 (file 82658835_bulova_870s_series_transistor_radio_pcb.jpg, 1500 x 1300 px, train split) has 10 boxes: connector 6, capacitor 3, resistor 1. Smallest box: connector, 165 x 192.7 px, 1.630 % of the image. Size check passed. Mean DINO score 0.27.
  - [C2] `image-90521684` (image, similarity 0.674, semantic): Image 90521684 (file 90521684_trinitron_platine1a_hg.jpg, 1600 x 1502 px, train split) has 11 boxes: capacitor 5, resistor 4, connector 2. Smallest box: capacitor, 73.3 x 105.5 px, 0.322 % of the image. Size check passed. Mean DINO score 0.27.
  - [C3] `class-integrated circuit` (class, similarity 0.625, semantic): Class integrated circuit (annotations.json): 89 boxes (8.8 % of all 1017 boxes) in 38 of 164 images. Typical (median) integrated circuit box: median width 381.9 px, median height 366.4 px, median area 8.600 % of the image. Each of these three medians is calculated separately over all 89 integrated circuit boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest integrated circuit box: 188 x 192.6 px (2.121 % of image 82751875); largest: 1761.1 x 310.3 px (29.318 % of image 120413455). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
  - [C4] `overview` (overview, similarity 0.609, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
- Answer:

  > The dataset does not include a “crystal oscillator” class, so there are no boxes for that component type in the provided annotations.

- Checks: no automatic check (extra question, not in the demo script)
