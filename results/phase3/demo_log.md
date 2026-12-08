# Phase 3 demo log (live)

Run: 2026-12-08 13:41:16. Command: `python llm_auditor.py demo --extra "Which images have no boxes?" --extra "What was the val loss at epoch 7?"`. Scripted questions passed: 2 of 4.

## Q1. Are there suspiciously small bounding boxes, and in which images?

- Model: groq `openai/gpt-oss-120b` (2.19 s; tokens 3447 in / 476 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: `find_small_boxes({"max_area_frac":0.0025,"min_side_px":32})` -> `{"rule": "area < 0.2500% of the image or short side < 32.0 px", "total_boxes": 1017, "flagged_boxes": 28, "flagged_images": 17, "flagged_per_class": {"connector": 26, "capacitor": 2}, "images": [{"image_id": 61379325, "file_name": "61379325_cherry_keyboard_g83_6105rlnde_controller.jpg", "flagged_boxes": 4}, {"image_id": 200737141, "file_name": "200737141_solum_el016f6w4a_newton_pro_1_6_efr32bg2.jpg", "flagged_boxes": 3}, {"image_id": 153000956, "file_name": "153000956_aeg_sr_4353_board_2_4297.jp`
- Retrieved chunks:
  - [C1] `image-200737151` (image, similarity 0.731, semantic): Image 200737151 (file 200737151_solum_el016f6w4a_newton_pro_1_6_efr32bg2.jpg, 1326 x 1542 px, train split) has 8 boxes: connector 6, resistor 2. Smallest box: connector, 63 x 81.7 px, 0.252 % of the image. Suspiciously small boxes (area < 0.25 % of the image or short side < 32 px): none. Mean DINO score 0.26.
  - [C2] `image-200737141` (image, similarity 0.73, semantic): Image 200737141 (file 200737141_solum_el016f6w4a_newton_pro_1_6_efr32bg2.jpg, 1507 x 1212 px, train split) has 4 boxes: connector 4. Smallest box: connector, 61 x 61.5 px, 0.205 % of the image. Suspiciously small boxes (area < 0.25 % of the image or short side < 32 px): 3. Mean DINO score 0.24.
  - [C3] `class-integrated circuit` (class, similarity 0.68, semantic): Class integrated circuit (annotations.json): 89 boxes (8.8 % of all 1017 boxes) in 38 of 164 images. Typical (median) integrated circuit box: median width 381.9 px, median height 366.4 px, median area 8.600 % of the image. Each of these three medians is calculated separately over all 89 integrated circuit boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest integrated circuit box: 188 x 192.6 px (2.121 % of image 82751875); largest: 1761.1 x 310.3 px (29.318 % of image 120413455). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
  - [C4] `class-resistor` (class, similarity 0.67, semantic): Class resistor (annotations.json): 70 boxes (6.9 % of all 1017 boxes) in 45 of 164 images. Typical (median) resistor box: median width 350.4 px, median height 278.1 px, median area 4.910 % of the image. Each of these three medians is calculated separately over all 70 resistor boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest resistor box: 116.5 x 96.8 px (0.604 % of image 195521881); largest: 494.2 x 1117.7 px (28.773 % of image 45320843). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
- Answer:

  > Yes. The dataset contains several boxes that are suspiciously small (area < 0.25 % of the image or a short side < 32 px). A total of 28 such boxes appear in 17 images. The images that contain at least one flagged box are:
  > 
  > - 61379325_cherry_keyboard_g83_6105rlnde_controller.jpg  
  > - 200737141_solum_el016f6w4a_newton_pro_1_6_efr32bg2.jpg  
  > - 153000956_aeg_sr_4353_board_2_4297.jpg  
  > - 9552737_dell_dell_charger_pcb.jpg  
  > - 65946815_ati_500nm_fixed_pipeline_mach64_gt_b_3d.jpg  
  > - 134466327_light_dimmer_circuit_pcb.jpg  
  > - 16480629_nb_1_memext_obj8_pcb_01.jpg  
  > - 81747643_audio_analogue_maestro_power_supply_8630.jpg  
  > - 124399403_32_out_board.jpg  
  > - 121430909_4g_systems_xs_stick_w21v_case_opened_059.jpg  
  > - 87834681_circuit_board_closeup_6901771187.jpg  
  > - 43181865_bt_hume_hub_3_0_type_a_circuit_board.jpg  
  > - 134631580_hp_deskjet_d1560_motherboard_fr.jpg  
  > - 159515027_calvin_klein_ck_one_speaker_board_with_a.jpg  
  > - 30484400_dragon32_soundextensionmodule_pcb_top.jpg  
  > - 126113418_arduino_superheterodyne_receiver_5155751.jpg  
  > - 44834091_barcode_scanner_casio_dt_800m70e_electro.jpg  
  > 
  > [tool: find_small_boxes]

- Checks: tool: expected find_small_boxes, called ['find_small_boxes'] -> ok; flagged boxes 28 -> found; flagged images 17 -> found; images named 17 of 17, not in tool result: [5155751, 6901771187] => FAIL

## Q2. Is the dataset class-imbalanced?

- Model: groq `openai/gpt-oss-120b` (0.74 s; tokens 1304 in / 95 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `overview` (overview, similarity 0.621, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
  - [C2] `epoch-main_ap_s42-18` (epoch, similarity 0.613, semantic): Training run main_ap_s42 (seed 42), epoch 18 of 28: learning rate 0.001, train loss 0.3707, val loss 0.4712. Validation AP per class: IC 0.195, CAP 0.467, RES 0.551, CON 0.754; macro AP 0.4916. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.5905; new best epoch: yes. Validation F1 at 0.5: IC 0.286, CAP 0.200, RES 0.400, CON 0.692. Gradient norm 2.15.
  - [C3] `epoch-main_ap_s42-13` (epoch, similarity 0.612, semantic): Training run main_ap_s42 (seed 42), epoch 13 of 28: learning rate 0.001, train loss 0.3888, val loss 0.5019. Validation AP per class: IC 0.180, CAP 0.363, RES 0.575, CON 0.633; macro AP 0.4375. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.5234; new best epoch: yes. Validation F1 at 0.5: IC 0.154, CAP 0.421, RES 0.267, CON 0.667. Gradient norm 2.62.
  - [C4] `run-summary-main_ap_s42` (run_summary, similarity 0.571, semantic): Training run summary for main_ap_s42 (results/phase2/metrics.jsonl, 28 epochs logged, seed 42). Best validation score (select_ap, the mean validation AP of CAP, RES and CON, used to pick the saved model best.pt): 0.5905 at epoch 18, the last epoch marked is_best. At epoch 18: validation AP IC 0.195, CAP 0.467, RES 0.551, CON 0.754; val loss 0.4712; train loss 0.3707. Epochs that set a new best: 6, 7, 8, 13, 18. Selection rule (run_config.json): early stopping on select_ap, patience 10 epochs, minimum gain 0.01, first 5 epochs ignored as warm-up; the LR scheduler watches train_loss. Training ended by early stopping (the training log train_main_ap_s42.log records 'early stop: best epoch 18').
- Answer:

  > Yes. The dataset is heavily class‑imbalanced: it contains 89 integrated‑circuit boxes, 118 capacitors, 70 resistors, but 740 connectors — connectors dominate the other three classes [C1].

- Checks: tool: expected class_distribution, called none -> WRONG; imbalance ratio 10.57 -> MISSING => FAIL

## Q3. What was the best validation score and in which epoch?

- Model: groq `openai/gpt-oss-120b` (0.47 s; tokens 1306 in / 59 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `run-summary-main_ap_s42` (run_summary, similarity 0.801, semantic): Training run summary for main_ap_s42 (results/phase2/metrics.jsonl, 28 epochs logged, seed 42). Best validation score (select_ap, the mean validation AP of CAP, RES and CON, used to pick the saved model best.pt): 0.5905 at epoch 18, the last epoch marked is_best. At epoch 18: validation AP IC 0.195, CAP 0.467, RES 0.551, CON 0.754; val loss 0.4712; train loss 0.3707. Epochs that set a new best: 6, 7, 8, 13, 18. Selection rule (run_config.json): early stopping on select_ap, patience 10 epochs, minimum gain 0.01, first 5 epochs ignored as warm-up; the LR scheduler watches train_loss. Training ended by early stopping (the training log train_main_ap_s42.log records 'early stop: best epoch 18').
  - [C2] `epoch-main_ap_s42-18` (epoch, similarity 0.763, semantic): Training run main_ap_s42 (seed 42), epoch 18 of 28: learning rate 0.001, train loss 0.3707, val loss 0.4712. Validation AP per class: IC 0.195, CAP 0.467, RES 0.551, CON 0.754; macro AP 0.4916. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.5905; new best epoch: yes. Validation F1 at 0.5: IC 0.286, CAP 0.200, RES 0.400, CON 0.692. Gradient norm 2.15.
  - [C3] `epoch-main_ap_s42-6` (epoch, similarity 0.763, semantic): Training run main_ap_s42 (seed 42), epoch 6 of 28: learning rate 0.001, train loss 0.5164, val loss 0.5330. Validation AP per class: IC 0.203, CAP 0.293, RES 0.415, CON 0.590; macro AP 0.3752. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.4327; new best epoch: yes. Validation F1 at 0.5: IC 0.235, CAP 0.545, RES 0.267, CON 0.455. Gradient norm 4.27.
  - [C4] `overview` (overview, similarity 0.54, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
- Answer:

  > The best validation score (select_ap) was **0.5905**, achieved at **epoch 18**[C1].

- Checks: tool: expected no tool, called none -> ok; best validation score (select_ap) 0.5905 -> found; epoch 18 -> found => PASS

## Q4. How big is a typical resistor box?

- Model: groq `openai/gpt-oss-120b` (0.79 s; tokens 1105 in / 83 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `class-resistor` (class, similarity 0.847, semantic): Class resistor (annotations.json): 70 boxes (6.9 % of all 1017 boxes) in 45 of 164 images. Typical (median) resistor box: median width 350.4 px, median height 278.1 px, median area 4.910 % of the image. Each of these three medians is calculated separately over all 70 resistor boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest resistor box: 116.5 x 96.8 px (0.604 % of image 195521881); largest: 494.2 x 1117.7 px (28.773 % of image 45320843). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
  - [C2] `image-147173506` (image, similarity 0.76, semantic): Image 147173506 (file 147173506_electronic_circuit_r_e_s_2022.jpg, 1600 x 1200 px, val split) has 4 boxes: connector 3, resistor 1. Smallest box: resistor, 207.2 x 140.5 px, 1.516 % of the image. Suspiciously small boxes (area < 0.25 % of the image or short side < 32 px): none. Mean DINO score 0.30.
  - [C3] `image-87834681` (image, similarity 0.757, semantic): Image 87834681 (file 87834681_circuit_board_closeup_6901771187.jpg, 1066 x 1600 px, val split) has 18 boxes: connector 17, resistor 1. Smallest box: connector, 130.6 x 29.7 px, 0.227 % of the image. Suspiciously small boxes (area < 0.25 % of the image or short side < 32 px): 1. Mean DINO score 0.27.
  - [C4] `class-integrated circuit` (class, similarity 0.704, semantic): Class integrated circuit (annotations.json): 89 boxes (8.8 % of all 1017 boxes) in 38 of 164 images. Typical (median) integrated circuit box: median width 381.9 px, median height 366.4 px, median area 8.600 % of the image. Each of these three medians is calculated separately over all 89 integrated circuit boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest integrated circuit box: 188 x 192.6 px (2.121 % of image 82751875); largest: 1761.1 x 310.3 px (29.318 % of image 120413455). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
- Answer:

  > A typical resistor box (median size) is about **350 px wide × 278 px high**, covering roughly **4.9 % of the image area**[C1].

- Checks: tool: expected no tool, called none -> ok; median width px 350.375 -> found; median height px 278.125 -> found => PASS

## Q5. Which images have no boxes?

- Model: groq `openai/gpt-oss-120b` (0.78 s; tokens 1062 in / 123 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `image-91650076` (image, similarity 0.735, semantic): Image 91650076 (file 91650076_dsac_flickr_psd.jpg, 1600 x 1150 px, test split) has no boxes: Grounding DINO drew no box on it.
  - [C2] `image-9926648` (image, similarity 0.734, semantic): Image 9926648 (file 9926648_ad58230pcb.jpg, 1600 x 1200 px, train split) has no boxes: Grounding DINO drew no box on it.
  - [C3] `overview` (overview, similarity 0.654, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
  - [C4] `class-integrated circuit` (class, similarity 0.628, semantic): Class integrated circuit (annotations.json): 89 boxes (8.8 % of all 1017 boxes) in 38 of 164 images. Typical (median) integrated circuit box: median width 381.9 px, median height 366.4 px, median area 8.600 % of the image. Each of these three medians is calculated separately over all 89 integrated circuit boxes, so together they do not describe one real box. Sizes are in pixels of the stored images (long side 1,024-2,048 px). Smallest integrated circuit box: 188 x 192.6 px (2.121 % of image 82751875); largest: 1761.1 x 310.3 px (29.318 % of image 120413455). Sizes come from automatic Grounding DINO boxes; box accuracy was not measured.
- Answer:

  > The dataset contains 14 images without any boxes. Their IDs are:
  > 
  > - 9926648  
  > - 22153275  
  > - 22547580  
  > - 40058820  
  > - 49459950  
  > - 58142196  
  > - 67253395  
  > - 82354696  
  > - 91650076  
  > - 115235373  
  > - 137595585  
  > - 162035964  
  > - 163404877  
  > - 178166619  
  > 
  > [ C3 ]

- Checks: no automatic check (extra question, not in the demo script)

## Q6. What was the val loss at epoch 7?

- Model: groq `openai/gpt-oss-120b` (1.04 s; tokens 1318 in / 39 out)
- Attempt: groq `openai/gpt-oss-120b` -> ok
- Tool call: none
- Retrieved chunks:
  - [C1] `run-summary-main_ap_s42` (run_summary, similarity 0.679, semantic): Training run summary for main_ap_s42 (results/phase2/metrics.jsonl, 28 epochs logged, seed 42). Best validation score (select_ap, the mean validation AP of CAP, RES and CON, used to pick the saved model best.pt): 0.5905 at epoch 18, the last epoch marked is_best. At epoch 18: validation AP IC 0.195, CAP 0.467, RES 0.551, CON 0.754; val loss 0.4712; train loss 0.3707. Epochs that set a new best: 6, 7, 8, 13, 18. Selection rule (run_config.json): early stopping on select_ap, patience 10 epochs, minimum gain 0.01, first 5 epochs ignored as warm-up; the LR scheduler watches train_loss. Training ended by early stopping (the training log train_main_ap_s42.log records 'early stop: best epoch 18').
  - [C2] `epoch-main_ap_s42-5` (epoch, similarity 0.669, semantic): Training run main_ap_s42 (seed 42), epoch 5 of 28: learning rate 0.001, train loss 0.5105, val loss 0.5276. Validation AP per class: IC 0.169, CAP 0.247, RES 0.363, CON 0.663; macro AP 0.3604. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.4243; new best epoch: no. Validation F1 at 0.5: IC 0.200, CAP 0.483, RES 0.267, CON 0.615. Gradient norm 4.19. Warm-up epoch: early stopping ignores epochs 1-5.
  - [C3] `epoch-main_ap_s42-7` (epoch, similarity 0.66, named epoch): Training run main_ap_s42 (seed 42), epoch 7 of 28: learning rate 0.001, train loss 0.4684, val loss 0.5534. Validation AP per class: IC 0.184, CAP 0.351, RES 0.419, CON 0.579; macro AP 0.3831. Validation selection score (select_ap, mean val AP of CAP, RES, CON) 0.4495; new best epoch: yes. Validation F1 at 0.5: IC 0.300, CAP 0.455, RES 0.545, CON 0.593. Gradient norm 3.24.
  - [C4] `overview` (overview, similarity 0.509, semantic): Dataset overview (annotations.json, COCO format): PCB components, auto-labelled by Grounding DINO-tiny, version 1.0, created 2026-12-07. 164 images, 1017 boxes, 4 classes (class balance, boxes per class): integrated circuit 89, capacitor 118, resistor 70, connector 740. 14 images have no boxes (image ids: 9926648, 22153275, 22547580, 40058820, 49459950, 58142196, 67253395, 82354696, 91650076, 115235373, 137595585, 162035964, 163404877, 178166619). Images per split: train 116, val 24, test 24. Label quality warning: the labels come from Grounding DINO, not from people. A 30-image hand-check at image level (recorded in DECISIONS.md, not in annotations.json) found precision / recall: connector 54 % / 100 %; capacitor 70 % / 35 %; resistor 67 % / 31 %; integrated circuit 33 % / 12 %. Many real parts, above all integrated circuits, resistors and capacitors, have no box.
- Answer:

  > The validation loss at epoch 7 was **0.5534**[C3].

- Checks: no automatic check (extra question, not in the demo script)
