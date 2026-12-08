# Issues log

One section per problem: what we saw, the evidence, possible causes, how
we checked, the fix and the result. Newest at the bottom.

## Issue 1: HTTP 429 during the category crawl (Phase 1, Step 1)

**Seen (2026-12-07 12:54):** `python collect_and_annotate.py scrape`
loaded Category:Printed circuit boards, then got HTTP 429 ("Too Many
Requests") on the first page of the next category
(Category:Circular printed circuit boards). The run stopped as designed
(the plan says: stop on 429). No CSV was written.

**Evidence we have:**
- Log: 12:54:12 first category started, 12:54:29 second category
  started, then the 429 on the main HTML page of that category.
- The 429 came on the page itself (the `page.goto` response), not on an
  API call.
- We did not save the 429 response body or its Retry-After header, so
  the server's reason is unknown.

**Possible causes:**
1. The browser loads every thumbnail on a category page (up to 200
   images from upload.wikimedia.org), plus CSS, fonts and scripts. One
   "page visit" is then hundreds of requests, and Wikimedia's rate
   limiter counts them all.
2. Wikimedia limits automated browsers in general, even with a proper
   User-Agent.
3. A short-lived limit on our IP that clears after a while.

**How we check (polite, a few requests only):**
- Open the same first category page once with every image, font, CSS
  and media request *blocked but counted*. That shows how many requests
  the browser would have sent, without sending them.
- Fetch the page that failed once more and log its status, Retry-After
  and the first part of the body.

**Check result (2026-12-07 13:12, 2 page loads):**

| Page | Status | Time | Extra requests the browser asked for |
|---|---|---|---|
| Printed circuit boards | 200 | 4.0 s | 4 thumbnails, 3 CSS, 2 icons, 1 script |
| Circular printed circuit boards (the one that failed) | 200 | 1.3 s | 10 thumbnails, 3 CSS, 2 icons, 1 script |

- Cause 1 is **not** confirmed: thumbnails load lazily, so a page asks
  for about 10-17 extra requests, not hundreds. (Scripts were blocked in
  the probe; with scripts on there are a few more.)
- The page that failed now answers 200, so the limit was **short-lived**
  (cause 3). Its exact trigger is unknown because the 429 body and
  Retry-After were not saved. Likely: several page loads plus their
  extra requests within about 20 s, shortly after the Step 0 smoke test.

**Fix (what changes in the code and why):**
1. The crawl page loads the HTML only: every other request (images,
   CSS, fonts, scripts, media) is blocked. The links we need are in the
   HTML, so one page visit = one request. Smallest possible load.
2. On a 429 the code logs status, Retry-After and the start of the
   body, waits Retry-After (60 s if absent, at most 300 s) and tries
   once more. A second 429 stops the run. This follows the plan's
   "respect Retry-After, stop on 429" and saves the server's reason.
3. Monitoring logs, to the console and to `logs/collect.log`: every
   page (status, time, files and subcategories found), every API call,
   every download (size, time), every rejection, and progress counts.
   The User-Agent contact is never logged.

**Result (2026-12-07 13:14-13:16 re-run):** fixed. 10 category pages
(0.2-2.5 s each) and 30 API calls in 119 s, no 429. 1,500 files seen
(the `--max-files` cap), 1,099 candidates passed. Full log in
`logs/collect.log`.

## Issue 3: downloads too slow (Phase 1, Step 2)

**Seen (2026-12-07 13:28):** `download` stored 25 images in about 9.5
minutes (about 23 s per image). 170 images would take about 65 minutes,
too long for the 17:00 Phase 1 target.

**Evidence (`logs/collect.log`, first 25 downloads):**
- About 1 in 3 files came at about 0.2 MB/s: 17.1 MB in 89 s, 17.0 MB
  in 95 s, 15.8 MB in 67 s, 9.1 MB in 52 s.
- Others were fast: 18.8 MB in 5.7 s, 9.7 MB in 5.3 s.
- Every file of 8 MB or less took 2-8 s. Almost every slow file was
  over 9 MB.

**Cause:** speed is set per file by Wikimedia's servers (originals not
in their fast cache are served slowly), not by our connection. We
cannot change that, but big files are much more likely to be slow.

**Fix:** `download --max-mb 8` (default 8): only candidates of 8 MB or
less are picked. Larger ones are skipped, not rejected, so they can
still be used later with a higher `--max-mb`. 700 of 1,099 candidates
qualify. The 26 images already stored are kept. Trade-off: very large
originals (often the sharpest photos) are left out; every stored image
still has a short side of at least 1,024 px.

**Result (13:30-13:50):** 144 more images in 1,188 s (about 8 s per
image, was about 23 s). Some files of 5-8 MB still took 30-35 s, but
much less often. 170 images stored in total.

## Issue 4: DINO gate gives few and wrong labels (Phase 1, Step 4)

**Seen (2026-12-07 14:24):** `python collect_and_annotate.py label --gate`
on 10 images: 111 raw boxes, only 6 left after Stage B, 5 of 10 images
with zero boxes. All final boxes checked by eye were wrong:
a capacitor called "crystal oscillator" (43181865), the whole board
called "integrated circuit" and a 1-euro coin called "crystal
oscillator" (74853273), a block of memory chips called "crystal
oscillator" (82918842). Many large, clear chips and connectors had no
box at all.

**Evidence (raw cache, 10 images):**
- Raw scores are low: median 0.20, max 0.49; only 21 of 111 reach the
  0.30 threshold.
- 34 of 111 raw boxes cover more than 60 % of the image (whole board).
  The top-scoring boxes are mostly these.
- Only 13 raw boxes are small parts (< 1 % of the image).
- 30 phrases were dropped as mixed ("capacitor connector",
  "capacitor resistor", ...): DINO joins neighbouring class words.
- The phrase "circuit" alone is mapped to "integrated circuit", but it
  probably means "circuit board" (its boxes cover 24-98 % of the image).
- Speed: 9.5-10.9 s per image for 7 images, then 25 s for the last 3
  (mean 14.7 s). Likely the CPU slowed down (heat or another program);
  not checked.

**Possible causes:**
1. The words. "integrated circuit" and "crystal oscillator" are rare in
   DINO's training data; "circuit" pulls it to the whole board.
2. One prompt with 5 classes: DINO mixes the class words up.
3. DINO-tiny is too weak for tiny parts at about 800 px input.

**How we check (scratch test, 3 gate images, repo unchanged):**
compare the current prompt with (B) simpler words in one prompt and
(C) one class per prompt (5 runs per image), counting boxes and looking
at the overlays.

**Test result (14:30-14:40, boxes with score >= 0.25 and <= 60 % of the
image):**

| Image | A: current prompt | B: simple words, one prompt | C: one class per prompt |
|---|---|---|---|
| 43181865 | 2 | 1 | 14 (9 connector, 3 crystal, 2 chip) |
| 74853273 | 5 | 6 | 13 |
| 82918842 | 2 | 0 | 8 |

- B is no better than A, so changing the words alone does not help
  (cause 1 is not the main one).
- C finds real objects (network jacks and the USB port boxed as
  connectors), but classes are still often wrong (coils called
  crystal, push buttons called connector), big chips are still missed,
  and all scores are only 0.26-0.30. Cause 2 is real; cause 3 also
  plays a part.
- C costs 5 DINO passes per image. One pass took 19-38 s during this
  test (10 s earlier), so C on 164 images would take about 5 hours on
  this CPU.

**Fix chosen by owner (14:50):** run DINO on the Kaggle GPU with one
prompt per class, and compare DINO-tiny with DINO-base on the gate.

**Kaggle gate result (16:26-16:33 IST, Kaggle log 10:56-11:02 UTC; T4
GPU, same 10 images):**

| | tiny, CPU, joint prompt | tiny, GPU, per class | base, GPU, per class |
|---|---|---|---|
| seconds per image | 14.7 | 2.7 | 3.1 |
| raw boxes / broken phrases | 111 / 30 | 195 / 0 | 190 / 0 |
| final boxes at threshold 0.30 | 6 | 10 | 8 |
| final boxes at 0.25 | - | 22 | 18 |
| final boxes at 0.20 | - | 33 | 42 |

Seen on the overlays (threshold 0.20, router 43181865 and dev board
74853273):
- Both models find many real **connectors** (network jacks, USB, SD
  slot, camera connector, pin headers).
- Both label other parts as "connector" too (buttons, coils, crystals,
  a capacitor, a coin), and box the **whole board** as "integrated
  circuit" with a high score (0.80-0.84); that box covers about 42 % of
  the image, so the 60 % rule keeps it.
- Neither finds the individual chips, capacitors or resistors.
- Base found more true connectors on the dev board; tiny was better on
  the router (base called the network jacks "resistor").
- Conclusion: speed and broken phrases are fixed; class quality is
  still poor except for connectors. Next decision is the owner's.

## Issue 2: shell commands blocked by the auto-mode checker (tooling)

**Seen (2026-12-07 ~13:00):** in auto mode, every terminal command
(ruff, python, git) was stopped because the automatic safety checker
returned an error instead of a verdict. 10 such errors end the turn.

**Cause:** a temporary fault in the tool's checker, not in our code.

**Fix:** the owner switched the session to manual mode. Each command is
now approved by hand.

## Issue 5: first live demo passed 2 of 4 (Phase 3, demo)

**Seen (2026-12-08 13:41):** `python llm_auditor.py demo` (Groq
`openai/gpt-oss-120b`, no rate-limit errors) gave Q1 FAIL, Q2 FAIL, Q3
PASS, Q4 PASS. Log of that run: commit `9f5036a`,
`results/phase3/demo_log.md`.

**Evidence:**
- Q1: right tool, 28 boxes / 17 images, all 17 images listed. The check
  still failed: it reported image ids 5155751 and 6901771187, which are
  digits inside two file names (`..._receiver_5155751.jpg`,
  `..._closeup_6901771187.jpg`), not image ids.
- Q2: no tool call. The answer used the overview chunk's class counts
  (89 / 118 / 70 / 740, all correct) and gave no imbalance ratio.
- Q4: numbers right (350 x 278 px, 4.9 %), but the chunk's warning
  "Sizes come from automatic Grounding DINO boxes; box accuracy was not
  measured." was not repeated (owner's eye check).

**Causes:** Q1 = a bug in our checker (any 6+ digit number counted as an
image id). Q2 = the model followed the chunk instead of the rule "use a
tool for class counts"; the overview chunk holds the counts. Q4 = the
rule "repeat warnings" was too vague.

**Fix:** checker ignores digits that follow "_"; the system prompt says
the model *must* call the tool for small boxes and class counts or
imbalance "even if a chunk already shows counts", and quotes the warning
sentence that must be repeated. Tests: 124 passed (1 new, 1 updated).

**Result (13:56 run):** 4 of 4 passed. Q1 names 17 of 17 images, none
outside the tool result; Q2 calls `class_distribution(split="all")`,
ratio 10.57; Q4 repeats the warning and cites [C1]. Answer cache saved.

## Issue 6: extra questions show wrong facts and weak spots (Phase 3, demo) - partly solved

**Seen (2026-12-08 13:56):** six extra (unchecked) questions in the same
demo run. Correct: typical capacitor box (179.7 x 201.2 px, 2.0 %, warning
repeated), who made the labels (Grounding DINO-tiny), val loss at epoch 7
(0.5534). "Which image has the most boxes?" was correctly refused (the
chunks have no ranking).

**Evidence (`results/phase3/demo_log.md`, Q6, Q7, Q9):**
- Q9 "Compare epochs 6 and 18": the table values are right, but the
  answer says training stopped after epoch 18. Wrong: 28 epochs were run;
  epoch 18 was the best and early stopping ended the run at epoch 28.
- Q6 "Did the model improve during training?": "rose steadily", based on
  only two epochs (13 and 18). Not supported: select_ap went up and down
  (0.419 at epoch 1, 0.556 at epoch 3, 0.424 at epoch 5, best 0.591 at
  epoch 18, 0.470 at epoch 28); val loss was lowest at epoch 19 (0.4127),
  not at the best epoch (0.4712 at epoch 18). Train loss did fall
  (0.7278 -> 0.3174).
- Q7 "Who made these labels?": right answer, but the overview's label
  quality warning (hand-check precision / recall) was not repeated.

**Causes:** the run summary says "records 'early stop: best epoch 18'",
which reads as "stopped at 18"; "Compare epochs 6 and 18" fetched only
epoch 6 directly (the epoch filter reads only the first number after
"epochs"); no chunk describes the whole training trend; prompt rule 4
quotes only the box warning.

**Proposed fix (waiting for the owner):** run summary states "training
stopped after epoch 28: no new best in the 10 epochs after epoch 18" and a
short trend (train loss first / last, lowest val loss and its epoch); the
epoch filter reads lists such as "epochs 6 and 18"; rule 4 also names the
label quality warning.

**Fix applied (owner, 2026-12-08 14:00-14:40):** the run summary no longer
quotes the training log; the stop sentence is worked out from
metrics.jsonl and run_config.json ("stopped after epoch 28: 10 epochs (the
early-stopping patience) passed after the best epoch 18 without a new best,
before the 100-epoch limit") and a trend is added (train loss up and down,
falling overall 0.7278 -> 0.3174; validation loss up and down, lowest
0.4127 at epoch 19; highest warm-up select_ap 0.5563 at epoch 3, marked as
ignored). The epoch filter reads lists ("epochs 6 and 18"). Rule 4 names
the label quality warning; new rules: unlabelled classes ("the dataset
does not label that class"), only facts the chunks state, a file name says
what the photo shows. Image chunks without small boxes say "Size check
passed." Largest chunk 342 tokens (limit 512, now checked at ingest).

**Result (extra questions log, 14:30):** "Compare epochs 6 and 18" now
gets both epoch chunks and all differences are right; "Did the model
improve?" gives the right stop (after epoch 28); image 200737141 (4
connectors), ICs (382 x 366 px, 8.6 %, warning repeated), epoch 50
("not in the data") and crystal oscillator ("the dataset does not include
a crystal oscillator class") are right.

**Still open:**
- "What camera took these photos?" answers "Canon PowerShot S45" and
  "Canon CanoScan 8800F" from file names such as
  `66068638_canon_powershot_s45_power_supply_board_4.jpg`. Wrong: the file
  shows the power-supply board of that camera (and a scanner unit), not
  the camera that took the photo. The new file-name rule did not change it.
- "Who made these labels?" still does not repeat the label quality
  warning.
- The crystal oscillator question called class_distribution in the first
  run but not in the re-run (the answer was right both times).

**Also found in the forced-failure run (14:34):** Nemotron's Q1 answer was
cut after 14 of 17 images at 1,000 output tokens, and the checks still
passed. Fix: OpenRouter max_tokens 2,500 (Groq stays 1,000); an answer cut
at the limit (finish_reason "length") now counts as a model failure.
Re-run 14:46: 17 of 17 images, 1,042 output tokens.
