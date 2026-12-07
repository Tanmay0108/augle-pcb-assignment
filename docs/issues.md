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
