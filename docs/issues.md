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

## Issue 2: shell commands blocked by the auto-mode checker (tooling)

**Seen (2026-12-07 ~13:00):** in auto mode, every terminal command
(ruff, python, git) was stopped because the automatic safety checker
returned an error instead of a verdict. 10 such errors end the turn.

**Cause:** a temporary fault in the tool's checker, not in our code.

**Fix:** the owner switched the session to manual mode. Each command is
now approved by hand.
