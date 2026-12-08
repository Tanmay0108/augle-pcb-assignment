# LLM model check for the Phase 3 auditor (2026-12-08)

Question: which free models call our two auditor tools correctly? Script:
`scripts/check_llm_models.py` (keys from .env, never printed). Each model
got the two demo tool questions with the real tool definitions; for the
imbalance question the real `class_distribution(split="train")` result was
sent back (truth: connector 535 of 769 boxes, imbalance ratio 9.73) and the
answer was checked for those numbers. Temperature 0. Lists of models came
from the providers' own model endpoints the same day.

## Result

| Model | Runs | Right tool + arguments | Answer quotes 535 / 9.73 | Notes | Latency |
|---|---|---|---|---|---|
| **Groq `openai/gpt-oss-120b`** (main) | 3 | 3 / 3 | 2 / 3 both, 3 / 3 ratio | no wrong number seen | 0.5-0.8 s |
| Groq `qwen/qwen3.8-27b` | 2 | 0 / 2 | - | invented tool names ("findiene_small_boxes", "find Small_boxes"), rejected by Groq | - |
| Groq `openai/gpt-oss-20b` | 1 | 1 / 1 | ratio only | called IC the rarest class (it is resistor, 55 boxes) | 0.4 s |
| **OpenRouter `nvidia/nemotron-3-ultra-550b-a55b:free`** (fallback) | 3 | 3 / 3 | 3 / 3 | all class numbers right | 2.0-3.0 s |
| OpenRouter `nvidia/nemotron-3.5-super-vl:free` | 2 | 2 / 2 | 2 / 2 | spare | 0.9-3.5 s |
| OpenRouter `google/gemma-4-31b-it:free` | 2 | - | - | 429 rate limited both times | - |
| OpenRouter `google/gemma-4-26b-a4b-it:free` | 1 | - | - | 429 rate limited | - |

Not tested (left out on purpose): stealth / unknown-maker free models
(temporary, data handling unknown), models without `tool_choice`, a 1.7B
model, and `openrouter/free` (picks a random free model per request).

## Limits seen
- Groq `openai/gpt-oss-120b` (response headers for this key):
  `x-ratelimit-limit-requests: 1000` (per day), `x-ratelimit-limit-tokens:
  8000` (per minute). 8,000 tokens per minute means RAG prompts must stay
  small (a few retrieved chunks).
- OpenRouter key: `is_free_tier: true`. Free `:free` models: 20 requests
  per minute and 50 per day (1,000 per day after buying at least $10 of
  credits); failed requests count too; one per-minute limiter is shared by
  all free models of an account (OpenRouter docs and blog, 2026-12-08).

## Raw output (first two passes; JSON per model)
```text
train split truth: {"boxes": 535, "box_share": 0.6957, "images": 106, "image_share": 0.9138} ratio 9.73
openrouter key: {"is_free_tier": true, "limit": null, "usage": 0, "rate_limit": {"requests": -1, "interval": "10s", "note": "This field is deprecated and safe to ignore."}}
{"model": "groq:openai/gpt-oss-120b", "q1_tool": "find_small_boxes", "q1_args": {"max_area_frac": 0.0025, "min_side_px": 32}, "q2_tool": "class_distribution", "q2_args": {"split": "train"}, "latency_s": 0.7, "answer_uses_tool_numbers": {"535": true, "9.73": true}, "answer": "Yes. The training split has an imbalance ratio of 9.73, with the “connector” class accounting for 535 of the 769 boxes (≈70 % of all boxes) while the other three classes together provide only about 30 %. This large disparity indicates a strongly class‑imbalanc", "limits": {"x-ratelimit-limit-requests": "1000", "x-ratelimit-limit-tokens": "8000"}}
{"model": "groq:qwen/qwen3.8-27b", "error": "BadRequestError: Error code: 400 - tool call validation failed: attempted to call tool 'findiene_small_boxes' which was not in request.tools"}
{"model": "groq:openai/gpt-oss-20b", "q1_tool": "find_small_boxes", "q1_args": {"max_area_frac": 0.0025, "min_side_px": 32}, "q2_tool": "class_distribution", "q2_args": {"split": "train"}, "latency_s": 0.4, "answer_uses_tool_numbers": {"535": false, "9.73": true}, "answer": "Yes, the training split is noticeably class‑imbalanced. The imbalance ratio of 9.73 shows that the most frequent class (connector) accounts for roughly 70 % of all boxes, while the least frequent class (integrated circuit) contributes only about 10 %. This une", "limits": {"x-ratelimit-limit-requests": "1000", "x-ratelimit-limit-tokens": "8000"}}
{"model": "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free", "q1_tool": "find_small_boxes", "q1_args": {}, "q2_tool": "class_distribution", "q2_args": {"split": "train"}, "latency_s": 2.0, "answer_uses_tool_numbers": {"535": true, "9.73": true}, "answer": "Yes, the training split is heavily class-imbalanced with an imbalance ratio of 9.73. The connector class dominates with 69.6% of all 769 boxes (535 instances), while resistor has only 7.2% (55 boxes), integrated circuit 10.3% (79), and capacitor 13.0% (100). T"}
{"model": "openrouter:google/gemma-4-31b-it:free", "error": "RateLimitError: Error code: 429 - Provider returned error"}
{"model": "openrouter:nvidia/nemotron-3.5-super-vl:free", "q1_tool": "find_small_boxes", "q1_args": {}, "q2_tool": "class_distribution", "q2_args": {"split": "train"}, "latency_s": 3.5, "answer_uses_tool_numbers": {"535": true, "9.73": true}, "answer": "Yes, the training split is class-imbalanced. Connectors dominate with 535 boxes (69.57% of all boxes), while resistors have only 55 boxes (7.15%), giving an imbalance ratio of 9.73 between the most and least frequent classes."}
{"model": "openrouter:google/gemma-4-26b-a4b-it:free", "error": "RateLimitError: Error code: 429 - Provider returned error"}
--- second pass 10:52
{"model": "groq:openai/gpt-oss-120b", "q1_tool": "find_small_boxes", "q1_args": {"max_area_frac": 0.0025, "min_side_px": 32}, "q2_tool": "class_distribution", "q2_args": {"split": "train"}, "latency_s": 0.8, "answer_uses_tool_numbers": {"535": true, "9.73": true}, "answer": "Yes. The training split has an imbalance ratio of 9.73, with the “connector” class accounting for 535 of the 769 boxes (≈70 % of all boxes) while the other three classes together provide only about 30 %. This large disparity indicates a strongly class‑imbalanc", "limits": {"x-ratelimit-limit-requests": "1000", "x-ratelimit-limit-tokens": "8000"}}
{"model": "groq:qwen/qwen3.8-27b", "error": "BadRequestError: Error code: 400 - tool call validation failed: attempted to call tool 'find Small_boxes' which was not in request.tools"}
{"model": "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free", "q1_tool": "find_small_boxes", "q1_args": {}, "q2_tool": "class_distribution", "q2_args": {"split": "train"}, "latency_s": 2.0, "answer_uses_tool_numbers": {"535": true, "9.73": true}, "answer": "Yes, the training split is heavily class-imbalanced with an imbalance ratio of 9.73. The connector class dominates with 69.6% of all 769 boxes (535 instances), while resistor has only 7.2% (55 boxes), integrated circuit 10.3% (79), and capacitor 13.0% (100). T"}
{"model": "openrouter:nvidia/nemotron-3.5-super-vl:free", "q1_tool": "find_small_boxes", "q1_args": {}, "q2_tool": "class_distribution", "q2_args": {"split": "train"}, "latency_s": 0.9, "answer_uses_tool_numbers": {"535": true, "9.73": true}, "answer": "Yes, the training split is class-imbalanced. Connectors dominate with 535 boxes (69.57% of all annotations), while resistors have only 55 boxes (7.15%), giving an imbalance ratio of 9.73 between the most and least frequent classes."}
{"model": "openrouter:google/gemma-4-31b-it:free", "error": "RateLimitError: Error code: 429 - Provider returned error"}
```
