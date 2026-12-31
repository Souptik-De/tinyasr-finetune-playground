# Groq converter comparison: Qwen vs GPT-OSS — findings

**Date:** 2026-12-31
**Task:** Convert native-script YODAS captions to Romanized Latin (`bn_latn` first,
per `DATA_CONVENTIONS.md`) using a Groq-hosted LLM.
**Models tested:**

- `qwen/qwen3.8-27b` ("Qwen")
- `openai/gpt-oss-120b` ("GPT-OSS-120b")
- `openai/gpt-oss-20b` — clean-sentence test only, dropped (see below)

Script under test: `finetuning/scripts/llm_convert_labels.py`
(track `bn_latn`, temperature 0).

## TL;DR verdict

- **On real YODAS Bengali captions, GPT-OSS-120b transliterated better than Qwen**
  (fewer invented/mis-collapsed sounds, preserved English abbreviations).
  This is the basis on which the main thread made `openai/gpt-oss-120b` the
  default converter, per the owner's rule "use 120b if it is good."
- **On clean, hand-written sentences, Qwen looked cleaner** — GPT-OSS-120b
  leaked the native danda `।` into Hindi Romanized output. That leak is now
  normalised in the script (`।` → `.`), and it did not recur as a rejection
  reason in the real-data run.
- **GPT-OSS-120b is much more expensive in time/rate-limit terms** on Groq's
  free tier: it needed `--batch-size 5`, a large token budget, and hit HTTP 429
  on nearly every batch. Qwen completed the same 75 rows at `--batch-size 25`
  with a single retry.
- **Caveat that limits the verdict:** the real-data A/B is 75 caption fragments
  from **one YODAS video / one speaker**, in an Assamese-influenced Bengali
  dialect, judged qualitatively on sampled rows. There is no human-written
  Romanized gold reference and no CER/accuracy score. Treat "120b is better"
  as "better on this sample," not as a general result for standard Bengali or
  Hindi.

## Test 1 — clean hand-written sentences (3 bn + 2 hi)

Both models handled the easy sentences almost identically
(e.g. `আমি আজকে অফিসে যাচ্ছি…` → `ami ajke office e jacchi, kalke abar meeting ache.`).

Differences spotted:

| Case | Qwen 27b | GPT-OSS-120b |
|---|---|---|
| `তুমি কি চা খাবে?` | `tumi ki cha khabo?` | `tumi ki cha khabe?` ✅ correct verb form |
| Hindi endings (`…meeting hai।`, `…hooga।`) | clean `.` ✅ | leaked danda `।` ❌ (2/2 Hindi rows) |

`gpt-oss-20b` was worse on the same sentences (`khaacchi`, `khabbe`) and was
not taken forward.

Initial conclusion at this stage was "Qwen is cleanest" — which is why Qwen
was first set as the script default. The real-data test below reversed it.

## Test 2 — real YODAS `bn` captions, first 75 segments (`bn_latn`)

Source: `finetuning/data/yodas_bn_sample/manifest.jsonl`
(383 segments cut from YODAS bn shard 0000; first 75 are all from speaker/video
`002c221c43533867bc8ac39a6a5abc32` — a Bengali medical talk, with noisy,
sometimes misspelled source captions and fragments cut mid-sentence).

Outputs compared:

- `finetuning/data/bn_latn_sample_qwen_first75.jsonl` — **75 rows, 0 rejected**
- `finetuning/data/bn_latn_sample_120b_first75.jsonl` — **73 rows, 2 rejected**

Overlap: 73 ids in common, of which **65 (89%) have different text** between
the two models. The models disagree on spelling almost everywhere — Romanized
Bengali has no single standard spelling, so this mostly measures inconsistent
convention choices (double vs single vowels, `ph` vs `f`, word splitting),
not just errors.

### Where GPT-OSS-120b was better (sampled rows)

| Source (Bengali script) | GPT-OSS-120b | Qwen |
|---|---|---|
| ইনফরমেশন কইবো লাগবো… | `information koibo lagbe…` | `information koiibo lagabo…` |
| …খুস্ত আইসিউ বেডলে… | `…khust ICU bedle…` ✅ keeps "ICU" | `…khust aisu bedle…` ❌ |
| ব্রহ্মপুত্র রাজগড় এই একটা বৃহৎ এলাকা… | `…ekta brihot elaka ami` ✅ | `…ekta brhat elaka ami` |
| সমূহের লক্ষণ হইছে… | `somuh er lokkhon hoiche…` | `shomuhor lokkhon hoyche…` |
| রাজ্য বৃদ্ধি পাইছে জাপানিজ এনকেফ্লাটিসের | `rajyo briddhi paiche japanij enkephlatiser` | `rajyo bruddhi paicche japanij enkeflatiser` |

Pattern: 120b preserved consonant clusters and English medical terms
(`information`, `ICU`, `enkeph-`) and matched spoken verb forms (`lagbe`,
`hoiche`) better. Qwen tended to collapse sounds (`bruddhi`, `paicche`,
`akrat` for আক্রান্ত) and add double vowels (`koiibo`, `arpaa`, `paar`) that
`DATA_CONVENTIONS.md` rule 5 says to avoid.

### Where Qwen was better / GPT-OSS-120b went wrong

| Source | GPT-OSS-120b | Qwen |
|---|---|---|
| প্রাদুর্ভাব… | `pradurvhab` ❌ (extra `v`) | `pradurbhab` ✅ |
| তার পাশতেই… | `tar pasht ei…` ❌ (bad split) | `tar pashte…` ✅ |

And 120b's only two rejected rows in this run were **diacritic leaks** —
Latin output containing non-ASCII characters, auto-rejected by the validator:

- `…Bishwanath er prāy tini` (source …বিশ্বনাথের প্রায় তিনি) — `ā` leak
- `boshor sori aṭ boshor aro eti shikhu 14 boshor aṭ` — `ṭ` leaks

2/75 rows. A fix was added afterwards (NFKD ASCII-folding for Latin tracks in
`llm_convert_labels.py`) and **was re-validated on the full sample**: the
subsequent 383-row `bn_latn` conversion with GPT-OSS-120b finished
383/383 OK with 0 rejected. The folded forms (`pray`, `at`) should still be
spot-checked inside that output rather than assumed correct.

### Operational behaviour on Groq (free tier, owner's key)

| | Qwen 27b | GPT-OSS-120b |
|---|---|---|
| Batch size that worked | 25 | 5 (25 and 10 failed) |
| Completion | 75/75, 0 rejected, one 429 retry | 73 ok / 2 rejected, after fixes |
| 429 rate | 1 logged retry | 429 at almost every batch; `Retry-After` waits of 5–19 s |
| Token budget | default fine | needs large `--max-tokens` (8192 used): as a reasoning model it spends completion tokens thinking, and at batch 25 returned empty/truncated output (JSON parse errors) |

Script changes these findings forced (now in `llm_convert_labels.py`):

1. `max_completion_tokens` raised/configurable (`--max-tokens`, default 8192).
2. Retry loop hardened: 7 attempts, exponential backoff honouring
   `Retry-After`, then fail loud.
3. Danda `।` → `.` normalisation for Latin tracks.
4. NFKD ASCII-folding for Latin tracks (diacritic-leak fix, see above).

## Recommendation

1. **Use one converter per dataset/track version — never mix.** With 89% of
   rows differing between models, mixing Qwen and 120b rows in one training
   set would teach the ASR model two spellings for the same word. Romanized
   quality is mostly *consistency*, so pick a model per corpus and stick to it.
2. **Default for quality-critical conversion: `openai/gpt-oss-120b`** at
   `--batch-size 5` (main thread decision, following "120b if it is good").
   Budget for heavy 429 backoff on the free tier; a paid tier or Qwen fallback
   is the lever if wall-clock time matters more than the sampled quality edge.
3. **For bulk first-pass conversion of thousands of rows, Qwen is the
   practical choice** — roughly 5× the batch size and far fewer rate limits —
   accepting the extra spelling collapses noted above. If Qwen output is used
   at scale, a normalisation pass against the `DATA_CONVENTIONS.md` glossary
   (fixing known collapses like `akrat` → `akrant`) is worth more than a
   model swap.
4. **Before trusting either model for the full corpus**, run a small gold
   check: ~50–100 of *your own* recordings transcribed by hand in the
   `bn_latn` convention, across more than one speaker, and score both models
   against that (convention violations + character error rate). The current
   A/B is one dialect speaker judging noisy captions — enough to pick a
   default, not enough to guarantee the fine-tune ceiling.

## Files / evidence

- Script: `finetuning/scripts/llm_convert_labels.py`
- Qwen output: `finetuning/data/bn_latn_sample_qwen_first75.jsonl` (75 rows)
- GPT-OSS-120b output: `finetuning/data/bn_latn_sample_120b_first75.jsonl`
  (73 rows + `.rejected.jsonl` with the 2 diacritic-leak rows)
- Source sample: `finetuning/data/yodas_bn_sample/manifest.jsonl` (383 rows)
- Conventions judged against: `finetuning/DATA_CONVENTIONS.md`
