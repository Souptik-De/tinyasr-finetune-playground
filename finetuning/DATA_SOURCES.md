# Data sources

## Primary: YODAS v3 / v3.1 — same corpus TinyASR was trained on

Telegram's model card (HF `TelegramMessenger/TinyASR`) states the shipped
models were "trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3.1)
(ESPnet, CC BY), a corpus of Creative Commons-licensed YouTube audio".
That is our primary source too — same distribution, same style of speech,
existing human/auto captions in native script that we convert to Track-B
forms (see `scripts/llm_convert_labels.py`).

Verified structure of `espnet/yodas3.1` (not gated, CC-BY-4.0 dataset card):

| Part | Location | Notes |
|---|---|---|
| Metadata | `data/<lang>/metadata/<shard>.parquet` (~10 MB each) | One row per video: `id`, `shard`, `transcript` (JSON list of timed segments `{start, duration, text, words[]}`, ms), `length` (s), channels… |
| Audio | `data/<lang>/audio/<shard>.tar` (~8.6 GB each) | Entries `<video_id>.json` + `<video_id>.webm` (downloaded from the original CC YouTube videos) |

Scale warning: `bn` alone is 41 metadata shards / 41 audio tars; `hi` is
418 audio shards. **Never mirror the corpus.** `extract_yodas.py` samples:
metadata for one shard, first N videos, and *streams* the audio tar without
storing it, cutting only the segments we keep. Defaults target a first
corpus of a few hours from shard `0000`; raise `--max-videos`/`--max-hours`
deliberately.

Caption quality caveats (why filters exist): YouTube captions include song
fragments, single-word segments, applause markers and auto-caption errors.
`extract_yodas.py` drops segments <0.8 s or >30 s, <3 words, bracketed
non-speech, and segments whose native-script letter share is <40%.
Convert-then-validate in the conversion step drops more.

## Conversion to Track-B labels (LLM)

Existing YODAS transcripts are native script. For `bn_latn` / `hi_latn` /
`bn_mix` / `hi_mix` we rewrite each segment transcript with an LLM (Groq
primary; Grok/xAI also supported) under the rules in
`DATA_CONVENTIONS.md` — including the key rule that English-origin words
get standard English spelling. Output is
machine-checked per track (`tracks.validate`); failures are quarantined in
`<output>.rejected.jsonl`, never silently trained on.

Honesty note: LLM-converted labels are *silver*, not gold. The spelling
ceiling of `bn_latn`/`hi_latn` models trained on them is the LLM's
consistency with `DATA_CONVENTIONS.md`. A smaller hand-checked gold set
(own recordings + spot-checked conversions) is still required as the
held-out test set — silver data must never be its own exam.

## Supplementary / evaluation corpora

- **Common Voice** (`bn`, `hi` validated splits) and **FLEURS** (`bn`, `hi`):
  the same public sets TinyASR's benchmark table reports on. Use them as
  independent, clean read-speech evaluation (after converting references to
  the track convention with the same LLM step) — not as primary training
  data. Common Voice downloads require accepting Mozilla's terms on your
  own account; FLEURS is on HF (`google/fleurs`).
- **Your own recordings** (you speak bn/hi/en): the gold test set and the
  final adaptation flavour. Record prompts, transcribe in convention.

## What we do NOT use

- Stock `bn`/`hi` fine-tuning data for native script: native tracks were
  dropped — stock models are already good enough there (owner decision).
- Anything without a license that permits training/publication of derived
  labels; keep per-source attribution (YODAS: CC-BY, cite ESPnet/yodas).
