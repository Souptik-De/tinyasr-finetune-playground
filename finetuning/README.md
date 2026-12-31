# Fine-tuning plan — TinyASR Track B (bn + hi, Romanized / mixed)

Goal: make TinyASR **really good** at, for both Bengali and Hindi:
**Romanized Latin** (`ami ajke office jacchi` / `main aaj office ja raha hoon`)
and **mixed script** (native script + Latin English words). Bengali Romanized
(`bn_latn`) is first. Native-script fine-tuning is **dropped**: the stock
`bn`/`hi` models are already good enough in native script (owner decision).

Tracks, conventions, spelling rules: [`DATA_CONVENTIONS.md`](DATA_CONVENTIONS.md)
Data sources: [`DATA_SOURCES.md`](DATA_SOURCES.md)

## Why new training is needed at all

- `bn` stock model = Zapformer, 1024-piece Bengali tokenizer with only ~133
  Latin pieces. It physically cannot emit Romanized Bengali.
- `hi` stock model = older Zipformer (multi-lang pack, dequantized weights).
- Track B therefore = **new SentencePiece tokenizer** (1024 pieces on
  converted transcripts) + **encoder transfer** from the stock checkpoint
  (acoustic encoder is script-agnostic; decoder/joiner embeddings are
  discarded because token ids are remapped) + fine-tune + QAT export to `.tzf`.

## Pipeline (per track)

```
YODAS v3.1 shard ──extract_yodas.py──▶ ~5-15s phrases (native labels, cut wavs)
                 ──filter_by_stock.py──▶ drop clips stock bn/hi strongly disagrees with
                 ──build_lexicon.py──▶ word lexicon (LLM once per unique word;
                                        hand-check top 1-2k via review TSV)
                 ──apply_lexicon.py──▶ bn_latn/hi_latn/bn_mix/hi_mix labels
                                        (unknown words quarantined, never guessed)
                 ──prepare_dataset.py──▶ train/valid (silver, stable-hash speaker split,
                                        per-speaker hour cap) + test (HAND-CHECKED gold only)
Gate: score_baseline.py -- stock bn/hi + lexicon CER on gold must be beaten
      before any training is justified.
Cloud GPU (Kaggle):
  upstream train/ + float32 ckpt (HF TelegramMessenger/TinyASR)
  → train_tokenizer (500 first for Latin) → prepare_cuts → finetune.sh --partial-init
    (encoder-only init; verified tensor prefixes encoder./encoder_embed.)
  → checkpoint soup → qat_and_export.sh → bn_latn.tzf.gz
Local: decompress → models/bn_latn.tzf → test in app.py vs stock model +
       score float AND exported INT4 models on gold
```

Scripts in `scripts/`:
`extract_yodas.py`, `filter_by_stock.py`, `build_lexicon.py`,
`apply_lexicon.py`, `llm_convert_labels.py` (legacy per-sentence mode),
`prepare_dataset.py`, `strip_encoder_init.py`, `gold_review.py`,
`score_baseline.py`, `tracks.py` (conventions/validation/prompts).

## Decisions (owner review, 2026-12-31)

| Question | Decision |
|---|---|
| LLM conversion per sentence? | **No — word lexicon.** Romanize each unique word once, hand-check top 1–2k, apply in code. Fixes the 89% two-LLM spelling disagreement and silent word drops. |
| Is training needed for `bn_latn`? | **Prove it first.** Score stock `bn` + lexicon baseline (`score_baseline.py`); train only to beat it. |
| `bn_mix` / `hi_mix` | **Keep stock tokenizer + whole checkpoint** — verified stock bn/hi tokenizers spell English words with 0 unknowns (`office` → `▁of f ic e`). Fine-tune on mixed data instead of discarding the trained decoder. |
| `hi_latn` architecture | **Stay on the Hindi Zipformer** checkpoint with `--partial-init` (its encoder already knows Hindi); export via the Zipformer exporter. |
| Tokenizer size (Latin) | **Try 500 first** (small alphabet, limited data); copy recipe JSON and set `tokenizer_size` to match. |
| Encoder-init vs scratch A/B | **Skip.** With tens of hours, use encoder init. |
| Numbers | **Exactly as the source caption has them** — converters can't hear audio. |
| চ / ছ spelling | **Both `ch`** (conventions doc updated). |

## Training settings

- **Scale steps to data.** `finetune.sh` defaults (start 1000 → end 6000 =
  5000 steps) at `--max-duration 600` is ~280 passes over 3 h — overfitting.
  Starting rule: `steps ≈ 6 × hours × 30 epochs`, `END_STEP = 1000 + steps`
  (e.g. 20 h → ~3,600 steps → END_STEP 4600). Cooldown = last ~30% of steps.
- **Learning rate:** default `--lr-scale 0.30` vs from-scratch example 0.8.
  The decoder is new, so compare both in short runs and keep the winner.
- **Kaggle timeouts:** `run.py` requires an *empty* experiment dir and does
  **not** resume optimizer state. Plan runs to finish inside one session:
  save checkpoints frequently (`--save-every`), and if a session dies,
  restart from the last checkpoint as a fresh `--init` (new optimizer) rather
  than expecting resume. QAT/export is a separate step from fine-tuning.
- **M1 is a smoke test only.** A few hours can't judge the approach; judge at
  **≥20 h**, scoring both the float checkpoint and the exported INT4 `.tzf`
  on the hand-checked gold set.
- **Load report:** `strip_encoder_init.py` asserts the verified census
  (bn Zapformer: encoder 538 + encoder_embed 14 tensors; hi Zipformer:
  761 + 16) before writing anything.

## Data plan

1. **Silver (bulk):** YODAS bn/hi segments (TinyASR's own training corpus),
   LLM-converted to the track convention, machine-validated.
2. **Gold (exam + adaptation):** your own recordings + spot-checked
   conversions, held out speaker-disjoint as test. Silver is never its own exam.
3. Milestones: **M0** pipeline smoke (~10 min) → **M1** POC (first `bn_latn`
   export, a few hours) → **M2** useful (20–50 h) → **M3** really good (100 h+,
   multi-speaker). Judge by CER/WER on gold per track, not training loss.

## Cloud GPU: Kaggle first

`kaggle.json` was found at `~/.kaggle/kaggle.json` on this machine (never
commit it — `.gitignore` covers it). Workflow:

```powershell
pip install kaggle            # or: .\.venv\Scripts\pip install kaggle
kaggle datasets create -p finetuning\data\bn_latn_upload   # prepared data bundle
# kernel: finetuning/cloud/  (GPU T4 x2, internet ON for HF download of
# upstream train/ + bn checkpoint, Grok key from Kaggle Secrets if converting there)
kaggle kernels push -p finetuning\cloud
kaggle kernels status <user>/tinyasr-bn-latn
kaggle kernels output <user>/tinyasr-bn-latn -p exports\
```

Alt: Colab CLI (`uv tool install google-colab-cli`, then
`colab new -s train --gpu L4` / `colab exec -f …`) — official but Windows
support is unofficial, so Kaggle CLI is primary on this machine.

## LLM label conversion (Groq primary, Grok optional)

The owner will provide the **Groq** API key after the pipeline is finished;
it goes in the environment only (never in this repo, never in a script;
on Kaggle: Secrets):

```powershell
$env:GROQ_API_KEY = "<your key>"
$env:GROQ_MODEL = "openai/gpt-oss-120b"       # default; won live A/B on real YODAS bn
python finetuning\scripts\llm_convert_labels.py --provider groq --track bn_latn \
  --input finetuning\data\yodas_bn\manifest.jsonl \
  --output finetuning\data\bn_latn_converted.jsonl --batch-size 8
```

Grok/xAI works too (`--provider grok`, `XAI_API_KEY`). With no key set the
script exits with instructions instead of guessing, and `--provider mock`
exists only for local plumbing tests (mock output fails track validation by
design and is quarantined, not trained on).

## Order of work

1. **Fix the label pipeline** (done: whitelist-only folding + word-drop guard;
   stable hash splits; lexicon conversion; hand-checked gold test).
2. **Gold set:** hand-check ~50–100 clips (`gold_review.py`) across ≥2 speakers.
3. **Lexicon:** build from YODAS native captions, hand-check top 1–2k words.
4. **Baseline gate:** `score_baseline.py` (stock + lexicon CER on gold).
5. `bn_latn` training on Kaggle to beat the baseline (M0 smoke → judge at ≥20 h).
6. `hi_latn` on the Zipformer checkpoint; then `bn_mix`/`hi_mix` keeping stock tokenizers.
7. Native tracks: none. Stock models stay as the native-script option in the app.
