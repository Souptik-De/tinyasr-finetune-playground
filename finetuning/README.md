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
YODAS v3.1 shard ──extract_yodas.py──▶ segments (native labels, cut wavs)
                 ──llm_convert_labels.py (Grok)──▶ bn_latn/hi_latn/bn_mix/hi_mix labels
                 ──prepare_dataset.py──▶ train/valid/test.jsonl (speaker-disjoint)
Cloud GPU (Kaggle):
  upstream train/ + float32 ckpt (HF TelegramMessenger/TinyASR)
  → train_tokenizer (1024) → prepare_cuts → finetune.sh --partial-init
    (encoder-only init from stock bn for Zapformer tracks)
  → checkpoint soup → qat_and_export.sh → bn_latn.tzf.gz
Local: decompress → models/bn_latn.tzf → test in app.py vs stock model
```

Scripts in `scripts/`:
`extract_yodas.py`, `llm_convert_labels.py`, `prepare_dataset.py`,
`strip_encoder_init.py`, `tracks.py` (conventions/validation/prompts).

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

1. `bn_latn` end-to-end (M0→M1) on Kaggle, encoder-init vs scratch A/B.
2. `hi_latn` (Zipformer recipe path or Zapformer — decided after bn_latn).
3. `bn_mix`, `hi_mix` with the same machinery.
4. Native tracks: none. Stock models stay as the native-script option in the app.
