# Kaggle kernel — bn_latn training

`kernel.py` is self-contained (Kaggle ships only that one file). It expects
a dataset containing the prepared data (`train.jsonl`, `valid.jsonl`,
`test.jsonl` = gold, `transcripts_train.txt`, `stats.json`, `audio/`).

## One-time setup

```powershell
# 1) Stage the prepared dataset (run_all.py --cloud kaggle does this too)
mkdir finetuning\data\bn_latn_upload\prepared
Copy-Item -Recurse finetuning\data\bn_latn_prepared\* finetuning\data\bn_latn_upload\prepared\
# 2) Create the private dataset (kaggle.json must be at ~/.kaggle/kaggle.json)
.\.venv\Scripts\kaggle.exe datasets create -p finetuning\data\bn_latn_upload
# 3) Put your username in kernel-metadata.json (id + dataset_sources)
```

## Run

```powershell
.\.venv\Scripts\kaggle.exe kernels push -p finetuning\cloud
.\.venv\Scripts\kaggle.exe kernels status YOUR_USERNAME/tinyasr-bn-latn
.\.venv\Scripts\kaggle.exe kernels output YOUR_USERNAME/tinyasr-bn-latn -p exports\
# -> exports\bn_latn.tzf.gz (INT4), bn_latn_float.tzf, scores.json, logs
```

## What the kernel does

1. Downloads upstream `train/` + float32 bn checkpoint from HF (public).
2. Installs icefall + training deps; attempts the k2 CUDA wheel matching the
   installed torch (logs loudly if it cannot — then fix the wheel pin for
   your torch version from https://k2-fsa.github.io/k2/installation/).
3. Trains a **500-piece** SentencePiece tokenizer on train transcripts;
   recipe copied with `tokenizer_size=500`.
4. `prepare_cuts` for train/valid.
5. **Encoder-only init** from `bn/model.safetensors` (asserted census:
   encoder 538 + encoder_embed 14 tensors kept; decoder/joiner discarded).
6. Fine-tune `--partial-init`, steps scaled to data:
   `steps ≈ 6 × hours × 30`, `END_STEP = 1000 + steps`, cooldown 30%,
   `--lr-scale 0.3` (env `LR_SCALE`), `--max-duration 600`.
   `DRY_RUN=1` stops after printing the exact trainer command.
7. Soup of last 4 checkpoints → QAT (1200 steps) → INT4 `.tzf.gz` export;
   the float soup is also exported unquantized for comparison.
8. Scores **float and INT4** on the gold test set (native runtime built
   with cargo if available) → `scores.json` in kernel outputs.

Timeouts: `run.py` cannot resume optimizer state and requires an empty exp
dir. If a session dies mid-training, checkpoints already saved under
`exp/` are in the kernel output; restart training from the last checkpoint
as a fresh `--init` in a new kernel run (documented in finetuning/README.md).

No API keys are used or printed by this kernel (label conversion happens
locally before upload).
