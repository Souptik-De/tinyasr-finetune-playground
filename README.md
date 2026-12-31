# Telegram TinyASR — Local Speaker Dashboard

A local [Gradio](https://www.gradio.app/) speaker dashboard for [Telegram's TinyASR](https://github.com/dkaraush/tinyasr) (quantized INT4 Zipformer ASR), built from source with a native `tinyasr.dll` for **English (`en`)**, **Hindi (`hi`)**, and **Bengali (`bn`)**.

## Run Locally

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Open **<http://127.0.0.1:7860>**, allow microphone access (or upload an audio file), and speak in Bengali, Hindi, or English. Everything runs offline on CPU with zero cloud uploads.

## Installed Models (`models/`)

| Purpose | File |
|---|---|
| Bengali ASR (`bn`) | `bn.tzf` |
| Hindi ASR (`hi`) | `hi-mr-ur.tzf` |
| English ASR (`en`) | `en-es-it-pt.tzf` |
| Auto language detection (`bn` / `hi` / `en`) | `tinylid.bin` |
| Auto paragraphs & line breaks | `tinypar.tpar` |
| Voice activity detection | `silero_vad.onnx` |

## Dashboard Controls

- **Language:** `Auto-detect (bn / hi / en)` using `tinylid.bin`, or manually force `bn`, `hi`, or `en`.
- **Beam width:** `1` (greedy, fastest) to `8` (`4` is default).
- **CPU threads:** Controls `tinyasr_set_threads` (`4` default).
- **Auto paragraphs:** Toggles `tinypar.tpar` paragraph/line-break formatting.
- **Context biasing + strength:** Optional names/terms to boost during recognition, with tunable score (`1.5` default).

## Rebuilding from Scratch

1. Clone the upstream source (sparse checkout keeps it small):
   ```powershell
   git clone --depth 1 --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git tinyasr
   cd tinyasr
   git sparse-checkout init --cone
   git sparse-checkout set src include
   git checkout
   ```
2. In `tinyasr/Cargo.toml`, add `"cdylib"` to `[lib] crate-type`:
   ```toml
   [lib]
   crate-type = ["rlib", "staticlib", "cdylib"]
   ```
3. Build and copy the DLL to this directory:
   ```powershell
   cargo build --release --features c-api
   Copy-Item target\release\tinyasr.dll ..\tinyasr.dll
   ```
4. Download and decompress the `.gz` model files listed above from `dkaraush/tinyasr/models/` into `./models/`.
5. Create a venv and install Python dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

Model files, the upstream checkout, and compiled native binaries are ignored by Git.

## Fine-Tuning (Track B)

Plan, transcript conventions, and data pipeline for Bengali/Hindi
**Romanized Latin** and **mixed-script** models live in
[`finetuning/`](finetuning/README.md). Native-script models are used as-is
(stock `bn`/`hi` above — already good enough, no fine-tuning).

## References

- [TinyASR GitHub repository](https://github.com/dkaraush/tinyasr)
- [Telegram model collection on Hugging Face](https://huggingface.co/TelegramMessenger/TinyASR)
- [C API header](https://github.com/dkaraush/tinyasr/blob/main/include/tinyasr.h)
- [Language ID header](https://github.com/dkaraush/tinyasr/blob/main/include/tinylid.h)
