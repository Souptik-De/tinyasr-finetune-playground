# Telegram TinyASR — Local Bengali Playground

A local [Gradio](https://www.gradio.app/) playground for [Telegram's TinyASR](https://github.com/dkaraush/tinyasr) (quantized INT4 Zipformer ASR), built from source with a native `tinyasr.dll` and the **Bengali (`bn`)** model (`models/bn.tzf`).

## Run Locally

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Open **<http://127.0.0.1:7860>**, allow microphone access (or upload an audio file), and speak Bengali. Everything runs offline on CPU with zero cloud uploads.

## Rebuilding from Scratch

1. Clone the upstream source (sparse checkout keeps it small):
   ```powershell
   git clone --depth 1 --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git tinyasr
   cd tinyasr
   git sparse-checkout init --cone
   git sparse-checkout set src include
   git checkout
   ```
2. In `tinyasr/Cargo.toml`, add `"cdylib"` to `[lib] crate-type` so Rust builds a shared library (`tinyasr.dll` / `libtinyasr.so` / `libtinyasr.dylib`):
   ```toml
   [lib]
   crate-type = ["rlib", "staticlib", "cdylib"]
   ```
3. Build and copy the DLL to this directory:
   ```powershell
   cargo build --release --features c-api
   Copy-Item target\release\tinyasr.dll ..\tinyasr.dll
   ```
4. Download and decompress `models/bn.tzf.gz` and `models/silero_vad.onnx.gz` from `dkaraush/tinyasr` into `models/bn.tzf` and `models/silero_vad.onnx`.
5. Create a venv and install Python dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

Model files, the upstream checkout, and compiled native binaries are ignored by Git.

## Controls

- **Language code:** `bn` (default for `bn.tzf`; or any code supported by a swapped `.tzf` model).
- **Beam width:** `1` (greedy, fastest) to `8` (`4` is default).
- **Context biasing:** Optional comma/space-separated names or terms to boost during recognition.

## References

- [TinyASR GitHub repository](https://github.com/dkaraush/tinyasr)
- [Telegram model collection on Hugging Face](https://huggingface.co/TelegramMessenger/TinyASR)
- [C API header](https://github.com/dkaraush/tinyasr/blob/main/include/tinyasr.h)
- [Official browser demo (WASM)](https://dkaraush.github.io/tinyasr/web/)
