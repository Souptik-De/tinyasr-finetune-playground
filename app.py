"""Local Gradio UI for Telegram's TinyASR native C API."""
import ctypes as C
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
DEFAULT_LIB = "tinyasr.dll" if os.name == "nt" else ("libtinyasr.dylib" if os.uname().sysname == "Darwin" else "libtinyasr.so")
LIBRARY = Path(os.environ.get("TINYASR_LIBRARY", str(ROOT / DEFAULT_LIB)))
MODELS = ROOT / "models"

_lock = threading.Lock()
_state = {"lib": None, "model": None, "languages": [], "asr_path": None}


def _load_model(threads: int = 4):
    if not LIBRARY.exists():
        raise gr.Error(f"Native library not found: {LIBRARY}. Build TinyASR with cdylib + c-api; see README.")
    asr = MODELS / "bn.tzf"
    if not asr.exists():
        asr = next(MODELS.glob("*.tzf"), None)
    vad = MODELS / "silero_vad.onnx"
    if asr is None or not vad.exists():
        raise gr.Error(f"Model assets missing under {MODELS}. Need a .tzf model and silero_vad.onnx.")

    if _state["model"] is not None and _state["asr_path"] == asr:
        return _state["lib"], _state["model"], _state["languages"], _state["asr_path"]

    lib = C.CDLL(str(LIBRARY))
    lib.tinyasr_version.argtypes = []
    lib.tinyasr_version.restype = C.c_uint32
    lib.tinyasr_load_file.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_size_t]
    lib.tinyasr_load_file.restype = C.c_void_p
    lib.tinyasr_set_threads.argtypes = [C.c_void_p, C.c_uint32]
    lib.tinyasr_lang_count.argtypes = [C.c_void_p]
    lib.tinyasr_lang_count.restype = C.c_uint32
    lib.tinyasr_lang.argtypes = [C.c_void_p, C.c_uint32]
    lib.tinyasr_lang.restype = C.c_char_p
    lib.tinyasr_file_new.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32, C.c_char_p, C.c_size_t]
    lib.tinyasr_file_new.restype = C.c_void_p
    lib.tinyasr_file_set_context.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p, C.c_float]
    lib.tinyasr_file_push.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_size_t]
    lib.tinyasr_file_finish.argtypes = [C.c_void_p]
    lib.tinyasr_file_next.argtypes = [C.c_void_p]
    lib.tinyasr_file_next.restype = C.c_char_p
    lib.tinyasr_file_free.argtypes = [C.c_void_p]
    lib.tinyasr_free.argtypes = [C.c_void_p]

    err = C.create_string_buffer(512)
    model = lib.tinyasr_load_file(str(asr).encode("utf-8"), str(vad).encode("utf-8"), err, len(err))
    if not model:
        raise gr.Error(f"TinyASR model load failed: {err.value.decode(errors='replace')}")
    lib.tinyasr_set_threads(model, max(1, int(threads)))
    languages = [lib.tinyasr_lang(model, i).decode("utf-8") for i in range(lib.tinyasr_lang_count(model))]
    _state.update({"lib": lib, "model": model, "languages": languages, "asr_path": asr})
    return lib, model, languages, asr


def _read_audio_16k_mono(audio_path: str) -> np.ndarray:
    try:
        samples, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        mono = samples.mean(axis=1)
        if rate != 16000:
            mono = resample_poly(mono, 16000, rate).astype(np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)
    except Exception:
        # Fallback to ffmpeg for browser formats (webm, m4a, mp3, ogg, etc.)
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", audio_path, "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise gr.Error(f"Could not decode audio: {proc.stderr.decode(errors='replace').strip()}")
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def transcribe(audio, language: str, beam: int, context_hint: str):
    if audio is None:
        raise gr.Error("Record or upload an audio clip first.")
    language = (language or "bn").strip()
    with _lock:
        lib, model, languages, asr_path = _load_model()
        if language not in languages:
            raise gr.Error(f"Language '{language}' is not in {asr_path.name}. Available: {', '.join(languages)}")
        mono = _read_audio_16k_mono(audio)
        duration = len(mono) / 16000.0
        err = C.create_string_buffer(512)
        job = lib.tinyasr_file_new(model, language.encode("utf-8"), int(beam), err, len(err))
        if not job:
            raise gr.Error(f"Could not start recognition: {err.value.decode(errors='replace')}")
        try:
            hint = (context_hint or "").strip()
            if hint:
                lib.tinyasr_file_set_context(job, hint.encode("utf-8"), None, None, 0.0)
            t0 = time.perf_counter()
            chunks = []
            step = 16000 * 5  # 5-second chunks
            for i in range(0, len(mono), step):
                part = mono[i : i + step]
                lib.tinyasr_file_push(job, part.ctypes.data_as(C.POINTER(C.c_float)), len(part))
                while True:
                    raw = lib.tinyasr_file_next(job)
                    if not raw:
                        break
                    chunks.extend(json.loads(raw.decode("utf-8")))
            lib.tinyasr_file_finish(job)
            while True:
                raw = lib.tinyasr_file_next(job)
                if not raw:
                    break
                chunks.extend(json.loads(raw.decode("utf-8")))
            elapsed = time.perf_counter() - t0
            text = " ".join(p["text"] for p in chunks).strip()
            details = "\n".join(f"{p['start']:.2f}s–{p['end']:.2f}s  {p['text']}" for p in chunks)
            rtf = f"{duration / elapsed:.1f}x realtime" if elapsed > 0 else "n/a"
            stats = f"Model: {asr_path.name} | Lang: {language} | Beam: {beam} | Audio: {duration:.2f}s | Time: {elapsed:.2f}s ({rtf})"
            return text or "(No speech recognized)", details, stats
        finally:
            lib.tinyasr_file_free(job)


with gr.Blocks(title="Telegram TinyASR — Local Bengali Playground") as demo:
    gr.Markdown(
        "# Telegram TinyASR — Local Bengali Playground\n"
        "Running **locally** via Telegram's native `tinyasr.dll` C API (`bn.tzf` + `silero_vad.onnx`)."
    )
    with gr.Row():
        audio = gr.Audio(type="filepath", sources=["microphone", "upload"], label="Speak Bengali or Upload Audio")
    with gr.Row():
        language = gr.Textbox(value="bn", label="Language code", scale=1)
        beam = gr.Slider(minimum=1, maximum=8, value=4, step=1, label="Beam width (1=greedy, 4=default)", scale=2)
        context_hint = gr.Textbox(value="", label="Context biasing (optional names/terms)", scale=3)
    button = gr.Button("Transcribe", variant="primary")
    stats = gr.Textbox(label="Run info", interactive=False)
    text = gr.Textbox(label="Transcript", lines=4)
    timestamps = gr.Textbox(label="Word timestamps", lines=8)
    button.click(transcribe, [audio, language, beam, context_hint], [text, timestamps, stats])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
