"""Local Gradio dashboard for Telegram's TinyASR (English, Hindi, Bengali)."""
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
DEFAULT_LIB = (
    "tinyasr.dll"
    if os.name == "nt"
    else ("libtinyasr.dylib" if os.uname().sysname == "Darwin" else "libtinyasr.so")
)
LIBRARY = Path(os.environ.get("TINYASR_LIBRARY", str(ROOT / DEFAULT_LIB)))
MODELS = ROOT / "models"

LANGUAGE_CHOICES = [
    ("Auto-detect (bn / hi / en)", "auto"),
    ("Bengali (bn)", "bn"),
    ("Hindi (hi)", "hi"),
    ("English (en)", "en"),
]

MODEL_FILES = {
    "bn": MODELS / "bn.tzf",
    "hi": MODELS / "hi-mr-ur.tzf",
    "en": MODELS / "en-es-it-pt.tzf",
}
VAD_FILE = MODELS / "silero_vad.onnx"
LID_FILE = MODELS / "tinylid.bin"
PARA_FILE = MODELS / "tinypar.tpar"

_lock = threading.Lock()
_lib = None
_models = {}       # lang_code -> (pointer, asr_path, threads, para_enabled)
_lid_model = None


def _get_lib():
    global _lib
    if _lib is not None:
        return _lib
    if not LIBRARY.exists():
        raise gr.Error(f"Native library not found: {LIBRARY}. Build TinyASR with cdylib + c-api; see README.")
    lib = C.CDLL(str(LIBRARY))

    # TinyASR core
    lib.tinyasr_version.argtypes = []
    lib.tinyasr_version.restype = C.c_uint32
    lib.tinyasr_load_file.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_size_t]
    lib.tinyasr_load_file.restype = C.c_void_p
    lib.tinyasr_set_para_file.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_size_t]
    lib.tinyasr_set_para_file.restype = C.c_int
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

    # TinyLID language identification
    lib.tinylid_load.argtypes = [C.c_void_p, C.c_size_t]
    lib.tinylid_load.restype = C.c_void_p
    lib.tinylid_set_vad.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.tinylid_set_vad.restype = C.c_int32
    lib.tinylid_set_threads.argtypes = [C.c_void_p, C.c_uint32]
    lib.tinylid_detect.argtypes = [
        C.c_void_p,
        C.POINTER(C.c_float),
        C.c_size_t,
        C.c_char_p,
        C.c_char_p,
        C.c_size_t,
        C.POINTER(C.c_float),
    ]
    lib.tinylid_detect.restype = C.c_int32
    lib.tinylid_free.argtypes = [C.c_void_p]

    _lib = lib
    return lib


def _get_lid(threads: int):
    global _lid_model
    lib = _get_lib()
    if _lid_model is not None:
        lib.tinylid_set_threads(_lid_model, max(1, int(threads)))
        return _lid_model
    if not LID_FILE.exists():
        raise gr.Error(f"Language detection model missing: {LID_FILE}")
    lid_bytes = LID_FILE.read_bytes()
    lid = lib.tinylid_load(lid_bytes, len(lid_bytes))
    if not lid:
        raise gr.Error(f"Failed to load language detector: {LID_FILE.name}")
    if VAD_FILE.exists():
        vad_bytes = VAD_FILE.read_bytes()
        lib.tinylid_set_vad(lid, vad_bytes, len(vad_bytes))
    lib.tinylid_set_threads(lid, max(1, int(threads)))
    _lid_model = lid
    return lid


def _detect_language(mono: np.ndarray, threads: int) -> tuple[str, float]:
    lib = _get_lib()
    lid = _get_lid(threads)
    lang_buf = C.create_string_buffer(32)
    prob = C.c_float(0.0)
    rc = lib.tinylid_detect(
        lid,
        mono.ctypes.data_as(C.POINTER(C.c_float)),
        len(mono),
        b"bn,hi,en",
        lang_buf,
        len(lang_buf),
        C.byref(prob),
    )
    if rc == 1:
        return lang_buf.value.decode("utf-8"), float(prob.value)
    if rc == 0:
        raise gr.Error("Auto-detect could not find clear speech. Try selecting bn, hi, or en manually.")
    raise gr.Error(f"Language detection failed (code {rc}).")


def _get_asr_model(lang: str, threads: int, use_para: bool):
    lib = _get_lib()
    asr_path = MODEL_FILES.get(lang)
    if asr_path is None or not asr_path.exists():
        raise gr.Error(f"Model file for '{lang}' not found at {asr_path}")
    if not VAD_FILE.exists():
        raise gr.Error(f"VAD model missing at {VAD_FILE}")

    threads = max(1, int(threads))
    use_para = bool(use_para and PARA_FILE.exists())

    cached = _models.get(lang)
    if cached is not None:
        model, cached_path, cached_threads, cached_para = cached
        if cached_threads != threads:
            lib.tinyasr_set_threads(model, threads)
        if cached_para != use_para:
            err = C.create_string_buffer(512)
            para_arg = str(PARA_FILE).encode("utf-8") if use_para else None
            lib.tinyasr_set_para_file(model, para_arg, err, len(err))
        _models[lang] = (model, cached_path, threads, use_para)
        return model, asr_path

    err = C.create_string_buffer(512)
    model = lib.tinyasr_load_file(str(asr_path).encode("utf-8"), str(VAD_FILE).encode("utf-8"), err, len(err))
    if not model:
        raise gr.Error(f"TinyASR model load failed ({asr_path.name}): {err.value.decode(errors='replace')}")
    lib.tinyasr_set_threads(model, threads)
    if use_para:
        ok = lib.tinyasr_set_para_file(model, str(PARA_FILE).encode("utf-8"), err, len(err))
        if not ok:
            use_para = False
    _models[lang] = (model, asr_path, threads, use_para)
    return model, asr_path


def _read_audio_16k_mono(audio_path: str) -> np.ndarray:
    try:
        samples, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        mono = samples.mean(axis=1)
        if rate != 16000:
            mono = resample_poly(mono, 16000, rate).astype(np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)
    except Exception:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", audio_path, "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise gr.Error(f"Could not decode audio: {proc.stderr.decode(errors='replace').strip()}")
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _format_transcript(chunks: list[dict]) -> str:
    parts = []
    for item in chunks:
        tok = item.get("text", "")
        if not tok:
            continue
        if tok in ("\n", "\n\n"):
            parts.append(tok)
        elif not parts or parts[-1].endswith("\n"):
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts).strip()


def transcribe(audio, language_choice: str, beam: int, context_hint: str, context_score: float, use_para: bool, threads: int):
    if audio is None:
        raise gr.Error("Record or upload an audio clip first.")
    with _lock:
        lib = _get_lib()
        mono = _read_audio_16k_mono(audio)
        duration = len(mono) / 16000.0

        detected_info = ""
        if language_choice == "auto":
            t_lid = time.perf_counter()
            lang, prob = _detect_language(mono, threads)
            lid_ms = (time.perf_counter() - t_lid) * 1000.0
            detected_info = f"Auto-detected: {lang} ({prob * 100:.1f}%, {lid_ms:.0f} ms) | "
        else:
            lang = language_choice

        model, asr_path = _get_asr_model(lang, threads, use_para)
        err = C.create_string_buffer(512)
        job = lib.tinyasr_file_new(model, lang.encode("utf-8"), int(beam), err, len(err))
        if not job:
            raise gr.Error(f"Could not start recognition: {err.value.decode(errors='replace')}")
        try:
            hint = (context_hint or "").strip()
            if hint:
                lib.tinyasr_file_set_context(job, hint.encode("utf-8"), None, None, float(context_score))
            t0 = time.perf_counter()
            chunks = []
            step = 16000 * 5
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
            text = _format_transcript(chunks)
            details = "\n".join(
                f"{p['start']:.2f}s–{p['end']:.2f}s  {p['text']}"
                for p in chunks
                if p.get("text") not in ("\n", "\n\n")
            )
            rtf = f"{duration / elapsed:.1f}x realtime" if elapsed > 0 else "n/a"
            para_status = "on" if (use_para and PARA_FILE.exists()) else "off"
            stats = (
                f"{detected_info}Model: {asr_path.name} | Lang: {lang} | Beam: {int(beam)} | "
                f"Paragraphs: {para_status} | Threads: {int(threads)} | "
                f"Audio: {duration:.2f}s | Decode: {elapsed:.2f}s ({rtf})"
            )
            return text or "(No speech recognized)", details, stats
        finally:
            lib.tinyasr_file_free(job)


def _installed_status() -> str:
    rows = []
    for code, path in MODEL_FILES.items():
        status = "ready" if path.exists() else "missing"
        rows.append(f"`{code}` → `{path.name}` ({status})")
    rows.append(f"Auto-detect (`tinylid.bin`): {'ready' if LID_FILE.exists() else 'missing'}")
    rows.append(f"Paragraphs (`tinypar.tpar`): {'ready' if PARA_FILE.exists() else 'missing'}")
    return " · ".join(rows)


with gr.Blocks(title="Telegram TinyASR — Local Speaker Dashboard") as demo:
    gr.Markdown(
        "# Telegram TinyASR — Local Speaker Dashboard\n"
        "Offline speech recognition for **English (`en`)**, **Hindi (`hi`)**, and **Bengali (`bn`)** "
        "running locally via `tinyasr.dll`.\n\n"
        f"{_installed_status()}"
    )
    with gr.Row():
        audio = gr.Audio(type="filepath", sources=["microphone", "upload"], label="Speak or Upload Audio")
    with gr.Row():
        language = gr.Dropdown(
            choices=LANGUAGE_CHOICES,
            value="auto",
            label="Language",
            scale=2,
        )
        beam = gr.Slider(minimum=1, maximum=8, value=4, step=1, label="Beam width (1=greedy, 4=default)", scale=2)
        threads = gr.Slider(minimum=1, maximum=8, value=4, step=1, label="CPU threads", scale=1)
        use_para = gr.Checkbox(value=True, label="Auto paragraphs (tinypar)", scale=1)
    with gr.Row():
        context_hint = gr.Textbox(
            value="",
            label="Context biasing (optional names, places, terms)",
            placeholder="e.g. Kolkata, Mumbai, Zoom, Python",
            scale=3,
        )
        context_score = gr.Slider(
            minimum=0.5,
            maximum=5.0,
            value=1.5,
            step=0.1,
            label="Biasing strength (default 1.5)",
            scale=1,
        )
    button = gr.Button("Transcribe", variant="primary")
    stats = gr.Textbox(label="Run info", interactive=False)
    text = gr.Textbox(label="Transcript", lines=6)
    timestamps = gr.Textbox(label="Word timestamps", lines=8)
    button.click(
        transcribe,
        [audio, language, beam, context_hint, context_score, use_para, threads],
        [text, timestamps, stats],
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
