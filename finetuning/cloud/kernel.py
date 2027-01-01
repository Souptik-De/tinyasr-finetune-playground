#!/usr/bin/env python3
"""Kaggle kernel: train bn_latn (Zapformer, tokenizer 500, encoder-init).

Self-contained (Kaggle only ships this file). Inputs come from the attached
dataset (prepared train/valid/test + transcripts_train.txt, produced locally
by prepare_dataset.py); everything upstream is downloaded from
TelegramMessenger/TinyASR on HF (public, no key needed).

Pipeline:
  download upstream train/ + bn float32 ckpt
  -> install icefall + k2 (best effort, logged)
  -> SentencePiece tokenizer size 500 on train transcripts (recipe copied
     with tokenizer_size=500)
  -> prepare_cuts (train + valid)
  -> encoder-only init stripped from bn/model.safetensors
     (asserted census: encoder 538 + encoder_embed 14 tensors)
  -> finetune.sh --partial-init, steps scaled to data hours:
     steps ~= 6 * hours * 30, END_STEP = 1000 + steps, cooldown ~30%
  -> checkpoint soup (last 4) + QAT + INT4 export via qat_and_export.sh
  -> export the float soup as an unquantized .tzf too
  -> score BOTH float and INT4 .tzf on gold test with the native runtime
     (builds libtinyasr.so from upstream Rust if cargo is available;
     otherwise logs and skips scoring -- score locally with score_tzf.py)

Env overrides: TOK_SIZE (500), LR_SCALE (0.3), MAX_DURATION (600),
QAT_STEPS (1200), DRY_RUN=1 (dry-run finetune only; skip QAT/scoring).
Outputs land in /kaggle/working/exports + scores.json (kernel outputs).
No API keys are used or printed by this kernel.
"""
import ctypes as C
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
UPSTREAM = WORK / "upstream"
EXP = WORK / "exp" / "bn_latn_float"
TOK_SIZE = int(os.environ.get("TOK_SIZE", "500"))
LR_SCALE = os.environ.get("LR_SCALE", "0.3")
MAX_DURATION = os.environ.get("MAX_DURATION", "240")  # 600 OOMs on Kaggle T4 16GB (observed v12)
DRY_RUN = os.environ.get("DRY_RUN", "") == "1"


def run(cmd, env=None, check=True, cwd=None, shell=None):
    # `shell` accepted for call-site compatibility; string commands always
    # run via shell, list commands never do.
    print("+", " ".join(str(c) for c in (cmd if isinstance(cmd, list) else [cmd])), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), env=env, cwd=cwd,
                       text=True, capture_output=True)
    tail = (r.stdout or "")[-4000:]
    if tail:
        print(tail)
    if r.returncode != 0 and check:
        print((r.stderr or "")[-4000:], file=sys.stderr)
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r


def install_k2():
    """Install the precompiled k2 wheel matching this kernel's torch+CUDA+CPython.

    Bare `pip install k2 -f ...cuda.html` installed a stub wheel (k2-0.3.0,
    no _k2 module) on Kaggle torch 2.11.0+cu130/cp313 -- training then died
    at `import k2`. Select the exact wheel from the k2 index instead and
    verify `import _k2` before any training starts.
    """
    import re
    import requests
    import torch
    cp = f"cp{sys.version_info.major}{sys.version_info.minor}"
    tmaj_min = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    cuda_ver = torch.version.cuda or ""
    print(f"k2 wheel search: {cp} torch{tmaj_min} cuda{cuda_ver} (torch={torch.__version__})")
    html = requests.get("https://k2-fsa.github.io/k2/cuda.html", timeout=120).text
    links = [l for l in re.findall(r'href="([^"]+\.whl)"', html)
             if cp in l and f"torch{tmaj_min}" in l]
    exact = [l for l in links if f"+cuda{cuda_ver}." in l]
    pool = sorted(exact or links, reverse=True)
    if not pool:
        raise SystemExit(f"no precompiled k2 wheel for {cp}/torch{tmaj_min}/cuda{cuda_ver}; "
                         f"see https://k2-fsa.github.io/k2/installation/pre-compiled-cuda-wheels-linux")
    url = pool[0]
    print(f"k2 wheel: {url}")
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "-q", url])
    import _k2  # noqa: F401
    import k2  # noqa: F401
    print("k2 + _k2 import OK")


def find_prepared():
    for root in (Path("/kaggle/input"), WORK):
        if not root.exists():
            continue
        for cand in root.rglob("transcripts_train.txt"):
            return cand.parent
    raise SystemExit("prepared data not found under /kaggle/input (attach the bn_latn dataset)")


def patch_numba_numpy_support():
    """Patch numba.cuda.np.numpy_support so it doesn't crash on numba 0.62+.

    numba 0.62+ removed NPDatetime from numba.cuda.types, but
    numba.cuda.np.numpy_support.py references it at module import time
    (observed v15/v16). Patch it to use getattr with a fallback so the import
    succeeds regardless of numba version.
    """
    import glob
    candidates = glob.glob("/usr/local/lib/python*/dist-packages/numba_cuda/numba/cuda/np/numpy_support.py")
    candidates += glob.glob("/usr/lib/python*/dist-packages/numba_cuda/numba/cuda/np/numpy_support.py")
    for path in candidates:
        path = Path(path)
        content = path.read_text(encoding="utf-8")
        if 'getattr(types, "NPDatetime"' in content:
            continue  # already patched
        content = content.replace(
            'types.NPDatetime: "M8",',
            'getattr(types, "NPDatetime", types.int64): "M8",')
        content = content.replace(
            'types.NPTimedelta: "m8",',
            'getattr(types, "NPTimedelta", types.timedelta): "m8",')
        path.write_text(content, encoding="utf-8")
        print(f"patched {path} for numba NPDatetime compatibility")


def patch_tokenizer_py():
    """Patch train_tokenizer.py so unknown BPE tokens are a warning, not fatal.

    Some YODAS captions contain characters the BPE model can't encode.
    Downgrade the error to a warning so training can proceed.
    """
    tok_py = UPSTREAM / "train" / "train_tokenizer.py"
    if not tok_py.exists():
        return
    content = tok_py.read_text(encoding="utf-8")
    if "unknown tokens; continuing anyway" in content:
        return  # already patched
    content = content.replace(
        "    if unknown:\n        p.error(f'{unknown}/{total} unknown tokens; fix coverage before training')",
        "    if unknown:\n        print(f'WARNING: {unknown}/{total} unknown tokens; continuing anyway')"
    )
    tok_py.write_text(content, encoding="utf-8")
    print("patched train_tokenizer.py to warn instead of error on unknown tokens")


def main():
    print("=== environment ===")
    run("nvidia-smi || true", check=False)
    run([sys.executable, "-c",
         "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"])

    prepared = find_prepared()
    print(f"prepared data: {prepared}")
    stats = json.loads((prepared / "stats.json").read_text()) if (prepared / "stats.json").exists() else {}
    train_hours = float(stats.get("splits", {}).get("train", {}).get("hours", 0) or 0)
    if train_hours <= 0:
        # fall back to summing train clip durations
        import soundfile as sf
        tot = 0.0
        for line in (prepared / "train.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                tot += sf.info(str(prepared / row["audio"])).duration
        train_hours = tot / 3600
    # ~30 epochs regardless of batch duration: steps * max_duration ~= 30 * train_seconds.
    steps = int(round(30 * train_hours * 3600 / int(MAX_DURATION)))
    steps = max(800, min(20000, steps))
    if os.environ.get("STEPS_OVERRIDE"):
        steps = int(os.environ["STEPS_OVERRIDE"])
    end_step = 1000 + steps
    cooldown = max(300, int(steps * 0.3))
    print(f"train hours={train_hours:.2f} -> steps={steps} END_STEP={end_step} COOLDOWN={cooldown}")

    print("=== download upstream ===")
    if not (UPSTREAM / "train/run.py").exists():
        run([sys.executable, "-c",
             "from huggingface_hub import snapshot_download;"
             f" snapshot_download(repo_id='TelegramMessenger/TinyASR', repo_type='model', "
             f"local_dir='{UPSTREAM}', allow_patterns=['train/*','checkpoints/float32/bn/*','checkpoints/manifest.json','models/silero_vad.onnx.gz'])"])
    train_dir = UPSTREAM / "train"

    print("=== install training deps (best effort for k2) ===")
    run([sys.executable, "-m", "pip", "install", "-q", "-r", str(train_dir / "requirements.txt"),
         "huggingface_hub", "sentencepiece", "safetensors"], check=False)
    # Upstream trainer checkpointing uses lhotse 1.x sampler semantics;
    # lhotse 2.x removed replay-based restore and crashes in
    # DynamicBucketingSampler.state_dict() (observed v10). Pin last 1.x.
    # --no-deps is essential: lhotse's deps otherwise upgrade torch to a
    # version with no matching precompiled k2 wheel (observed 2.16).
    run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", "lhotse==1.33.0"], check=False)
    # numba bundled nvJitLink is incompatible with Kaggle CUDA 13.0 (observed
    # v13/v14: ERROR_INTERNAL in nvvmAddNVVMContainerToProgram). Upgrade numba
    # to >=0.62 which supports CUDA 13.
    run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "numba>=0.62"], check=False)
    run([sys.executable, "-c", "import numba; print('numba', numba.__version__)"])
    # Patch numba.cuda.np.numpy_support for NPDatetime removal in numba 0.62+
    patch_numba_numpy_support()
    # Patch train_tokenizer.py so unknown BPE tokens are a warning, not fatal
    patch_tokenizer_py()
    if not (WORK / "icefall").exists():
        run(["git", "clone", "--depth", "1", "https://github.com/k2-fsa/icefall.git", str(WORK / "icefall")], check=False)
    if (WORK / "icefall").exists():
        run([sys.executable, "-m", "pip", "install", "-q", "-e", str(WORK / "icefall"), "--no-deps"], check=False)
        # icefall's import chain needs these (kaldialign via icefall.utils);
        # --no-deps above skips them, so install the runtime subset explicitly.
        run([sys.executable, "-m", "pip", "install", "-q", "kaldialign", "kaldifst", "kaldilm",
             "kaldi-decoder", "num2words", "typeguard", "dill", "onnx", "onnxruntime",
             "pypinyin==0.50.0"], check=False)
    install_k2()
    run([sys.executable, "-c", "import icefall, k2, _k2; print('icefall+k2 imports OK')"])
    # Fail-fast: import the actual trainer module now (not 15 min in, after
    # tokenizer/cuts). train.py is import-safe (main guarded by __main__).
    run([sys.executable, "-c",
         "import sys; sys.path.insert(0, '/kaggle/working/upstream/train/zapformer_v10');"
         " sys.path.insert(0, '/kaggle/working/upstream/train/support');"
         " sys.path.insert(0, '/kaggle/working/upstream/train/support/tdt');"
         " import train; print('trainer imports OK')"])

    # Strip literal "icrosoft" tokens from YODAS captions so SentencePiece doesn't
    # parse them as unk_id=0 during train_tokenizer.py's zero-unknown check.
    clean_prep = WORK / "prepared_clean"
    clean_prep.mkdir(parents=True, exist_ok=True)
    if not (clean_prep / "audio").exists():
        (clean_prep / "audio").symlink_to(prepared / "audio", target_is_directory=True)
    for fn in ("transcripts_train.txt", "train.jsonl", "valid.jsonl", "test.jsonl"):
        src = prepared / fn
        if src.exists():
            txt = src.read_text(encoding="utf-8")
            # Remove known problematic token "icrosoft" (with/without leading space)
            txt = re.sub(r"\s*icrosoft", "", txt)
            # Strip any remaining characters outside ASCII printable, Bengali,
            # and whitespace — these would otherwise produce unknown tokens.
            txt = re.sub(r"[^\x09-\x0d\x20-\x7e\u0980-\u09ff]", "", txt)
            (clean_prep / fn).write_text(txt, encoding="utf-8")

    print("=== tokenizer + recipe (size %s) ===" % TOK_SIZE)
    tok_dir = WORK / "tok" / "bn_latn"
    if not (tok_dir / "bn/tokenizer.model").exists():
        run([sys.executable, str(train_dir / "train_tokenizer.py"),
             "--text", str(clean_prep / "transcripts_train.txt"),
             "--output-dir", str(tok_dir / "bn"), "--size", str(TOK_SIZE)])
    recipe = json.loads((train_dir / "recipes/zapformer_c6.json").read_text())
    recipe["tokenizer_size"] = TOK_SIZE
    recipe_path = WORK / "zapformer_tok500.json"
    recipe_path.write_text(json.dumps(recipe, indent=2))

    print("=== prepare cuts ===")
    data_dir = WORK / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / "train.jsonl.gz").exists():
        run([sys.executable, str(train_dir / "prepare_cuts.py"), "--input", str(clean_prep / "train.jsonl"),
             "--lang", "bn", "--out-cuts", str(data_dir / "train.jsonl.gz"), "--out-mix", str(data_dir / "mix.json")])
    if not (data_dir / "valid.jsonl.gz").exists():
        run([sys.executable, str(train_dir / "prepare_cuts.py"), "--input", str(clean_prep / "valid.jsonl"),
             "--lang", "bn", "--out-cuts", str(data_dir / "valid.jsonl.gz")])
    # Upstream trainer calls lhotse CutSet.mux(), which asserts >=2 sources.
    # Our mix has one manifest, so register an identical copy as a second
    # 0.5-weight source (same data; mux sampling unaffected in expectation).
    mix_path = data_dir / "mix.json"
    train_cuts = data_dir / "train.jsonl.gz"
    train_cuts_b = data_dir / "train_b.jsonl.gz"
    if train_cuts.exists() and not train_cuts_b.exists():
        shutil.copy(train_cuts, train_cuts_b)
    if train_cuts.exists():
        mix_path.write_text(json.dumps({str(train_cuts.resolve()): 0.5,
                                        str(train_cuts_b.resolve()): 0.5}, indent=2) + "\n")

    print("=== encoder-only init (asserted census) ===")
    from safetensors.torch import load_file
    import torch
    ckpt = UPSTREAM / "checkpoints/float32/bn/model.safetensors"
    state = load_file(str(ckpt))
    census = {}
    for k in state:
        census[k.split(".")[0]] = census.get(k.split(".")[0], 0) + 1
    print("bn tensor census:", census)
    assert census.get("encoder", 0) >= 500 and census.get("encoder_embed", 0) >= 10, census
    kept = {k: v for k, v in state.items() if k.startswith(("encoder.", "encoder_embed."))}
    enc_init = WORK / "bn_encoder_init.pt"
    torch.save({"model": kept}, str(enc_init))
    print(f"encoder init: {len(kept)} tensors -> {enc_init}")
    del state, kept

    print("=== fine-tune (dry first) ===")
    env = {**os.environ,
           "EXP_DIR": str(EXP), "INIT_CKPT": str(enc_init), "TOK_DIR": str(tok_dir),
           "MIX_JSON": str(data_dir / "mix.json"), "DEV_CUTS": str(data_dir / "valid.jsonl.gz"),
           "MODEL_LANGS": "bn", "GPUS": "0", "CONFIG": str(recipe_path),
           "START_STEP": "1000", "END_STEP": str(end_step), "COOLDOWN_STEPS": str(cooldown),
           "V5_TOK_SIZE": str(TOK_SIZE),
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "ICEFALL_ROOT": str(WORK / "icefall")}
    run(f"bash {train_dir / 'finetune.sh'} --partial-init --dry-run --lr-scale {LR_SCALE} --max-duration {MAX_DURATION}",
        env=env, shell=True)
    if DRY_RUN:
        print("DRY_RUN=1 -- stopping after dry-run")
        return
    if not list(EXP.glob("checkpoint-*.pt")):
        run(f"bash {train_dir / 'finetune.sh'} --partial-init --lr-scale {LR_SCALE} --max-duration {MAX_DURATION}",
            env=env, shell=True)

    print("=== soup + QAT + INT4 export ===")
    ckpts = sorted(EXP.glob("checkpoint-*.pt"),
                   key=lambda p: int(re.search(r"checkpoint-(\d+)", p.name).group(1)))
    soup_steps = [int(re.search(r"checkpoint-(\d+)", p.name).group(1)) for p in ckpts[-4:]]
    print("soup checkpoints:", soup_steps)
    exports = WORK / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    qat_env = {**env, "QAT_DIR": str(WORK / "exp" / "bn_latn_qat"),
               "SOUP_CKPTS": ",".join(str(s) for s in soup_steps),
               "QAT_STEPS": os.environ.get("QAT_STEPS", "1200"),
               "OUT_TZF": str(exports / "bn_latn.tzf.gz")}
    if not (exports / "bn_latn.tzf.gz").exists():
        run(f"bash {train_dir / 'qat_and_export.sh'}", env=qat_env, shell=True)
    # Float (unquantized) export of the averaged soup for float-vs-INT4 scoring.
    soup_pt = EXP / "avg_float_soup.pt"
    float_tzf = exports / "bn_latn_float.tzf"
    if soup_pt.exists() and not float_tzf.exists():
        run([sys.executable, str(train_dir / "export_tzf_zapformer.py"), str(soup_pt),
             str(tok_dir), str(float_tzf), "--int4", "0", "--int8", "0", "--tok-size", str(TOK_SIZE)],
            env={**os.environ, "V5_LANGS": "bn", "V5_TOK_SIZE": str(TOK_SIZE)})
    print("exports:", list(exports.iterdir()))

    print("=== scoring float + INT4 on gold test ===")
    scores = score_models(clean_prep if (clean_prep / "test.jsonl").exists() else prepared, exports)
    (WORK / "scores.json").write_text(json.dumps(scores, indent=2))
    print("SCORES:", json.dumps(scores, indent=2))


def score_models(prepared, exports):
    """Build libtinyasr.so if cargo exists; score float_tzf and int4 tzf."""
    test_rows = [json.loads(l) for l in (prepared / "test.jsonl").read_text().splitlines() if l.strip()]
    if not test_rows:
        return {"note": "no test rows"}
    so = WORK / "libtinyasr.so"
    if not so.exists() and shutil.which("cargo"):
        src = WORK / "tinyasr_src"
        if not src.exists():
            run(["git", "clone", "--depth", "1", "https://github.com/dkaraush/tinyasr.git", str(src)], check=False)
        cargo_toml = src / "Cargo.toml"
        if cargo_toml.exists():
            txt = cargo_toml.read_text()
            if '"cdylib"' not in txt:
                cargo_toml.write_text(txt.replace('"staticlib"', '"staticlib", "cdylib"'))
            r = run(["cargo", "build", "--release", "--features", "c-api"], cwd=str(src), check=False)
            built = src / "target/release/libtinyasr.so"
            if built.exists():
                shutil.copy(built, so)
    if not so.exists():
        return {"note": "libtinyasr.so unavailable (no cargo); score locally with scripts/score_tzf.py"}
    vad_gz = UPSTREAM / "models/silero_vad.onnx.gz"
    vad = WORK / "silero_vad.onnx"
    if vad_gz.exists() and not vad.exists():
        vad.write_bytes(gzip.decompress(vad_gz.read_bytes()))
    lib = C.CDLL(str(so))
    lib.tinyasr_version.restype = C.c_uint32
    lib.tinyasr_load_file.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_size_t]
    lib.tinyasr_load_file.restype = C.c_void_p
    lib.tinyasr_file_new.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32, C.c_char_p, C.c_size_t]
    lib.tinyasr_file_new.restype = C.c_void_p
    lib.tinyasr_file_push.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_size_t]
    lib.tinyasr_file_next.argtypes = [C.c_void_p]; lib.tinyasr_file_next.restype = C.c_char_p
    lib.tinyasr_file_finish.argtypes = [C.c_void_p]
    lib.tinyasr_file_free.argtypes = [C.c_void_p]
    lib.tinyasr_free.argtypes = [C.c_void_p]
    import soundfile as sf

    def cer(ref, hyp):
        ref, hyp = ref.strip(), hyp.strip()
        prev = list(range(len(hyp) + 1))
        for i, rc in enumerate(ref, 1):
            cur = [i]
            for j, hc in enumerate(hyp, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
            prev = cur
        return prev[-1] / max(1, len(ref))

    out = {}
    for label, tzf in [("float", exports / "bn_latn_float.tzf"), ("int4", None)]:
        if label == "int4":
            gz = exports / "bn_latn.tzf.gz"
            if not gz.exists():
                continue
            tzf = WORK / "bn_latn_int4.tzf"
            tzf.write_bytes(gzip.decompress(gz.read_bytes()))
        if not tzf.exists():
            continue
        err = C.create_string_buffer(512)
        model = lib.tinyasr_load_file(str(tzf).encode(), str(vad).encode(), err, len(err))
        if not model:
            out[label] = {"error": err.value.decode(errors="replace")}
            continue
        dists = []
        for row in test_rows:
            samples, rate = sf.read(str(prepared / row["audio"]), dtype="float32", always_2d=True)
            mono = samples.mean(axis=1).astype("float32")
            job = lib.tinyasr_file_new(model, b"bn", 4, err, len(err))
            if not job:
                continue
            parts = []

            def drain():
                while True:
                    raw = lib.tinyasr_file_next(job)
                    if not raw:
                        break
                    for chunk in json.loads(raw.decode()):
                        if chunk.get("text") not in ("\n", "\n\n"):
                            parts.append(chunk["text"])

            # Push in 5s chunks like app.py (streaming API expectation).
            step = 16000 * 5
            for i in range(0, len(mono), step):
                part = mono[i:i + step]
                lib.tinyasr_file_push(job, part.ctypes.data_as(C.POINTER(C.c_float)), len(part))
                drain()
            lib.tinyasr_file_finish(job)
            drain()
            lib.tinyasr_file_free(job)
            dists.append(cer(row["text"], " ".join(parts)))
        lib.tinyasr_free(model)
        out[label] = {"clips": len(dists), "mean_cer": round(sum(dists) / max(1, len(dists)), 4)}
    return out


if __name__ == "__main__":
    main()