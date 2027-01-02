#!/usr/bin/env python3
"""Kaggle kernel: train bn_latn (Zapformer, tokenizer 500, encoder-init).

Self-contained (Kaggle only ships this file). Inputs come from the attached
dataset (prepared train/valid/test + transcripts_train.txt, produced locally
by prepare_dataset.py); everything upstream is downloaded from
TelegramMessenger/TinyASR on HF (public, no key needed).

Pipeline:
  1. Environment check (GPU, CUDA, torch)
  2. Download upstream train/ + bn float32 ckpt
  3. Install training deps, pinned lhotse 1.x (--no-deps), numba>=0.62,
     icefall runtime deps, and exact precompiled k2 wheel
  4. Fail-fast preflight:
       - import torch, numba.cuda (runs tiny GPU @cuda.jit kernel to verify nvJitLink)
       - import k2, _k2, icefall, lhotse (assert 1.x)
       - import zapformer_v10/train.py and export_tzf_zapformer.py
  5. Clean literal "<unk>" markers properly (JSON-aware for .jsonl; plain text
     for transcripts_train.txt) and assert zero "<unk>" remain. Keep upstream
     train_tokenizer.py strict (no warning-bypass patch).
  6. Train SentencePiece tokenizer (size TOK_SIZE) and copy zapformer_c6.json
     with tokenizer_size=TOK_SIZE, use-bf16=0, use-fp16=1 (T4 sm_75 safe).
  7. Prepare Lhotse cuts (train + valid) with 2-source mux workaround.
  8. Strip encoder-only init from bn/model.safetensors (asserted census).
  9. Compute step counts rounded to multiples of SAVE_EVERY so BOTH float
     training and QAT always land on a saved checkpoint-<step>.pt.
 10. finetune.sh --partial-init (dry-run first, then real run).
 11. checkpoint soup + QAT + INT4 export via qat_and_export.sh.
 12. Export unquantized float soup .tzf too.
 13. Score BOTH float and INT4 .tzf on gold test with native libtinyasr.so.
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
MAX_DURATION = int(os.environ.get("MAX_DURATION", "240"))  # 600 OOMs on Kaggle T4 16GB
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "500"))
QAT_STEPS = int(os.environ.get("QAT_STEPS", "1500"))
DRY_RUN = os.environ.get("DRY_RUN", "") == "1"


def run(cmd, env=None, check=True, cwd=None, shell=None):
    # `shell` accepted for call-site compatibility; string commands always
    # run via shell, list commands never do.
    print("+", " ".join(str(c) for c in (cmd if isinstance(cmd, list) else [cmd])), flush=True)
    r = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        env=env,
        cwd=cwd,
        text=True,
        capture_output=True,
    )
    tail = (r.stdout or "")[-4000:]
    if tail:
        print(tail, flush=True)
    if r.returncode != 0 and check:
        print((r.stderr or "")[-4000:], file=sys.stderr, flush=True)
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r


def compute_schedule(train_hours: float, max_duration: int, save_every: int, qat_steps: int) -> dict:
    """Compute step counts that are guaranteed multiples of save_every.

    zapformer_v10/train.py only writes checkpoint-<step>.pt when
    batch_idx_train % save_every_n == 0, and qat_and_export.sh requires
    checkpoint-<start + qat_steps>.pt to exist. Rounding both `steps` and
    `qat_steps` to multiples of `save_every` guarantees no missing checkpoint.
    """
    if save_every <= 0:
        raise ValueError(f"save_every must be positive, got {save_every}")
    raw_steps = int(round(30 * train_hours * 3600 / max_duration))
    raw_steps = max(save_every * 2, min(20000, raw_steps))
    if os.environ.get("STEPS_OVERRIDE"):
        raw_steps = int(os.environ["STEPS_OVERRIDE"])
    # Round to nearest multiple of save_every (>= save_every).
    steps = max(save_every, int(round(raw_steps / save_every)) * save_every)
    qat_steps = max(save_every, int(round(qat_steps / save_every)) * save_every)
    end_step = 1000 + steps
    cooldown = max(save_every, int(round(steps * 0.3 / save_every)) * save_every)
    cooldown = min(cooldown, steps)
    assert steps % save_every == 0
    assert qat_steps % save_every == 0
    assert (steps + qat_steps) % save_every == 0
    return {
        "steps": steps,
        "end_step": end_step,
        "cooldown": cooldown,
        "save_every": save_every,
        "qat_steps": qat_steps,
    }


def clean_text(s: str) -> str:
    """Remove literal '<unk>' markers (e.g. from unmapped currency symbols) cleanly."""
    s = s.replace("<unk>", " ")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def prepare_clean_data(prepared: Path, clean_prep: Path) -> None:
    """Create a cleaned copy of prepared manifests/transcripts with zero '<unk>'."""
    clean_prep.mkdir(parents=True, exist_ok=True)
    audio_link = clean_prep / "audio"
    if not audio_link.exists():
        audio_link.symlink_to(prepared / "audio", target_is_directory=True)

    # Plain-text transcripts (one line per utterance)
    src_txt = prepared / "transcripts_train.txt"
    if src_txt.exists():
        lines = [clean_text(line) for line in src_txt.read_text(encoding="utf-8").splitlines()]
        lines = [line for line in lines if line]
        out_txt = "\n".join(lines) + "\n"
        assert "<unk>" not in out_txt, "clean_text failed to remove <unk> from transcripts_train.txt"
        (clean_prep / "transcripts_train.txt").write_text(out_txt, encoding="utf-8")

    # JSONL manifests: parse JSON safely and clean only the "text" field.
    for fn in ("train.jsonl", "valid.jsonl", "test.jsonl"):
        src = prepared / fn
        if not src.exists():
            continue
        cleaned_rows = []
        removed = 0
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "text" in row and isinstance(row["text"], str):
                if "<unk>" in row["text"]:
                    removed += row["text"].count("<unk>")
                row["text"] = clean_text(row["text"])
                assert "<unk>" not in row["text"], f"<unk> remained in {fn} row {row.get('id')}"
            cleaned_rows.append(json.dumps(row, ensure_ascii=False))
        (clean_prep / fn).write_text("\n".join(cleaned_rows) + "\n", encoding="utf-8")
        print(f"cleaned {fn}: {len(cleaned_rows)} rows, removed {removed} <unk> marker(s)", flush=True)


def install_k2():
    """Install the precompiled k2 wheel matching this kernel's torch+CUDA+CPython."""
    import requests
    import torch

    cp = f"cp{sys.version_info.major}{sys.version_info.minor}"
    tmaj_min = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    cuda_ver = torch.version.cuda or ""
    print(f"k2 wheel search: {cp} torch{tmaj_min} cuda{cuda_ver} (torch={torch.__version__})", flush=True)
    html = requests.get("https://k2-fsa.github.io/k2/cuda.html", timeout=120).text
    links = [
        l for l in re.findall(r'href="([^"]+\.whl)"', html)
        if cp in l and f"torch{tmaj_min}" in l
    ]
    exact = [l for l in links if f"+cuda{cuda_ver}." in l]
    pool = sorted(exact or links, reverse=True)
    if not pool:
        raise SystemExit(
            f"no precompiled k2 wheel for {cp}/torch{tmaj_min}/cuda{cuda_ver}; "
            "see https://k2-fsa.github.io/k2/installation/pre-compiled-cuda-wheels-linux"
        )
    url = pool[0]
    print(f"k2 wheel: {url}", flush=True)
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "-q", url])


def find_prepared() -> Path:
    for root in (Path("/kaggle/input"), WORK):
        if not root.exists():
            continue
        for cand in root.rglob("transcripts_train.txt"):
            return cand.parent
    raise SystemExit("prepared data not found under /kaggle/input (attach the bn_latn dataset)")


def patch_numba_numpy_support():
    """Patch numba_cuda's numpy_support.py if it references removed numba 0.62+ types.

    Each line is checked independently so partial patches never skip the other.
    """
    import glob

    candidates = glob.glob("/usr/local/lib/python*/dist-packages/numba_cuda/numba/cuda/np/numpy_support.py")
    candidates += glob.glob("/usr/lib/python*/dist-packages/numba_cuda/numba/cuda/np/numpy_support.py")
    for raw_path in candidates:
        path = Path(raw_path)
        content = path.read_text(encoding="utf-8")
        changed = False
        for needle in ('types.NPDatetime: "M8",', 'types.NPTimedelta: "m8",'):
            if needle in content:
                content = content.replace(needle, "")
                changed = True
        if changed:
            path.write_text(content, encoding="utf-8")
            print(f"patched {path} for numba 0.62+ compatibility", flush=True)


def run_preflight(train_dir: Path) -> None:
    """Verify every runtime dependency and CUDA kernel path BEFORE training."""
    print("=== fail-fast preflight ===", flush=True)
    # 1. Core imports + lhotse version + k2 + CUDA
    run([
        sys.executable, "-c",
        "import torch, k2, _k2, icefall, lhotse, sentencepiece, safetensors, numba; "
        "from numba import cuda; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "assert lhotse.__version__.startswith('1.'), f'Expected lhotse 1.x, got {lhotse.__version__}'; "
        "print('torch', torch.__version__, 'cap', torch.cuda.get_device_capability(0), "
        "'bf16_hw', torch.cuda.is_bf16_supported()); "
        "print('lhotse', lhotse.__version__, 'numba', numba.__version__, "
        "'k2', getattr(k2, '__version__', getattr(k2, '__dev_version__', 'ok')))"
    ])
    # 2. Prove numba.cuda can actually JIT-compile and launch a kernel on this CUDA version
    run([
        sys.executable, "-c",
        "import numpy as np\n"
        "from numba import cuda\n"
        "@cuda.jit\n"
        "def add1(a):\n"
        "    i = cuda.grid(1)\n"
        "    if i < a.size:\n"
        "        a[i] += 1\n"
        "x = cuda.to_device(np.zeros(8, dtype=np.float32))\n"
        "add1[1, 8](x)\n"
        "res = x.copy_to_host()\n"
        "assert float(res.sum()) == 8.0, f'bad kernel result: {res}'\n"
        "print('numba.cuda JIT kernel smoke test OK')\n"
    ])
    # 3. Verify trainer and exporter modules import cleanly
    run([
        sys.executable, "-c",
        f"import sys; "
        f"sys.path.insert(0, '{WORK / 'icefall'}'); "
        f"sys.path.insert(0, '{train_dir / 'zapformer_v10'}'); "
        f"sys.path.insert(0, '{train_dir / 'support'}'); "
        f"sys.path.insert(0, '{train_dir / 'support' / 'tdt'}'); "
        f"import train, export_tzf_zapformer; "
        f"print('trainer + exporter imports OK')"
    ])


def configure_recipe(recipe: dict, tok_size: int) -> dict:
    """Adapt upstream zapformer_c6.json for tokenizer size and T4 compatibility."""
    out = json.loads(json.dumps(recipe))
    out["tokenizer_size"] = tok_size
    # Tesla T4 (sm_75) does not support native bf16; zapformer_v10/train.py
    # asserts torch.cuda.is_bf16_supported() when use-bf16=1. Use fp16 AMP.
    out["args"]["use-bf16"] = 0
    out["args"]["use-fp16"] = 1
    return out


def main():
    print("=== environment ===", flush=True)
    run("nvidia-smi || true", check=False)
    run([
        sys.executable, "-c",
        "import torch; print(torch.__version__, torch.cuda.is_available(), "
        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', "
        "torch.cuda.get_device_capability(0) if torch.cuda.is_available() else '-')"
    ])

    prepared = find_prepared()
    print(f"prepared data: {prepared}", flush=True)
    stats = json.loads((prepared / "stats.json").read_text(encoding="utf-8")) if (prepared / "stats.json").exists() else {}
    train_hours = float(stats.get("splits", {}).get("train", {}).get("hours", 0) or 0)
    if train_hours <= 0:
        import soundfile as sf
        tot = 0.0
        for line in (prepared / "train.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                tot += sf.info(str(prepared / row["audio"])).duration
        train_hours = tot / 3600.0

    sched = compute_schedule(train_hours, MAX_DURATION, SAVE_EVERY, QAT_STEPS)
    print(f"train hours={train_hours:.2f} -> schedule={sched}", flush=True)

    print("=== download upstream ===", flush=True)
    if not (UPSTREAM / "train/run.py").exists():
        run([
            sys.executable, "-c",
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id='TelegramMessenger/TinyASR', repo_type='model', "
            f"local_dir='{UPSTREAM}', allow_patterns=['train/*','checkpoints/float32/bn/*',"
            f"'checkpoints/manifest.json','models/silero_vad.onnx.gz'])"
        ])
    train_dir = UPSTREAM / "train"

    print("=== install training deps ===", flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", "-r", str(train_dir / "requirements.txt"),
         "huggingface_hub", "sentencepiece", "safetensors"])
    # Upstream trainer checkpointing uses lhotse 1.x sampler semantics;
    # --no-deps prevents lhotse from upgrading torch past k2's prebuilt wheel.
    run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", "lhotse==1.33.0"])
    # CUDA 13.0 requires numba>=0.62 for nvJitLink compatibility.
    run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "numba>=0.62"])
    patch_numba_numpy_support()

    if not (WORK / "icefall").exists():
        run(["git", "clone", "--depth", "1", "https://github.com/k2-fsa/icefall.git", str(WORK / "icefall")])
    run([sys.executable, "-m", "pip", "install", "-q", "-e", str(WORK / "icefall"), "--no-deps"])
    run([sys.executable, "-m", "pip", "install", "-q",
         "kaldialign", "kaldifst", "kaldilm", "kaldi-decoder",
         "num2words", "typeguard", "dill", "onnx", "onnxruntime", "pypinyin==0.50.0"])
    install_k2()
    run_preflight(train_dir)

    print("=== clean prepared data ===", flush=True)
    clean_prep = WORK / "prepared_clean"
    prepare_clean_data(prepared, clean_prep)

    print(f"=== tokenizer + recipe (size {TOK_SIZE}) ===", flush=True)
    tok_dir = WORK / "tok" / "bn_latn"
    if not (tok_dir / "bn/tokenizer.model").exists():
        run([
            sys.executable, str(train_dir / "train_tokenizer.py"),
            "--text", str(clean_prep / "transcripts_train.txt"),
            "--output-dir", str(tok_dir / "bn"),
            "--size", str(TOK_SIZE),
        ])
    recipe = configure_recipe(json.loads((train_dir / "recipes/zapformer_c6.json").read_text(encoding="utf-8")), TOK_SIZE)
    recipe_path = WORK / "zapformer_tok500.json"
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")

    print("=== prepare cuts ===", flush=True)
    data_dir = WORK / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / "train.jsonl.gz").exists():
        run([
            sys.executable, str(train_dir / "prepare_cuts.py"),
            "--input", str(clean_prep / "train.jsonl"),
            "--lang", "bn",
            "--out-cuts", str(data_dir / "train.jsonl.gz"),
            "--out-mix", str(data_dir / "mix.json"),
        ])
    if not (data_dir / "valid.jsonl.gz").exists():
        run([
            sys.executable, str(train_dir / "prepare_cuts.py"),
            "--input", str(clean_prep / "valid.jsonl"),
            "--lang", "bn",
            "--out-cuts", str(data_dir / "valid.jsonl.gz"),
        ])
    # lhotse CutSet.mux() asserts >=2 sources; duplicate train cuts 50/50.
    mix_path = data_dir / "mix.json"
    train_cuts = data_dir / "train.jsonl.gz"
    train_cuts_b = data_dir / "train_b.jsonl.gz"
    if not train_cuts_b.exists():
        shutil.copy(train_cuts, train_cuts_b)
    mix_path.write_text(
        json.dumps({str(train_cuts.resolve()): 0.5, str(train_cuts_b.resolve()): 0.5}, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== encoder-only init (asserted census) ===", flush=True)
    from safetensors.torch import load_file
    import torch

    ckpt = UPSTREAM / "checkpoints/float32/bn/model.safetensors"
    state = load_file(str(ckpt))
    census = {}
    for k in state:
        census[k.split(".")[0]] = census.get(k.split(".")[0], 0) + 1
    print("bn tensor census:", census, flush=True)
    assert census.get("encoder", 0) >= 500 and census.get("encoder_embed", 0) >= 10, census
    kept = {k: v for k, v in state.items() if k.startswith(("encoder.", "encoder_embed."))}
    enc_init = WORK / "bn_encoder_init.pt"
    torch.save({"model": kept}, str(enc_init))
    print(f"encoder init: {len(kept)} tensors -> {enc_init}", flush=True)
    del state, kept

    print("=== fine-tune (dry first) ===", flush=True)
    env = {
        **os.environ,
        "EXP_DIR": str(EXP),
        "INIT_CKPT": str(enc_init),
        "TOK_DIR": str(tok_dir),
        "MIX_JSON": str(data_dir / "mix.json"),
        "DEV_CUTS": str(data_dir / "valid.jsonl.gz"),
        "MODEL_LANGS": "bn",
        "GPUS": "0",
        "CONFIG": str(recipe_path),
        "START_STEP": "1000",
        "END_STEP": str(sched["end_step"]),
        "COOLDOWN_STEPS": str(sched["cooldown"]),
        "V5_TOK_SIZE": str(TOK_SIZE),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "ICEFALL_ROOT": str(WORK / "icefall"),
    }
    base_args = (
        f"--partial-init --lr-scale {LR_SCALE} "
        f"--max-duration {MAX_DURATION} --save-every {sched['save_every']}"
    )
    run(f"bash {train_dir / 'finetune.sh'} {base_args} --dry-run", env=env)
    if DRY_RUN:
        print("DRY_RUN=1 -- stopping after dry-run", flush=True)
        return
    if not list(EXP.glob("checkpoint-*.pt")):
        run(f"bash {train_dir / 'finetune.sh'} {base_args}", env=env)

    print("=== soup + QAT + INT4 export ===", flush=True)
    ckpts = sorted(
        EXP.glob("checkpoint-*.pt"),
        key=lambda p: int(re.search(r"checkpoint-(\d+)", p.name).group(1)),
    )
    assert ckpts, f"No checkpoints found in {EXP}"
    soup_steps = [int(re.search(r"checkpoint-(\d+)", p.name).group(1)) for p in ckpts[-4:]]
    start_step = max(soup_steps)
    expected_qat_final = start_step + sched["qat_steps"]
    assert expected_qat_final % sched["save_every"] == 0, (
        f"QAT final step {expected_qat_final} is not a multiple of SAVE_EVERY {sched['save_every']}"
    )
    print(f"soup checkpoints: {soup_steps} -> QAT {start_step}..{expected_qat_final} (save_every={sched['save_every']})", flush=True)

    exports = WORK / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    qat_env = {
        **env,
        "QAT_DIR": str(WORK / "exp" / "bn_latn_qat"),
        "SOUP_CKPTS": ",".join(str(s) for s in soup_steps),
        "QAT_STEPS": str(sched["qat_steps"]),
        "SAVE_EVERY": str(sched["save_every"]),
        "OUT_TZF": str(exports / "bn_latn.tzf.gz"),
    }
    if not (exports / "bn_latn.tzf.gz").exists():
        run(f"bash {train_dir / 'qat_and_export.sh'}", env=qat_env)

    soup_pt = EXP / "avg_float_soup.pt"
    float_tzf = exports / "bn_latn_float.tzf"
    if soup_pt.exists() and not float_tzf.exists():
        run(
            [
                sys.executable, str(train_dir / "export_tzf_zapformer.py"),
                str(soup_pt), str(tok_dir), str(float_tzf),
                "--int4", "0", "--int8", "0", "--tok-size", str(TOK_SIZE),
            ],
            env={**os.environ, "V5_LANGS": "bn", "V5_TOK_SIZE": str(TOK_SIZE)},
        )
    print("exports:", list(exports.iterdir()), flush=True)

    print("=== scoring float + INT4 on gold test ===", flush=True)
    scores = score_models(clean_prep if (clean_prep / "test.jsonl").exists() else prepared, exports)
    (WORK / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print("SCORES:", json.dumps(scores, indent=2), flush=True)


def score_models(prepared: Path, exports: Path) -> dict:
    """Build libtinyasr.so if cargo exists; score float_tzf and int4 tzf."""
    test_rows = [json.loads(l) for l in (prepared / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not test_rows:
        return {"note": "no test rows"}
    so = WORK / "libtinyasr.so"
    if not so.exists() and shutil.which("cargo"):
        src = WORK / "tinyasr_src"
        if not src.exists():
            run(["git", "clone", "--depth", "1", "https://github.com/dkaraush/tinyasr.git", str(src)], check=False)
        cargo_toml = src / "Cargo.toml"
        if cargo_toml.exists():
            txt = cargo_toml.read_text(encoding="utf-8")
            if '"cdylib"' not in txt:
                cargo_toml.write_text(txt.replace('"staticlib"', '"staticlib", "cdylib"'), encoding="utf-8")
            run(["cargo", "build", "--release", "--features", "c-api"], cwd=str(src), check=False)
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
    lib.tinyasr_file_next.argtypes = [C.c_void_p]
    lib.tinyasr_file_next.restype = C.c_char_p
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
        model = lib.tinyasr_load_file(str(tzf).encode("utf-8"), str(vad).encode("utf-8"), err, len(err))
        if not model:
            out[label] = {"error": err.value.decode(errors="replace")}
            continue
        dists = []
        for row in test_rows:
            samples, _rate = sf.read(str(prepared / row["audio"]), dtype="float32", always_2d=True)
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
                    for chunk in json.loads(raw.decode("utf-8")):
                        if chunk.get("text") not in ("\n", "\n\n"):
                            parts.append(chunk["text"])

            step = 16000 * 5
            for i in range(0, len(mono), step):
                part = mono[i : i + step]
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
