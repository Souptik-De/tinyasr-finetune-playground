#!/usr/bin/env python3
"""Build the hand-checked-style gold test set from google/fleurs bn_in test.

No human step: FLEURS native transcripts are Romanized per sentence by a
DIFFERENT LLM than the lexicon creator (default openai/gpt-oss-120b vs the
lexicon's qwen/qwen3.8-27b) and every row is labelled label_source="LLM-verified".
This replaces the manual gold_review.py step for bn_latn; the gold set is
independent (FLEURS speakers/clips never appear in YODAS training data) and
prepare_dataset.py --gold-test-manifest consumes it exclusively as test.

FLEURS bn_in test verified: 920 rows, ~3.43 h, columns include
raw_transcription (punctuated native), transcription, num_samples, audio
(embedded bytes dict). Audio is streamed from the parquet in batches --
the file is ~1 GB and is cached under finetuning/data/cache/ (gitignored).
Key from environment only (GROQ_API_KEY / XAI_API_KEY); --provider mock
exists for plumbing tests (mock rows fail validation and are quarantined).
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_convert_labels import llm_convert, normalize_converted  # noqa: E402
from tracks import TRACKS, normalize_punct, validate  # noqa: E402

HF_PARQUET = "https://huggingface.co/api/datasets/google/fleurs/parquet/{cfg}/test/0.parquet"


def download_parquet(cfg: str, cache_dir: Path) -> Path:
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"fleurs_{cfg}_test.parquet"
    if not p.exists():
        url = HF_PARQUET.format(cfg=cfg)
        print(f"downloading {url} (cache: {p})")
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="bn_in", help="FLEURS config (bn_in now; hi_in later)")
    p.add_argument("--track", default="bn_latn", choices=sorted(TRACKS))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=Path("finetuning/data/cache"))
    p.add_argument("--provider", choices=["groq", "grok", "mock"], default="groq")
    p.add_argument("--model", default=None,
                   help="Default openai/gpt-oss-120b (different LLM from lexicon creator qwen)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--romanizer", choices=["llm", "rule"], default="llm",
                   help="llm = per-sentence LLM (default); rule = offline transliterate_bn.py "
                        "(quota fallback, labelled rule-based, not LLM-verified)")
    a = p.parse_args()

    if a.provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        base_url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        model = a.model or os.environ.get("GROQ_MODEL_GOLD", "openai/gpt-oss-120b")
    elif a.provider == "grok":
        api_key = os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")
        base_url = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
        model = a.model or os.environ.get("GROK_MODEL", "grok-4.3")
    else:
        api_key, base_url, model = None, None, "mock"
    if a.romanizer == "llm" and a.provider != "mock" and not api_key:
        p.error("No API key in environment (GROQ_API_KEY or XAI_API_KEY). Use --provider mock for plumbing tests, or --romanizer rule offline.")

    import pyarrow.parquet as pq

    parquet = download_parquet(a.config, a.cache_dir)
    pf = pq.ParquetFile(parquet)
    cols = [c for c in pf.schema_arrow.names if c != "audio"]
    meta = pf.read(columns=cols).to_pylist()
    if a.limit:
        meta = meta[: a.limit]
    wanted = {str(r["id"]) for r in meta}
    by_id = {str(r["id"]): r for r in meta}

    audio_dir = a.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    # Stream audio in batches; write WAVs for wanted ids only.
    pending = []
    for batch in pf.iter_batches(columns=["id", "audio"], batch_size=25):
        if not wanted:
            break
        for row in batch.to_pylist():
            rid = str(row["id"])
            if rid not in wanted:
                continue
            audio = row["audio"] or {}
            data = audio.get("bytes")
            if not data:
                continue
            samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            mono = samples.mean(axis=1).astype("float32")
            assert rate == 16000, rate
            sf.write(str(audio_dir / f"fleurs-{rid}.wav"), mono, rate, subtype="PCM_16")
            pending.append(rid)
            wanted.discard(rid)
    print(f"audio written: {len(pending)}/{len(meta)}")

    rows = []
    for rid in pending:
        r = by_id[rid]
        text = (r.get("raw_transcription") or r.get("transcription") or "").strip()
        if text:
            rows.append({"id": f"fleurs-{a.config}-{rid}", "audio": f"audio/fleurs-{rid}.wav",
                         "text": text, "speaker": f"fleurs-{a.config}"})
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = a.out_dir / "gold.jsonl"
    rej_path = a.out_dir / "gold.rejected.jsonl"
    n_ok = n_bad = 0
    with out_path.open("w", encoding="utf-8") as fout, rej_path.open("w", encoding="utf-8") as frej:
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i : i + a.batch_size]
            texts = [r["text"] for r in batch]
            if a.romanizer == "rule":
                from transliterate_bn import romanize_bn
                converted = [romanize_bn(t) for t in texts]
                converter = "rule:indic-transliteration-KOLKATA+conventions"
            elif a.provider == "mock":
                converted, converter = texts, "mock"
            else:
                for attempt in range(7):
                    try:
                        converted = llm_convert(texts, a.track, model, api_key, base_url)
                        converter = f"{a.provider}:{model}:sentence"
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 6:
                            raise
                        wait = min(60, 5 * 2**attempt)
                        ra = getattr(getattr(e, "response", None), "headers", {}).get("Retry-After")
                        if ra and str(ra).isdigit():
                            wait = max(wait, int(ra))
                        print(f"batch @{i}: {e} -- retry in {wait}s", file=sys.stderr)
                        time.sleep(wait)
            for r, conv in zip(batch, converted):
                conv = normalize_punct(normalize_converted(conv, a.track), a.track)
                ok, reason = validate(conv, a.track)
                if ok and len(conv.split()) < max(1, len(r["text"].split()) - 1):
                    ok, reason = False, "word count dropped (unconverted words deleted?)"
                out = {**r, "text": conv, "source_text": r["text"], "track": a.track,
                       "label_source": "LLM-verified" if a.romanizer == "llm" else "rule-transliteration",
                       "converter": converter}
                if ok:
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                    n_ok += 1
                else:
                    frej.write(json.dumps({**out, "reject_reason": reason}, ensure_ascii=False) + "\n")
                    n_bad += 1
            print(f"{min(i + a.batch_size, len(rows))}/{len(rows)} (ok={n_ok} rejected={n_bad})")
    total = n_ok + n_bad
    print(f"DONE ok={n_ok} rejected={n_bad} ({(n_bad/total*100 if total else 0):.1f}%) -> {out_path}")


if __name__ == "__main__":
    main()
