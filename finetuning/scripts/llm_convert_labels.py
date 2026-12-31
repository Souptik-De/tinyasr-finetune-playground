#!/usr/bin/env python3
"""Convert native-script transcript labels into a Track-B form with an LLM.

Input : JSONL rows {"id": ..., "text": "<native transcript>", ...any fields...}
Output: same rows with "text" replaced by the converted form, plus
        "source_text" (original), "track", "converter".

Providers (both OpenAI-compatible Chat Completions):
  - groq: https://api.groq.com/openai/v1, key env GROQ_API_KEY,
    model env GROQ_MODEL (default llama-3.3-70b-versatile).
  - grok: https://api.x.ai/v1, key env XAI_API_KEY (or GROK_API_KEY),
    model env GROK_MODEL (default grok-4.3).
NEVER commit an API key; keys come from the environment / Kaggle Secrets only.
The owner will provide the Groq key after the pipeline is finished.

--mock runs the whole pipeline without network: each label is copied through
flagged converter="mock". Mock output will normally FAIL track validation
(native -> latin) and land in the rejected file; use --allow-invalid only to
smoke-test plumbing locally.

Resumable: ids already present in the output file are skipped on re-runs
(pass --resume). Failed conversions land in <output>.rejected.jsonl.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import TRACKS, validate  # noqa: E402


def read_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def llm_convert(texts, track, model, api_key, base_url):
    import requests

    prompt = (
        f"You convert speech transcripts. Task: {TRACKS[track]['rules']}\n\n"
        "You are given a JSON array of strings. Return ONLY a JSON array of "
        "the same length, in the same order, with each converted string. "
        "No explanations, no markdown fences.\n"
        f"Input: {json.dumps(texts, ensure_ascii=False)}"
    )
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        },
        timeout=180,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    out = json.loads(content)
    if not isinstance(out, list) or len(out) != len(texts) or not all(isinstance(x, str) for x in out):
        raise ValueError(f"LLM returned malformed output: {content[:500]!r}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--track", required=True, choices=sorted(TRACKS))
    p.add_argument("--provider", choices=["groq", "grok", "mock"], default="groq")
    p.add_argument("--model", default=None,
                   help="Default: $GROQ_MODEL (groq) or $GROK_MODEL (grok); see module docstring")
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--limit", type=int, default=0, help="Only convert first N rows (smoke test)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-invalid", action="store_true", help="Write rows failing track validation anyway")
    a = p.parse_args()

    if a.provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        base_url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        model = a.model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        key_hint = "set GROQ_API_KEY in the environment (owner provides it after pipeline completion)"
    elif a.provider == "grok":
        api_key = os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")
        base_url = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
        model = a.model or os.environ.get("GROK_MODEL", "grok-4.3")
        key_hint = "set XAI_API_KEY (or GROK_API_KEY) in the environment"
    else:
        api_key, base_url, model = None, None, None
        key_hint = ""
    if a.provider != "mock" and not api_key:
        p.error(f"No API key for provider {a.provider}: {key_hint}. "
                "Never put the key in this repo. Use --provider mock for a local plumbing test.")

    rows = read_jsonl(a.input)
    if a.limit:
        rows = rows[: a.limit]

    done_ids = set()
    if a.resume and a.output.exists():
        done_ids = {r["id"] for r in read_jsonl(a.output)}
        rows = [r for r in rows if r["id"] not in done_ids]
        print(f"resume: {len(done_ids)} ids already converted, {len(rows)} remaining")

    a.output.parent.mkdir(parents=True, exist_ok=True)
    rejected_path = a.output.with_suffix(a.output.suffix + ".rejected.jsonl")
    n_ok = n_bad = 0
    with a.output.open("a", encoding="utf-8") as fout, rejected_path.open("a", encoding="utf-8") as frej:
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i : i + a.batch_size]
            texts = [r["text"] for r in batch]
            if a.provider == "mock":
                converted, converter = texts, "mock"
            else:
                for attempt in range(4):
                    try:
                        converted = llm_convert(texts, a.track, model, api_key, base_url)
                        converter = f"{a.provider}:{model}"
                        break
                    except Exception as e:  # noqa: BLE001 - retry with backoff, then fail loud
                        if attempt == 3:
                            raise
                        wait = 2**attempt * 2
                        print(f"batch @{i}: {e} -- retry in {wait}s", file=sys.stderr)
                        time.sleep(wait)
            for row, conv in zip(batch, converted):
                ok, reason = validate(conv, a.track)
                out = {**row, "text": conv.strip(), "source_text": row["text"],
                       "track": a.track, "converter": converter}
                if ok or a.allow_invalid:
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_ok += 1
                else:
                    frej.write(json.dumps({**out, "reject_reason": reason}, ensure_ascii=False) + "\n")
                    frej.flush()
                    n_bad += 1
            print(f"{min(i + a.batch_size, len(rows))}/{len(rows)} converted (ok={n_ok} rejected={n_bad})")
    print(f"DONE ok={n_ok} rejected={n_bad} -> {a.output} (rejected: {rejected_path})")


if __name__ == "__main__":
    main()
