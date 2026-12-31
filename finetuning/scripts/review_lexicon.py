#!/usr/bin/env python3
"""LLM review pass over a word lexicon (different LLM than the creator).

The lexicon creator is qwen/qwen3.8-27b (build_lexicon.py, fast bulk);
the reviewer defaults to openai/gpt-oss-120b (strongest sampled quality,
used where call count is lower). For each native->converted entry the reviewer
returns a corrected mapping under the track conventions; reviewed entries
(including unchanged ones) are labelled label_source="LLM-verified" with
checked=true and reviewed_by=<model>. Entries the reviewer breaks
(empty/invalid) keep their original conversion and stay unchecked.

Key from environment only. --provider mock = identity review (plumbing).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import TRACKS, entry_ok, normalize_punct  # noqa: E402


def review_batch(pairs, track, model, api_key, base_url, max_tokens=8192):
    import requests

    prompt = (
        f"You review Bengali/Hindi word romanizations. Rules: {TRACKS[track]['rules']}\n\n"
        "You are given a JSON object mapping native words to their current conversion. "
        "Return ONLY a JSON object with the SAME keys mapping to the CORRECTED conversion "
        "(unchanged if already correct). English-origin words must use standard English "
        "spelling. No explanations, no markdown fences.\n"
        f"Input: {json.dumps(pairs, ensure_ascii=False)}"
    )
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.0, "max_completion_tokens": max_tokens},
        timeout=180,
    )
    resp.raise_for_status()
    content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    out = json.loads(content)
    if not isinstance(out, dict):
        raise ValueError(f"reviewer returned non-object: {content[:300]!r}")
    import unicodedata
    return {unicodedata.normalize("NFC", k): v for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lexicon", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--track", required=True, choices=sorted(TRACKS))
    p.add_argument("--provider", choices=["groq", "grok", "mock"], default="groq")
    p.add_argument("--model", default=None,
                   help="Default openai/gpt-oss-120b (different LLM from lexicon creator)")
    p.add_argument("--batch-size", type=int, default=40)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    if a.provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        base_url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        model = a.model or os.environ.get("GROQ_MODEL_REVIEW", "openai/gpt-oss-120b")
    elif a.provider == "grok":
        api_key = os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")
        base_url = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
        model = a.model or os.environ.get("GROK_MODEL", "grok-4.3")
    else:
        api_key, base_url, model = None, None, "mock"
    if a.provider != "mock" and not api_key:
        p.error("No API key in environment (GROQ_API_KEY or XAI_API_KEY). Use --provider mock for plumbing tests.")

    entries = [json.loads(l) for l in a.lexicon.read_text(encoding="utf-8").splitlines() if l.strip()]
    # --limit reviews only the first N entries (lexicon order is frequency
    # descending from build_lexicon, so these are the highest-impact words);
    # ALL entries are still written out, unreviewed ones pass through.
    to_review = entries[: a.limit] if a.limit else entries
    n_changed = n_verified = 0
    for i in range(0, len(to_review), a.batch_size):
        batch = to_review[i : i + a.batch_size]
        pairs = {e["native"]: e["converted"] for e in batch}
        if a.provider == "mock":
            reviewed = pairs
        else:
            for attempt in range(7):
                try:
                    reviewed = review_batch(pairs, a.track, model, api_key, base_url)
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
        for e in batch:
            import unicodedata as _ud
            raw = str(reviewed.get(_ud.normalize("NFC", e["native"]), e["converted"]))
            conv = normalize_punct(raw.strip(), a.track)
            if entry_ok(conv, a.track):
                if conv != e["converted"]:
                    n_changed += 1
                e["converted"] = conv
                e["checked"] = True
                e["label_source"] = "LLM-verified"
                e["reviewed_by"] = f"{a.provider}:{model}"
                n_verified += 1
        print(f"{min(i + a.batch_size, len(to_review))}/{len(to_review)} reviewed (changed={n_changed} verified={n_verified})", flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
    print(f"DONE verified={n_verified}/{len(to_review)} reviewed of {len(entries)} total (changed={n_changed}) -> {a.output}")


if __name__ == "__main__":
    main()
