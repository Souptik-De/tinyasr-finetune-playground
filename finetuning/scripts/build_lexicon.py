#!/usr/bin/env python3
"""Build a word-level conversion lexicon (the preferred label pipeline).

Why not per-sentence LLM conversion: two LLMs disagreed on the spelling of
89% of converted rows, and per-sentence conversion can silently drop words.
Instead, Romanize each *unique* native word once, hand-check the most
frequent 1-2k entries, then apply the lexicon deterministically in code
(apply_lexicon.py). Unknown words are quarantined, never guessed.

Modes:
  build (default)  manifest -> word freq -> LLM converts top-N words
                   -> lexicon.jsonl {native, converted, count, checked}
  --export-review  lexicon -> TSV (native<TAB>converted<TAB>count) for hand-checking
  --import-review  edited TSV + base lexicon -> merged lexicon (checked=true)

Numbers (ASCII or Bengali digits) and already-Latin words are pass-through
and never enter the lexicon: labels keep numbers exactly as the source
caption has them (the LLM cannot hear the audio).
Provider groq/grok as in llm_convert_labels.py; --provider mock = identity
(plumbing test only). Key from environment only.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import TRACKS, entry_ok, normalize_punct  # noqa: E402

_EDGE_PUNCT = ".,?!'\"()[]…—-:;।«»"
_DIGITS = re.compile(r"^[0-9০-৯]+$")


def core_word(token: str) -> str:
    return token.strip(_EDGE_PUNCT)


def is_passthrough(word: str) -> bool:
    return not word or bool(_DIGITS.match(word)) or all(ord(c) < 128 for c in word)


def word_frequencies(rows):
    counts = Counter()
    for r in rows:
        for tok in r["text"].split():
            w = core_word(tok)
            if not is_passthrough(w):
                counts[w] += 1
    return counts


def llm_convert_words(words, track, model, api_key, base_url, max_tokens=8192):
    import requests

    prompt = (
        f"You romanize/convert single words from speech transcripts. Rules: {TRACKS[track]['rules']}\n\n"
        "You are given a JSON array of single words. Return ONLY a JSON object mapping "
        "each input word to its converted form. No explanations, no markdown fences.\n"
        f"Input: {json.dumps(words, ensure_ascii=False)}"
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
        raise ValueError(f"LLM returned non-object: {content[:300]!r}")
    # Bengali conjuncts/vowel signs can come back in a different Unicode
    # normalization form than the candidate keys -- match on NFC.
    import unicodedata
    return {unicodedata.normalize("NFC", k): v for k, v in out.items()}


def provider_setup(provider, model_arg):
    if provider == "groq":
        # Creator default is Qwen (fast, high Groq limits). gpt-oss-120b was
        # the original creator but exhausts free-tier daily quota on bulk
        # word conversion (measured: 864s Retry-After at ~1k words); it now
        # serves as the lexicon REVIEWER (review_lexicon.py) instead.
        return (os.environ.get("GROQ_API_KEY"),
                os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
                model_arg or os.environ.get("GROQ_MODEL_LEXICON", "qwen/qwen3.8-27b"))
    if provider == "grok":
        return (os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY"),
                os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1"),
                model_arg or os.environ.get("GROK_MODEL", "grok-4.3"))
    return None, None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", required=True, choices=sorted(TRACKS))
    p.add_argument("--manifest", type=Path, help="Native-label JSONL (build mode)")
    p.add_argument("--lexicon", type=Path, help="lexicon.jsonl (build out / review base)")
    p.add_argument("--provider", choices=["groq", "grok", "rule", "mock"], default="groq")
    p.add_argument("--model", default=None)
    p.add_argument("--top-n", type=int, default=0,
                   help="0 = convert ALL unique words (default; owner decision)")
    p.add_argument("--min-count", type=int, default=1,
                   help="Include words seen once by default (owner decision)")
    p.add_argument("--batch-size", type=int, default=60)
    p.add_argument("--export-review", type=Path, help="Write hand-check TSV to this path")
    p.add_argument("--review-top", type=int, default=2000)
    p.add_argument("--import-review", type=Path, help="Edited TSV (native<TAB>converted<TAB>count)")
    a = p.parse_args()

    if a.export_review:
        rows = [json.loads(l) for l in a.lexicon.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows.sort(key=lambda r: -r["count"])
        with a.export_review.open("w", encoding="utf-8") as f:
            for r in rows[: a.review_top]:
                f.write(f"{r['native']}\t{r['converted']}\t{r['count']}\n")
        print(f"review TSV -> {a.export_review} ({min(a.review_top, len(rows))} words)")
        return

    if a.import_review:
        lex = {r["native"]: r for r in
               (json.loads(l) for l in a.lexicon.read_text(encoding="utf-8").splitlines() if l.strip())}
        n = 0
        for line in a.import_review.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 2 or parts[0] not in lex:
                continue
            lex[parts[0]]["converted"] = parts[1].strip()
            lex[parts[0]]["checked"] = True
            n += 1
        out = a.lexicon.with_name(a.lexicon.stem + "_checked.jsonl")
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lex.values()), encoding="utf-8")
        print(f"merged {n} hand-checked entries -> {out}")
        return

    rows = [json.loads(l) for l in a.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = word_frequencies(rows)
    ranked = counts.most_common(a.top_n if a.top_n > 0 else None)
    candidates = [w for w, c in ranked if c >= a.min_count]
    print(f"{len(counts)} unique native words; converting top {len(candidates)} (min_count={a.min_count})")

    api_key, base_url, model = provider_setup(a.provider, a.model)
    if a.provider not in ("mock", "rule") and not api_key:
        p.error("No API key: set GROQ_API_KEY (or XAI_API_KEY) in the environment. "
                "Use --provider mock or --provider rule for offline runs.")

    # Incremental write: entries land on disk per batch, so a rate-limit
    # stall/kill never loses hours of conversions (partial lexicon is usable;
    # re-running overwrites from scratch).
    a.lexicon.parent.mkdir(parents=True, exist_ok=True)
    fout = a.lexicon.open("w", encoding="utf-8")
    import unicodedata
    def nfc(w):
        return unicodedata.normalize("NFC", w)

    converted = {}
    entries, n_invalid = [], 0
    for i in range(0, len(candidates), a.batch_size):
        batch = candidates[i : i + a.batch_size]
        if a.provider == "mock":
            # Placeholder Latin forms (identity would fail entry validation
            # for Latin tracks and mask the hapax-inclusion behaviour).
            converted.update({nfc(w): f"mockword{len(converted) + j}" for j, w in enumerate(batch)})
        elif a.provider == "rule":
            if a.track != "bn_latn":
                raise ValueError(f"--provider rule only supports bn_latn, got {a.track}")
            from transliterate_bn import romanize_word
            converted.update({nfc(w): romanize_word(w) for w in batch})
        else:
            for attempt in range(7):
                try:
                    converted.update(llm_convert_words(batch, a.track, model, api_key, base_url))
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
        for w in batch:
            if nfc(w) not in converted:
                continue
            conv = normalize_punct(converted[nfc(w)].strip(), a.track)
            if not entry_ok(conv, a.track):
                n_invalid += 1
                continue
            conv_tag = "rule:transliterate_bn" if a.provider == "rule" else f"{a.provider}:{model}"
            e = {"native": w, "converted": conv, "count": counts[w],
                 "checked": False, "converter": conv_tag}
            entries.append(e)
            fout.write(json.dumps(e, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"{min(i + a.batch_size, len(candidates))}/{len(candidates)} words (valid entries={len(entries)})", flush=True)
    # Retry pass for words the LLM omitted (key mismatches / dropped keys):
    # smaller batches usually recover them; these are often the most frequent
    # words, so omitting them poisons every row at apply time.
    if a.provider not in ("mock", "rule"):
        missing_retry = [w for w in candidates if nfc(w) not in converted]
        if missing_retry:
            print(f"retrying {len(missing_retry)} omitted words at batch-size 10...")
            for i in range(0, len(missing_retry), 10):
                batch = missing_retry[i : i + 10]
                for attempt in range(7):
                    try:
                        got = llm_convert_words(batch, a.track, model, api_key, base_url)
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 6:
                            raise
                        wait = min(60, 5 * 2**attempt)
                        ra = getattr(getattr(e, "response", None), "headers", {}).get("Retry-After")
                        if ra and str(ra).isdigit():
                            wait = max(wait, int(ra))
                        print(f"retry batch @{i}: {e} -- retry in {wait}s", file=sys.stderr)
                        time.sleep(wait)
                converted.update(got)
                for w in batch:
                    if nfc(w) not in converted:
                        continue
                    conv = normalize_punct(converted[nfc(w)].strip(), a.track)
                    if not entry_ok(conv, a.track):
                        n_invalid += 1
                        continue
                    e = {"native": w, "converted": conv, "count": counts[w],
                         "checked": False, "converter": f"{a.provider}:{model}"}
                    entries.append(e)
                    fout.write(json.dumps(e, ensure_ascii=False) + "\n")
                fout.flush()
    fout.close()
    missing = [w for w in candidates if nfc(w) not in converted]
    if missing:
        print(f"WARNING: LLM returned no conversion for {len(missing)} words (excluded): {missing[:10]}")
    if n_invalid:
        print(f"WARNING: excluded {n_invalid} empty/invalid conversions (words will quarantine at apply time)")
    covered = sum(e["count"] for e in entries)
    total = sum(counts.values())
    print(f"lexicon -> {a.lexicon} ({len(entries)} entries, covers {covered}/{total} native tokens = {covered/total*100:.1f}%)")


if __name__ == "__main__":
    main()
