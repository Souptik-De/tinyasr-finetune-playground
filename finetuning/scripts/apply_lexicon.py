#!/usr/bin/env python3
"""Apply a word lexicon to native-label rows, deterministically.

Token-by-token: punctuation edges are preserved, numbers and already-Latin
words pass through unchanged, every native word must be in the lexicon.
Rows containing unknown native words are quarantined to
<output>.unknown.jsonl (with the unknown words listed) instead of being
silently half-converted -- extend the lexicon, hand-check, and re-run.
(--allow-unknown keeps unknown words as-is and flags the row; for baselines
only, never for training labels.)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lexicon import _EDGE_PUNCT, is_passthrough  # noqa: E402
from tracks import TRACKS, entry_ok, normalize_punct, validate  # noqa: E402


def convert_token(token: str, lexicon: dict, unknown: list) -> str:
    # NOTE: do NOT use a \W regex here -- Indic vowel signs are combining
    # marks that Python's \W treats as non-word, which would eat them.
    # Explicit punctuation-edge stripping is the correct approach.
    stripped = token.strip(_EDGE_PUNCT)
    pre_len = len(token) - len(token.lstrip(_EDGE_PUNCT))
    post_len = len(token) - len(token.rstrip(_EDGE_PUNCT)) if stripped else 0
    pre = token[:pre_len]
    post = token[len(token) - post_len:] if post_len else ""
    core = stripped
    if is_passthrough(core):
        return token
    if core in lexicon:
        return f"{pre}{lexicon[core]}{post}"
    unknown.append(core)
    return token


def convert_text(text: str, lexicon: dict):
    unknown = []
    out = " ".join(convert_token(t, lexicon, unknown) for t in text.split())
    return out, unknown


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--lexicon", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--track", required=True, choices=sorted(TRACKS))
    p.add_argument("--allow-unknown", action="store_true")
    a = p.parse_args()

    lexicon = {}
    n_rejected_entries = 0
    for l in a.lexicon.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        converted = normalize_punct(str(r.get("converted", "")), a.track)
        if not entry_ok(converted, a.track):
            n_rejected_entries += 1
            continue
        lexicon[r["native"]] = converted
    if n_rejected_entries:
        print(f"rejected {n_rejected_entries} empty/invalid lexicon entries (words using them will be quarantined)")
    if not lexicon:
        p.error("Lexicon has no valid entries after normalization/validation")
    rows = [json.loads(l) for l in a.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    unknown_path = a.output.with_suffix(a.output.suffix + ".unknown.jsonl")
    n_ok = n_bad = 0
    with a.output.open("w", encoding="utf-8") as fout, unknown_path.open("w", encoding="utf-8") as funk:
        for r in rows:
            conv, unknown = convert_text(r["text"], lexicon)
            conv = normalize_punct(conv, a.track)
            ok, reason = validate(conv, a.track)
            out = {**r, "text": conv, "source_text": r["text"], "track": a.track,
                   "converter": "lexicon"}
            if unknown and not a.allow_unknown:
                funk.write(json.dumps({**out, "unknown_words": sorted(set(unknown))}, ensure_ascii=False) + "\n")
                n_bad += 1
            elif ok or a.allow_unknown:
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                n_ok += 1
            else:
                funk.write(json.dumps({**out, "unknown_words": sorted(set(unknown)),
                                       "reject_reason": reason}, ensure_ascii=False) + "\n")
                n_bad += 1
    print(f"DONE ok={n_ok} quarantined={n_bad} -> {a.output} (unknown: {unknown_path})")


if __name__ == "__main__":
    main()
