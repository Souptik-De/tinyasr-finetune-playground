#!/usr/bin/env python3
"""Score the no-training baseline: stock TinyASR (native) + word lexicon.

This is the gate for Track-B training: a fine-tuned bn_latn model must beat
stock-bn-transliterated-by-lexicon on the SAME gold set before training is
justified.

To avoid an artificially weak baseline, native words missing from the
lexicon are ALSO Romanized by an LLM (default qwen/qwen3.8-27b, a different
model from the lexicon creator) -- see --llm-unknown. Pass --no-llm-unknown
to score the pure fixed-lexicon baseline instead.

Pipeline per gold clip: stock native hypothesis -> lexicon (+LLM for
unknowns) -> Romanized hypothesis. Metrics: CER/WER vs gold Romanized
reference, micro-averaged. Normalization for scoring: lowercase, collapse
whitespace, strip .,?! from word edges.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_lexicon import convert_text  # noqa: E402
from build_lexicon import llm_convert_words, provider_setup  # noqa: E402
from filter_by_stock import cer  # noqa: E402
from tracks import entry_ok, normalize_punct  # noqa: E402


def edit_distance(ref_tokens, hyp_tokens) -> int:
    prev = list(range(len(hyp_tokens) + 1))
    for i, rc in enumerate(ref_tokens, 1):
        cur = [i]
        for j, hc in enumerate(hyp_tokens, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1]


def normalize(text: str) -> str:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    return " ".join(w.strip(".,?!\"'") for w in text.split()).strip()


def romanize_unknowns(words, track, provider, model_arg):
    """Romanize unknown native words (LLM by default; offline rule fallback
    with provider='rule'). Returns {native: converted}."""
    if not words:
        return {}
    if provider == "rule":
        from transliterate_bn import romanize_word
        out = {}
        for w in words:
            c = normalize_punct(romanize_word(w).strip(), track)
            if entry_ok(c, track):
                out[w] = c
        return out
    api_key, base_url, model = provider_setup(provider, model_arg)
    if model_arg is None and provider == "groq":
        model = os.environ.get("GROQ_MODEL_UNKNOWN", "qwen/qwen3.8-27b")
    if provider != "mock" and not api_key:
        raise SystemExit("score_baseline --llm-unknown needs GROQ_API_KEY/XAI_API_KEY in env "
                         "(or pass --no-llm-unknown / --unknown-provider mock)")
    out = {}
    words = sorted(words)
    for i in range(0, len(words), 60):
        batch = words[i : i + 60]
        if provider == "mock":
            conv = {w: w for w in batch}
        else:
            for attempt in range(7):
                try:
                    conv = llm_convert_words(batch, track, model, api_key, base_url)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 6:
                        raise
                    wait = min(60, 5 * 2**attempt)
                    ra = getattr(getattr(e, "response", None), "headers", {}).get("Retry-After")
                    if ra and str(ra).isdigit():
                        wait = max(wait, int(ra))
                    print(f"unknowns batch @{i}: {e} -- retry in {wait}s", file=sys.stderr)
                    time.sleep(wait)
        for w, c in conv.items():
            c = normalize_punct(str(c).strip(), track)
            if entry_ok(c, track):
                out[w] = c
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, required=True, help="Gold Romanized manifest {id,audio,text,speaker}")
    p.add_argument("--lexicon", type=Path, required=True)
    p.add_argument("--lang", default="bn")
    p.add_argument("--track", default=None, help="Default: bn_latn for bn, hi_latn for hi")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--llm-unknown", action=argparse.BooleanOptionalAction, default=True,
                   help="Also LLM-romanize words missing from the lexicon (fair baseline)")
    p.add_argument("--unknown-provider", choices=["groq", "grok", "mock", "rule"], default="groq",
                   help="rule = offline transliterate_bn.py fallback (quota-exhaustion path)")
    p.add_argument("--unknown-model", default=None,
                   help="Default qwen/qwen3.8-27b (fast; unknown-word helper)")
    a = p.parse_args()
    track = a.track or ("bn_latn" if a.lang == "bn" else "hi_latn" if a.lang == "hi" else "bn_latn")

    import app as tinyapp

    lexicon = {}
    for l in a.lexicon.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            lexicon[r["native"]] = r["converted"]
    base = a.gold.resolve().parent
    rows = [json.loads(l) for l in a.gold.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]

    # Pass 1: stock hypotheses (cached so unknown-romanization is one LLM sweep).
    hyps = []
    for r in rows:
        audio = Path(r["audio"])
        if not audio.is_absolute():
            audio = base / audio
        native_hyp, _d, _s = tinyapp.transcribe(str(audio), a.lang, a.beam, "", 1.5, False, a.threads)
        hyps.append(native_hyp)

    # Unknowns -> LLM (fair baseline), merged into the lexicon for scoring.
    n_llm_added = 0
    if a.llm_unknown:
        unknown_words = set()
        for hyp in hyps:
            _roman, unknown = convert_text(hyp, lexicon)
            unknown_words.update(unknown)
        if unknown_words:
            extra = romanize_unknowns(unknown_words, track, a.unknown_provider, a.unknown_model)
            lexicon.update(extra)
            n_llm_added = len(extra)
            print(f"LLM romanized {n_llm_added}/{len(unknown_words)} unknown word types")

    tot_cer_d = tot_cer_n = tot_wer_d = tot_wer_n = n_unknown = 0
    results = []
    for r, native_hyp in zip(rows, hyps):
        roman, unknown = convert_text(native_hyp, lexicon)
        n_unknown += len(set(unknown))
        ref_n, hyp_n = normalize(r["text"]), normalize(roman)
        d_cer = edit_distance(list(ref_n.replace(" ", "")), list(hyp_n.replace(" ", "")))
        d_wer = edit_distance(ref_n.split(), hyp_n.split())
        tot_cer_d += d_cer; tot_cer_n += max(1, len(ref_n.replace(" ", "")))
        tot_wer_d += d_wer; tot_wer_n += max(1, len(ref_n.split()))
        results.append({"id": r["id"], "ref": r["text"], "stock_native": native_hyp,
                        "baseline_romanized": roman, "unknown_words": sorted(set(unknown)),
                        "cer": round(d_cer / max(1, len(ref_n.replace(" ", ""))), 3)})
        print(f"{r['id']}: CER={results[-1]['cer']:.3f} unknown={len(set(unknown))} | {roman[:70]}")
    summary = {"clips": len(rows), "baseline_cer": round(tot_cer_d / tot_cer_n, 4),
               "baseline_wer": round(tot_wer_d / tot_wer_n, 4), "unknown_word_types": n_unknown,
               "llm_romanized_unknown_types": n_llm_added, "llm_unknown": bool(a.llm_unknown)}
    print("BASELINE:", json.dumps(summary))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results), encoding="utf-8")
        print(f"per-clip results -> {a.out}")


if __name__ == "__main__":
    main()
