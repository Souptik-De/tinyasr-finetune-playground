#!/usr/bin/env python3
"""Score the no-training baseline: stock TinyASR (native) + word lexicon.

This is the gate for Track-B training: a fine-tuned bn_latn model must beat
stock-bn-transliterated-by-lexicon on the SAME hand-checked gold set before
training is justified.

Pipeline per gold clip: stock native hypothesis -> apply_lexicon (unknown
native words are kept verbatim and counted) -> Romanized hypothesis.
Metrics: CER/WER vs gold Romanized reference, micro-averaged over clips.
Normalization for scoring: lowercase, collapse whitespace, strip .,?! from
word edges (punctuation is cheap; spelling is what the baseline tests).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_lexicon import convert_text  # noqa: E402
from filter_by_stock import cer  # noqa: E402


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, required=True, help="Hand-checked Romanized manifest {id,audio,text,speaker}")
    p.add_argument("--lexicon", type=Path, required=True)
    p.add_argument("--lang", default="bn")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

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

    tot_cer_d = tot_cer_n = tot_wer_d = tot_wer_n = n_unknown = 0
    results = []
    for r in rows:
        audio = Path(r["audio"])
        if not audio.is_absolute():
            audio = base / audio
        native_hyp, _d, _s = tinyapp.transcribe(str(audio), a.lang, a.beam, "", 1.5, False, a.threads)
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
               "baseline_wer": round(tot_wer_d / tot_wer_n, 4), "unknown_word_types": n_unknown}
    print("BASELINE:", json.dumps(summary))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results), encoding="utf-8")
        print(f"per-clip results -> {a.out}")


if __name__ == "__main__":
    main()
