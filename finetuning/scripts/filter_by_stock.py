#!/usr/bin/env python3
"""Drop YODAS clips whose captions badly disagree with stock TinyASR.

Runs the local stock model (app.py / tinyasr.dll) on each clip in a native
manifest; clips whose caption CER vs the stock hypothesis exceeds the
threshold are quarantined to <output>.dropped.jsonl with their CER. This
removes misaligned/wrong-language/music captions before any LLM conversion
is spent on them. CPU-only, offline; model loads once and is cached by app.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def cer(ref: str, hyp: str) -> float:
    ref, hyp = ref.strip(), hyp.strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    if len(hyp) > 4 * len(ref) + 100:  # runaway guard for tiny refs
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True, help="Native-label JSONL {id,audio,text}")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lang", default="bn", help="Stock model language (bn/hi/en)")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-cer", type=float, default=0.45)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    import app as tinyapp  # repo-root Gradio app module (caches the model)

    base = a.manifest.resolve().parent
    rows = [json.loads(l) for l in a.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    dropped_path = a.output.with_suffix(a.output.suffix + ".dropped.jsonl")
    n_keep = n_drop = 0
    with a.output.open("w", encoding="utf-8") as fout, dropped_path.open("w", encoding="utf-8") as fdrop:
        for i, r in enumerate(rows):
            audio = Path(r["audio"])
            if not audio.is_absolute():
                audio = base / audio
            try:
                hyp, _details, _stats = tinyapp.transcribe(
                    str(audio), a.lang, a.beam, "", 1.5, False, a.threads)
            except Exception as e:  # noqa: BLE001
                hyp = f""
                print(f"{r['id']}: transcribe failed ({e}); treating as drop", file=sys.stderr)
            score = cer(r["text"], hyp)
            if score <= a.max_cer and hyp and hyp != "(No speech recognized)":
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_keep += 1
            else:
                fdrop.write(json.dumps({**r, "stock_text": hyp, "cer": round(score, 3)},
                                       ensure_ascii=False) + "\n")
                n_drop += 1
            if (i + 1) % 25 == 0:
                print(f"{i+1}/{len(rows)} keep={n_keep} drop={n_drop}")
    print(f"DONE keep={n_keep} drop={n_drop} (max_cer={a.max_cer}) -> {a.output}; dropped: {dropped_path}")


if __name__ == "__main__":
    main()
