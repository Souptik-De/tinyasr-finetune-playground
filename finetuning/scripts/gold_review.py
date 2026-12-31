#!/usr/bin/env python3
"""Hand-checked gold set workflow (the test set must never be LLM-labelled).

  export : converted manifest -> review TSV for a human to correct
           columns: id <TAB> audio <TAB> native_source <TAB> romanized_draft
  import : edited TSV -> gold.jsonl {id, audio, text(romanized), speaker,
           source_text} ready for --gold-test-manifest in prepare_dataset.py
           and for score_baseline.py.

The human edits ONLY the last column (and may fix the native column if the
source caption itself was wrong -- import prefers the TSV native text).
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["export", "import"], required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--speakers", default="", help="Comma-separated speaker/video ids to include (export)")
    a = p.parse_args()

    if a.mode == "export":
        keep = set(a.speakers.split(",")) if a.speakers else None
        rows = [json.loads(l) for l in a.input.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = 0
        with a.output.open("w", encoding="utf-8") as f:
            for r in rows:
                if keep and r.get("speaker") not in keep:
                    continue
                native = r.get("source_text", r["text"])
                f.write(f"{r['id']}\t{r['audio']}\t{native}\t{r['text']}\n")
                n += 1
        print(f"exported {n} rows -> {a.output}; edit the LAST column by hand, then --mode import")
        return

    rows = []
    for line in a.input.read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4:
            continue
        rid, audio, native, romanized = parts[0], parts[1], parts[2], parts[3].strip()
        if romanized:
            rows.append({"id": rid, "audio": audio, "text": romanized,
                         "source_text": native, "speaker": rid.split("-")[-2] if rid.count("-") >= 2 else "gold"})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"imported {len(rows)} hand-checked rows -> {a.output}")


if __name__ == "__main__":
    main()
