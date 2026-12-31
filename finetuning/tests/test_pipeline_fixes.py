#!/usr/bin/env python3
"""Regression tests for the label-pipeline fixes (owner review 2026-12-31).

Run: python finetuning/tests/test_pipeline_fixes.py   (exit 1 on failure)
Covers: whitelist folding / word-drop rejection, stable hash splits,
gold-leak removal + per-speaker cap plumbing, lexicon entry validation and
punctuation normalization, phrase gap/cap rules, hapax lexicon inclusion.
"""
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "finetuning/scripts"
sys.path.insert(0, str(SCRIPTS))

failures = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f" :: {extra}" if extra else ""))
    if not cond:
        failures.append(name)


from llm_convert_labels import normalize_converted
from tracks import entry_ok, normalize_punct, validate

for src in ["ami \u0986\u099c\u0995\u09c7 office jabo", "ami \u09eb\u09e6\u09e6 taka debo"]:
    norm = normalize_converted(src, "bn_latn")
    ok, _ = validate(norm, "bn_latn")
    check("bug1 unconverted words not deleted", not ok and norm == src, repr(norm))
norm = normalize_converted("ami pr\u0101y a\u1e6d \u0964", "bn_latn")
check("bug1 known diacritics fold", norm == "ami pray at ." and validate(norm, "bn_latn")[0])

check("danda->. latin only", normalize_punct("x\u0964", "bn_latn") == "x."
      and "\u0964" in normalize_punct("\u0986\u09ae\u09bf\u0964", "bn_mix"))
check("curly punct normalized", normalize_punct("\u2018hi\u2019 \u2014 ok\u2026", "bn_latn") == "'hi' - ok...")
check("empty/native lexicon entries rejected",
      not entry_ok("", "bn_latn") and not entry_ok("\u0986\u09ae\u09bf", "bn_latn") and entry_ok("ami", "bn_latn"))

from prepare_dataset import split_for_speaker

big = {f"spk{i}" for i in range(400)}
check("bug2 gold mode has no test band",
      all(split_for_speaker(s, 0.05, 0.05, 42, True) != "test" for s in big))
check("bug2 thresholds populated",
      0 < sum(split_for_speaker(s, 0.05, 0.05, 42) == "test" for s in big) < 80)

from extract_yodas import make_phrases


def seg(start, dur, text):
    return {"start": int(start * 1000), "duration": int(dur * 1000), "text": text, "words": []}


ph = make_phrases([seg(0, 2, "aa bb cc dd"), seg(5, 2, "ee ff gg hh")])
check("never merge across >0.8s gap", len(ph) == 2)
ph = make_phrases([seg(0, 8, "aa bb cc dd ee ff"), seg(8.1, 8, "gg hh ii jj kk ll")])
check("phrases capped at 15s", all(p["duration"] <= 15 for p in ph) and len(ph) == 2)

from apply_lexicon import convert_text

lex = {"\u0986\u09ae\u09bf": "ami", "\u0986\u099c\u0995\u09c7": "ajke"}
out, unknown = convert_text("\u0986\u09ae\u09bf \u0986\u099c\u0995\u09c7 \u09af\u09be\u099a\u09cd\u099b\u09bf", lex)
check("lexicon apply preserves Indic vowel signs", out.startswith("ami ajke ") and unknown == ["\u09af\u09be\u099a\u09cd\u099b\u09bf"], out)

# Integration: gold speaker/id leakage + hapax lexicon inclusion (subprocess)
T = pathlib.Path.home() / "AppData/Local/Temp/tinyasr_pipeline_tests"
if T.exists():
    shutil.rmtree(T)
(T / "raw").mkdir(parents=True)
x = np.sin(2 * np.pi * 220 * np.arange(32000) / 16000).astype(np.float32)
rows = []
for i in range(6):
    sf.write(str(T / f"raw/{i}.wav"), x, 16000)
    rows.append({"id": f"r{i}", "audio": f"raw/{i}.wav", "text": f"ami number {i} bolchi ekhon",
                 "speaker": f"spk{i % 2}"})
(T / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
gold = [{"id": "r0", "audio": "raw/0.wav", "text": "ami number zero bolchi ekhon", "speaker": "spk0"},
        {"id": "g1", "audio": "raw/1.wav", "text": "ami gold test clip ekta", "speaker": "spk0"}]
(T / "gold.jsonl").write_text("\n".join(json.dumps(r) for r in gold), encoding="utf-8")
subprocess.run([sys.executable, str(SCRIPTS / "prepare_dataset.py"), "--manifest", str(T / "manifest.jsonl"),
                "--track", "bn_latn", "--out-dir", str(T / "out"), "--gold-test-manifest", str(T / "gold.jsonl")],
               cwd=str(ROOT), check=True, capture_output=True)
train_ids = [json.loads(l)["id"] for l in (T / "out/train.jsonl").read_text().splitlines() if l.strip()]
test_ids = [json.loads(l)["id"] for l in (T / "out/test.jsonl").read_text().splitlines() if l.strip()]
check("gold ids/speakers removed from train/valid", set(train_ids) == {"r1", "r3", "r5"} and set(test_ids) == {"r0", "g1"},
      f"train={train_ids} test={test_ids}")

native = [{"id": "a", "text": "\u0986\u09ae\u09bf \u098f\u0995\u09ac\u09be\u09b0 \u09ac\u09b2\u09bf"},
          {"id": "b", "text": "\u0986\u09ae\u09bf \u0986\u09ac\u09be\u09b0 \u09ac\u09b2\u09bf \u09ac\u0995\u09cd\u09b0\u09bf\u09df"}]
(T / "native.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in native), encoding="utf-8")
subprocess.run([sys.executable, str(SCRIPTS / "build_lexicon.py"), "--track", "bn_latn", "--provider", "mock",
                "--manifest", str(T / "native.jsonl"), "--lexicon", str(T / "lex.jsonl")],
               cwd=str(ROOT), check=True, capture_output=True)
entries = [json.loads(l) for l in (T / "lex.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
check("words seen once included + converted", len(entries) == 5 and any(e["count"] == 1 for e in entries),
      f"entries={len(entries)}")

print("\nFAILURES:", failures if failures else "none")
sys.exit(1 if failures else 0)
