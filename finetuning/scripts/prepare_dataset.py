#!/usr/bin/env python3
"""Validate a converted manifest and build upstream training files.

Input manifest JSONL rows: {"id", "audio", "text", "speaker"?}
  ("audio" resolved relative to the manifest file's directory.)
Output dir:
  train.jsonl / valid.jsonl / test.jsonl   upstream format {audio, text, id}
  transcripts_train.txt                    train texts only (tokenizer input)
  audio/<id>.wav                           16 kHz mono PCM16 for every kept row
  stats.json

Rules: one track convention enforced via tracks.validate; split is
speaker-disjoint (whole speakers go to one split) so validation/test measure
generalization to unseen voices. Audio is passed through soundfile/scipy
resampling; anything soundfile cannot decode is rejected with a count.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import TRACKS, validate  # noqa: E402


def to_16k_mono(path: Path) -> np.ndarray:
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != 16000:
        from math import gcd
        g = gcd(16000, rate)
        mono = resample_poly(mono, 16000 // g, rate // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def assign_speakers(speakers, valid_ratio, test_ratio, seed):
    ordered = sorted(speakers)
    ordered.sort(key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    n = len(ordered)
    n_valid = max(1, round(n * valid_ratio)) if n >= 3 else 0
    n_test = max(1, round(n * test_ratio)) if n >= 3 else 0
    test = set(ordered[:n_test])
    valid = set(ordered[n_test : n_test + n_valid])
    return valid, test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--track", required=True, choices=sorted(TRACKS))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--valid-ratio", type=float, default=0.05)
    p.add_argument("--test-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-duration", type=float, default=0.5)
    p.add_argument("--max-duration", type=float, default=30.0)
    p.add_argument("--strict", action="store_true", help="Fail instead of dropping invalid rows")
    a = p.parse_args()

    rows = [json.loads(l) for l in a.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    base = a.manifest.resolve().parent
    kept, rejected = [], []
    for r in rows:
        ok, reason = validate(r["text"], a.track)
        if not ok:
            rejected.append((r.get("id"), f"transcript: {reason}"))
            continue
        audio_path = Path(r["audio"])
        if not audio_path.is_absolute():
            audio_path = base / audio_path
        if not audio_path.exists():
            rejected.append((r.get("id"), f"missing audio {audio_path}"))
            continue
        try:
            mono = to_16k_mono(audio_path)
        except Exception as e:  # noqa: BLE001
            rejected.append((r.get("id"), f"decode failed: {e}"))
            continue
        dur = len(mono) / 16000.0
        if not (a.min_duration <= dur <= a.max_duration):
            rejected.append((r.get("id"), f"duration {dur:.2f}s outside limits"))
            continue
        kept.append({**r, "_mono": mono, "_dur": dur})
    if a.strict and rejected:
        p.error(f"{len(rejected)} invalid rows (strict): {rejected[:5]}")
    if not kept:
        p.error("No rows survived validation/conversion.")

    speakers = {r.get("speaker") or r["id"] for r in kept}
    valid_spk, test_spk = assign_speakers(speakers, a.valid_ratio, a.test_ratio, a.seed)

    (a.out_dir / "audio").mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "valid": [], "test": []}
    hours = {"train": 0.0, "valid": 0.0, "test": 0.0}
    for r in kept:
        spk = r.get("speaker") or r["id"]
        name = "valid" if spk in valid_spk else "test" if spk in test_spk else "train"
        sf.write(str(a.out_dir / "audio" / f"{r['id']}.wav"), r["_mono"], 16000, subtype="PCM_16")
        splits[name].append({"audio": f"audio/{r['id']}.wav", "text": r["text"].strip(), "id": str(r["id"])})
        hours[name] += r["_dur"]
    for name, items in splits.items():
        (a.out_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
    (a.out_dir / "transcripts_train.txt").write_text(
        "\n".join(x["text"] for x in splits["train"]) + "\n", encoding="utf-8")
    stats = {
        "track": a.track, "input_rows": len(rows), "kept": len(kept), "rejected": len(rejected),
        "rejected_sample": [{"id": i, "reason": r} for i, r in rejected[:20]],
        "splits": {k: {"rows": len(v), "hours": round(hours[k] / 3600, 3)} for k, v in splits.items()},
        "speakers": {"total": len(speakers), "valid": len(valid_spk), "test": len(test_spk)},
    }
    (a.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
