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


def speaker_hash(speaker: str, seed: int) -> float:
    """Stable pseudo-random value in [0, 1) for a speaker ID."""
    digest = hashlib.sha256(f"{seed}:{speaker}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_for_speaker(speaker, valid_ratio, test_ratio, seed, has_gold_test=False):
    """Fixed hash-threshold assignment.

    A speaker's split NEVER changes when new speakers are added (unlike
    sorting speakers and slicing the list): test if h < test_ratio, else
    valid if h < test_ratio + valid_ratio, else train. With a separate
    hand-checked gold test set, silver speakers in the test band go to train
    instead -- the silver (LLM-labelled) data must never be its own exam.
    """
    h = speaker_hash(speaker, seed)
    if h < test_ratio:
        return "train" if has_gold_test else "test"
    if h < test_ratio + valid_ratio:
        return "valid"
    return "train"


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
    p.add_argument("--gold-test-manifest", type=Path, default=None,
                   help="Hand-checked manifest whose rows form the test split exclusively. "
                        "Silver rows then split only into train/valid.")
    p.add_argument("--group-field", default="speaker",
                   help="Row field used as the split group (speaker, or channel if the source has one)")
    p.add_argument("--max-hours-per-speaker", type=float, default=0.0,
                   help="Cap audio hours per group/speaker (0 = unlimited); prevents one video dominating")
    a = p.parse_args()

    def load_rows(manifest: Path):
        base = manifest.resolve().parent
        out = []
        for l in manifest.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                r["_audio_path"] = Path(r["audio"]) if Path(r["audio"]).is_absolute() else base / r["audio"]
                out.append(r)
        return out

    def group_of(r):
        return str(r.get(a.group_field) or r.get("speaker") or r["id"])

    rows = load_rows(a.manifest)
    gold_rows = load_rows(a.gold_test_manifest) if a.gold_test_manifest else []
    # No-leakage guarantee: gold IDs and gold groups (speakers/channels) are
    # removed from the silver train/valid pool entirely, even if the same
    # clip/speaker appears in both manifests.
    gold_ids = {str(r["id"]) for r in gold_rows}
    gold_groups = {group_of(r) for r in gold_rows}
    kept, rejected, capped = [], [], []
    capped_hours = {}
    for is_gold, source_rows in ((False, rows), (True, gold_rows)):
        for r in source_rows:
            if not is_gold and (str(r["id"]) in gold_ids or group_of(r) in gold_groups):
                why = "gold id leak" if str(r["id"]) in gold_ids else "gold speaker/group leak"
                rejected.append((r.get("id"), why))
                continue
            ok, reason = validate(r["text"], a.track)
            if not ok:
                rejected.append((r.get("id"), f"transcript: {reason}"))
                continue
            audio_path = r["_audio_path"]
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
            grp = group_of(r)
            if a.max_hours_per_speaker and not is_gold:
                used = capped_hours.get(grp, 0.0)
                if used + dur > a.max_hours_per_speaker * 3600:
                    capped.append((r.get("id"), f"per-speaker hour cap ({grp})"))
                    continue
                capped_hours[grp] = used + dur
            kept.append({**r, "_mono": mono, "_dur": dur, "_is_gold": is_gold, "_group": grp})
    if a.strict and rejected:
        p.error(f"{len(rejected)} invalid rows (strict): {rejected[:5]}")
    if not kept:
        p.error("No rows survived validation/conversion.")

    speakers = {r["_group"] for r in kept}
    has_gold = bool(gold_rows)

    (a.out_dir / "audio").mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "valid": [], "test": []}
    hours = {"train": 0.0, "valid": 0.0, "test": 0.0}
    for r in kept:
        if r["_is_gold"]:
            name = "test"
        else:
            name = split_for_speaker(r["_group"], a.valid_ratio, a.test_ratio, a.seed, has_gold)
        sf.write(str(a.out_dir / "audio" / f"{r['id']}.wav"), r["_mono"], 16000, subtype="PCM_16")
        splits[name].append({"audio": f"audio/{r['id']}.wav", "text": r["text"].strip(), "id": str(r["id"])})
        hours[name] += r["_dur"]
    for name, items in splits.items():
        (a.out_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
    (a.out_dir / "transcripts_train.txt").write_text(
        "\n".join(x["text"] for x in splits["train"]) + "\n", encoding="utf-8")
    stats = {
        "track": a.track, "input_rows": len(rows) + len(gold_rows), "gold_rows": len(gold_rows),
        "kept": len(kept), "rejected": len(rejected), "capped": len(capped),
        "rejected_sample": [{"id": i, "reason": r} for i, r in rejected[:20]],
        "splits": {k: {"rows": len(v), "hours": round(hours[k] / 3600, 3)} for k, v in splits.items()},
        "groups": {"total": len(speakers), "field": a.group_field},
        "split_rule": "stable sha256 hash threshold per group (never shifts as corpus grows)",
    }
    (a.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
