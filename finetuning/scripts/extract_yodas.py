#!/usr/bin/env python3
"""Extract training segments from YODAS v3 (espnet/yodas3.1) -- the corpus
Telegram's TinyASR models were primarily trained on (CC-BY, per-source).

Two steps:
1. segments: download one lang+shard metadata parquet (~10 MB) and explode
   each video's timed caption segments into segments.jsonl rows:
   {id, video_id, shard, start, duration, text(native), speaker(=video_id)}
2. audio: stream the matching ~8.6 GB audio tar over HTTP *without storing
   it*, cut each wanted video's segments with ffmpeg, write 16 kHz mono WAVs
   and a manifest.jsonl {id, audio, text, speaker} ready for
   llm_convert_labels.py -> prepare_dataset.py.

Filters (caption noise control): 0.8-30 s, >=3 words, no bracketed non-speech
markers, native-script share >= 40% of letters (keeps code-mixed captions
whose English words are already in Latin), segments from videos whose
"length" is sane. Speaker = video id, so splits never leak a video across
train/valid/test.

Local testing: --segments-file + --tar-file run step 2 against a local tar
built from small .webm files named "<video_id>.webm".
Only the first shard is touched by default: bn shard 0000 is ~41 metadata
files / ~352 GB of audio in total for bn, hi is far larger -- always sample,
never mirror the whole corpus.
"""
import argparse
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import TRACKS  # noqa: E402

HF = "https://huggingface.co/datasets/espnet/yodas3.1/resolve/main"
_BRACKETED = re.compile(r"\[[^\]]*\]|\(music\)", re.I)


def native_share(text, track_hint_range):
    lo, hi = track_hint_range
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if lo <= c <= hi) / len(letters)


def build_segments(lang, shard, max_videos, min_dur, max_dur, min_words):
    import pandas as pd
    import requests

    url = f"{HF}/data/{lang}/metadata/{shard}.parquet"
    print(f"metadata: {url}")
    cache = Path(tempfile.gettempdir()) / f"yodas_{lang}_{shard}_metadata.parquet"
    if not cache.exists():
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        cache.write_bytes(r.content)
    df = pd.read_parquet(cache)
    rng = TRACKS[f"{lang}_latn"]["range"] if f"{lang}_latn" in TRACKS else ("\u0900", "\u097f")
    rows, videos = [], 0
    for rec in df.to_dict("records"):
        if videos >= max_videos:
            break
        vid = rec["id"]
        try:
            segs = json.loads(rec["transcript"])
        except Exception:
            continue
        kept_for_video = []
        for i, s in enumerate(segs):
            text = (s.get("text") or "").strip()
            dur = float(s.get("duration", 0)) / 1000.0
            start = float(s.get("start", 0)) / 1000.0
            words = len(text.split())
            if not (min_dur <= dur <= max_dur) or words < min_words:
                continue
            if _BRACKETED.search(text) or len(text) < 10:
                continue
            if native_share(text, rng) < 0.4:
                continue
            kept_for_video.append({
                "id": f"yodas-{lang}-{vid}-{i:03d}", "video_id": vid, "shard": shard,
                "start": round(start, 3), "duration": round(dur, 3),
                "text": text, "speaker": vid,
            })
        if kept_for_video:
            rows.extend(kept_for_video)
            videos += 1
    return rows


def cut_segment(webm_path: Path, start: float, dur: float, out_wav: Path):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(dur),
         "-i", str(webm_path), "-ac", "1", "-ar", "16000", str(out_wav)],
        check=True,
    )


def extract_audio(segments, out_dir: Path, lang, shard, tar_file=None, max_hours=0.0):
    by_video = {}
    for s in segments:
        by_video.setdefault(s["video_id"], []).append(s)
    wanted = set(by_video)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    done = {s["id"] for s in segments if (out_dir / "audio" / f"{s['id']}.wav").exists()}
    hours = 0.0
    fout = manifest_path.open("a", encoding="utf-8")
    try:
        if tar_file:
            tf = tarfile.open(str(tar_file), "r:*")
            source = tf
        else:
            import requests
            url = f"{HF}/data/{lang}/audio/{shard}.tar"
            print(f"streaming audio tar (not stored): {url}")
            resp = requests.get(url, stream=True, timeout=300)
            resp.raise_for_status()
            source = tarfile.open(fileobj=resp.raw, mode="r|*")
        with source as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".webm"):
                    continue
                vid = Path(member.name).stem
                if vid not in wanted:
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
                    tmp.write(f.read())
                    tmp_path = Path(tmp.name)
                try:
                    for s in by_video[vid]:
                        if s["id"] in done:
                            continue
                        out_wav = out_dir / "audio" / f"{s['id']}.wav"
                        try:
                            cut_segment(tmp_path, s["start"], s["duration"], out_wav)
                        except subprocess.CalledProcessError as e:
                            print(f"skip {s['id']}: ffmpeg failed", file=sys.stderr)
                            continue
                        hours += s["duration"]
                        fout.write(json.dumps(
                            {"id": s["id"], "audio": f"audio/{s['id']}.wav",
                             "text": s["text"], "speaker": vid}, ensure_ascii=False) + "\n")
                        fout.flush()
                        print(f"{s['id']} ({hours/3600:.2f} h) {s['text'][:60]}")
                    wanted.discard(vid)
                finally:
                    tmp_path.unlink(missing_ok=True)
                if not wanted or (max_hours and hours / 3600 >= max_hours):
                    break
    finally:
        fout.close()
    missing = wanted
    if missing:
        print(f"WARNING: {len(missing)} videos not found in tar before stream end: {sorted(missing)[:5]}",
              file=sys.stderr)
    return hours


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", choices=["bn", "hi"], required=True)
    p.add_argument("--shard", default="0000")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-videos", type=int, default=200)
    p.add_argument("--max-hours", type=float, default=0.0, help="Stop audio extraction after N hours (0=all wanted)")
    p.add_argument("--min-duration", type=float, default=0.8)
    p.add_argument("--max-duration", type=float, default=30.0)
    p.add_argument("--min-words", type=int, default=3)
    p.add_argument("--segments-file", type=Path, help="Reuse an existing segments.jsonl (skip metadata download)")
    p.add_argument("--tar-file", type=Path, help="Local tar instead of streaming from HF (testing/small shards)")
    p.add_argument("--metadata-only", action="store_true")
    a = p.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.segments_file:
        segments = [json.loads(l) for l in a.segments_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        segments = build_segments(a.lang, a.shard, a.max_videos, a.min_duration, a.max_duration, a.min_words)
        seg_path = a.out_dir / "segments.jsonl"
        seg_path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in segments), encoding="utf-8")
        total_h = sum(s["duration"] for s in segments) / 3600
        print(f"{len(segments)} segments, {total_h:.2f} h from {len({s['video_id'] for s in segments})} videos -> {seg_path}")
    if a.metadata_only:
        return
    hours = extract_audio(segments, a.out_dir, a.lang, a.shard, a.tar_file, a.max_hours)
    print(f"extracted {hours/3600:.2f} h -> {a.out_dir}/manifest.jsonl")


if __name__ == "__main__":
    main()
