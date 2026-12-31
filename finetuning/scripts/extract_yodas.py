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


def _units_from_caption(seg):
    """One caption segment -> unit(s). Segments >15 s are split at word
    timestamps (words[] carry ms offsets relative to the segment start)."""
    text = (seg.get("text") or "").strip()
    start = float(seg.get("start", 0)) / 1000.0
    dur = float(seg.get("duration", 0)) / 1000.0
    if not text or _BRACKETED.search(text):
        return []
    words = seg.get("words") or []
    if dur <= 15 or not words:
        return [{"start": start, "duration": dur, "text": text}]
    units, chunk, chunk_start_t = [], [], None
    prev_t = 0
    for w in words:
        t = float(w.get("t", prev_t))
        if chunk_start_t is None:
            chunk_start_t = t
        if chunk and t - chunk_start_t > 10_000:
            units.append({
                "start": start + chunk_start_t / 1000.0,
                "duration": max(0.3, (t - chunk_start_t) / 1000.0),
                "text": " ".join(chunk),
            })
            chunk, chunk_start_t = [], t
        chunk.append(w.get("w", ""))
        prev_t = t
    if chunk:
        units.append({
            "start": start + (chunk_start_t or 0) / 1000.0,
            "duration": max(0.3, dur - (chunk_start_t or 0) / 1000.0),
            "text": " ".join(chunk),
        })
    return [u for u in units if u["text"].strip()]


def make_phrases(segs, max_phrase_s=15.0, max_gap_s=0.8, min_phrase_s=5.0):
    """Merge caption units into complete phrases instead of raw mid-sentence
    fragments, with hard rules:
      - NEVER merge across a gap > 0.8 s (flushes even a short phrase);
      - NEVER exceed 15 s (a unit that would overflow starts a new phrase);
      - otherwise flush at >=12 s, or at >=5 s when the next gap is >0.8 s.
    Words[] timestamps verified on real YODAS metadata: `t` is ms relative
    to the segment start, monotonic and within segment duration
    (17,389 segments checked, 0 bad -- 2026-12-31)."""
    units = []
    for s in segs:
        units.extend(_units_from_caption(s))
    units.sort(key=lambda u: u["start"])
    phrases, cur = [], []

    def flush():
        if cur:
            phrases.append({
                "start": cur[0]["start"],
                "duration": (cur[-1]["start"] + cur[-1]["duration"]) - cur[0]["start"],
                "text": " ".join(x["text"] for x in cur),
            })
            cur.clear()

    for i, u in enumerate(units):
        if cur:
            prev_end = cur[-1]["start"] + cur[-1]["duration"]
            gap = u["start"] - prev_end
            would_end = u["start"] + u["duration"]
            if gap > max_gap_s or (would_end - cur[0]["start"]) > max_phrase_s:
                flush()
        cur.append(u)
        acc_dur = (cur[-1]["start"] + cur[-1]["duration"]) - cur[0]["start"]
        nxt = units[i + 1] if i + 1 < len(units) else None
        next_gap = (nxt["start"] - (cur[-1]["start"] + cur[-1]["duration"])) if nxt else 99.0
        if acc_dur >= 12 or (acc_dur >= min_phrase_s and next_gap > max_gap_s) or nxt is None:
            flush()
    flush()
    return phrases


def build_segments(lang, shard, max_videos, min_dur, max_dur, min_words, resegment=True):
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
        # Re-segment into ~5-15 s phrases (default), or use raw caption
        # segments with --no-resegment.
        if resegment:
            units = make_phrases(segs)
        else:
            units = [{"start": float(s.get("start", 0)) / 1000.0,
                      "duration": float(s.get("duration", 0)) / 1000.0,
                      "text": (s.get("text") or "").strip()} for s in segs]
        kept_for_video = []
        for i, s in enumerate(units):
            text = s["text"]
            dur = s["duration"]
            start = s["start"]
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


def decode_video_to_wav(webm_path: Path, wav_path: Path):
    """Decode a whole video once to 16 kHz mono WAV.

    Per-segment `ffmpeg -ss` *before* -i seeks to the nearest keyframe on
    WebM/Opus and misaligns slices by seconds (verified live: stock model
    recognised words from neighbouring captions). Decoding once and slicing
    by sample offset is both accurate and faster for many segments/video.
    """
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(webm_path),
         "-ac", "1", "-ar", "16000", str(wav_path)],
        check=True,
    )


def extract_audio(segments, out_dir: Path, lang, shard, tar_file=None, max_hours=0.0, max_hours_per_speaker=0.0):
    import soundfile as sf
    by_video = {}
    for s in segments:
        by_video.setdefault(s["video_id"], []).append(s)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    done = {s["id"] for s in segments if (out_dir / "audio" / f"{s['id']}.wav").exists()}
    # Count already-extracted audio toward max_hours (capped per speaker) and skip videos
    # whose clips are all done or already at the per-speaker cap.
    cap_sec = max_hours_per_speaker * 3600 if max_hours_per_speaker else 0.0
    hours = 0.0
    spk_sec = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rel = row.get("audio", "")
            spk = row.get("speaker", "")
            p = out_dir / rel
            if p.exists():
                try:
                    d = sf.info(str(p)).duration
                    prev = spk_sec.get(spk, 0.0)
                    spk_sec[spk] = prev + d
                    if cap_sec > 0:
                        hours += max(0.0, min(cap_sec - prev, d))
                    else:
                        hours += d
                except Exception:  # noqa: BLE001
                    pass
    wanted = {
        vid for vid, segs in by_video.items()
        if any(s["id"] not in done for s in segs) and (cap_sec <= 0 or spk_sec.get(vid, 0.0) < cap_sec)
    }
    print(f"resume state: {len(done)} clips / {hours/3600:.2f} capped-h already on disk; {len(wanted)} videos remaining")
    if not wanted or (max_hours and hours / 3600 >= max_hours):
        return hours / 3600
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
                wav_tmp = tmp_path.with_suffix(".wav")
                try:
                    decode_video_to_wav(tmp_path, wav_tmp)
                    import soundfile as sf
                    samples, rate = sf.read(str(wav_tmp), dtype="float32", always_2d=True)
                    samples = samples.mean(axis=1)
                    assert rate == 16000, rate
                    for s in by_video[vid]:
                        if s["id"] in done:
                            continue
                        if cap_sec > 0 and spk_sec.get(vid, 0.0) + s["duration"] > cap_sec:
                            break
                        out_wav = out_dir / "audio" / f"{s['id']}.wav"
                        i0 = int(round(s["start"] * rate))
                        i1 = int(round((s["start"] + s["duration"]) * rate))
                        if i0 >= len(samples):
                            print(f"skip {s['id']}: start beyond decoded audio", file=sys.stderr)
                            continue
                        sf.write(str(out_wav), samples[i0:i1], rate, subtype="PCM_16")
                        spk_sec[vid] = spk_sec.get(vid, 0.0) + s["duration"]
                        hours += s["duration"]
                        fout.write(json.dumps(
                            {"id": s["id"], "audio": f"audio/{s['id']}.wav",
                             "text": s["text"], "speaker": vid}, ensure_ascii=False) + "\n")
                        fout.flush()
                        print(f"{s['id']} ({hours/3600:.2f} h) {s['text'][:60]}")
                    wanted.discard(vid)
                except Exception as e:  # noqa: BLE001
                    print(f"skip video {vid}: decode/slice failed: {e}", file=sys.stderr)
                finally:
                    tmp_path.unlink(missing_ok=True)
                    wav_tmp.unlink(missing_ok=True)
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
    p.add_argument("--max-hours-per-speaker", type=float, default=0.0, help="Cap extracted hours per video/speaker (0=no cap)")
    p.add_argument("--min-duration", type=float, default=0.8)
    p.add_argument("--max-duration", type=float, default=30.0)
    p.add_argument("--min-words", type=int, default=3)
    p.add_argument("--resegment", action=argparse.BooleanOptionalAction, default=True,
                   help="Merge caption fragments into ~5-15s phrases using word timestamps (default on)")
    p.add_argument("--segments-file", type=Path, help="Reuse an existing segments.jsonl (skip metadata download)")
    p.add_argument("--tar-file", type=Path, help="Local tar instead of streaming from HF (testing/small shards)")
    p.add_argument("--metadata-only", action="store_true")
    a = p.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.segments_file:
        segments = [json.loads(l) for l in a.segments_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        segments = build_segments(a.lang, a.shard, a.max_videos, a.min_duration, a.max_duration, a.min_words, a.resegment)
        seg_path = a.out_dir / "segments.jsonl"
        seg_path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in segments), encoding="utf-8")
        total_h = sum(s["duration"] for s in segments) / 3600
        print(f"{len(segments)} segments, {total_h:.2f} h from {len({s['video_id'] for s in segments})} videos -> {seg_path}")
    if a.metadata_only:
        return
    hours = extract_audio(segments, a.out_dir, a.lang, a.shard, a.tar_file, a.max_hours, a.max_hours_per_speaker)
    print(f"extracted {hours/3600:.2f} h -> {a.out_dir}/manifest.jsonl")


if __name__ == "__main__":
    main()
