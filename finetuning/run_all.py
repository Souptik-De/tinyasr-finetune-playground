#!/usr/bin/env python3
"""One-command bn_latn pipeline with resume + gates. No manual steps.

Stages (each writes a .done.json marker under --state-dir and is skipped
on re-runs, so a failure resumes where it stopped):
  extract -> filter -> lexicon -> review -> apply -> gold -> prepare
  -> baseline -> [cloud kaggle]

Gates (stop-and-report conditions):
  * any stage rejects/quarantines >20% of its rows  (--max-reject-ratio)
  * baseline (stock + lexicon [+LLM unknowns]) CER <= --target-cer
    (default 0.05, i.e. in the band of stock TinyASR bn CER 2.6-4.6%):
    training is not justified, stop and report.

API keys are read from the environment only (GROQ_API_KEY / XAI_API_KEY);
their presence is reported as a boolean, values are never printed/committed.

  python finetuning/run_all.py --smoke            # tiny end-to-end proof
  python finetuning/run_all.py                    # 20h extraction scale-up
  python finetuning/run_all.py --cloud kaggle     # + Kaggle training kernel
  python finetuning/run_all.py --force-stage baseline   # redo one stage
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
PY = sys.executable


class GateStop(Exception):
    pass


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(1 for l in p.read_text(encoding="utf-8").splitlines() if l.strip())


def run_cmd(cmd, capture=False):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT.parent), text=True,
                       capture_output=capture)
    if capture:
        sys.stdout.write(r.stdout or "")
        if r.stderr:
            sys.stderr.write(r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"stage command failed ({r.returncode}): {cmd[1] if len(cmd) > 1 else cmd}")
    return r


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.data = a.data_root
        self.state = a.state_dir
        self.state.mkdir(parents=True, exist_ok=True)
        self.extract_dir = self.data / "yodas_bn"
        self.filtered = self.extract_dir / "filtered.jsonl"
        self.lexicon = self.data / "bn_latn_lexicon.jsonl"
        self.lexicon_reviewed = self.data / "bn_latn_lexicon_reviewed.jsonl"
        self.converted = self.extract_dir / "bn_latn_converted.jsonl"
        self.gold_dir = self.data / "gold_fleurs_bn"
        self.gold = self.gold_dir / "gold.jsonl"
        self.prepared = self.data / "bn_latn_prepared"
        self.baseline_out = self.data / "baseline_results.jsonl"

    def stage(self, name, fn):
        marker = self.state / f"{name}.done.json"
        if marker.exists() and self.a.force_stage != name:
            print(f"[skip] {name} (marker {marker.name})")
            return json.loads(marker.read_text())
        print(f"\n=== STAGE {name} ===")
        metrics = fn()
        marker.write_text(json.dumps(metrics, indent=2))
        print(f"[done] {name}: {metrics}")
        return metrics

    def require_key(self, what):
        if self.a.provider in ("mock", "rule"):
            return
        have = bool(os.environ.get("GROQ_API_KEY") or os.environ.get("XAI_API_KEY")
                    or os.environ.get("GROK_API_KEY"))
        print(f"API key for {what} ({self.a.provider}): {'present' if have else 'MISSING'}")
        if not have:
            raise GateStop(f"missing API key in environment for stage '{what}'; set GROQ_API_KEY "
                           "(never commit it) or use --provider mock")

    def gate_ratio(self, stage, bad, total):
        ratio = (bad / total) if total else 0.0
        print(f"gate {stage}: rejected {bad}/{total} = {ratio*100:.1f}% (limit {self.a.max_reject_ratio*100:.0f}%)")
        if ratio > self.a.max_reject_ratio:
            raise GateStop(f"stage '{stage}' rejected {ratio*100:.1f}% of rows (> {self.a.max_reject_ratio*100:.0f}%) -- stopping")

    # ---- stages ---------------------------------------------------------
    def do_extract(self):
        args = [PY, str(SCRIPTS / "extract_yodas.py"), "--lang", "bn", "--shard", "0000",
                "--out-dir", str(self.extract_dir),
                "--max-videos", str(self.a.max_videos), "--max-hours", str(self.a.max_hours)]
        if self.a.max_hours_per_speaker > 0:
            args += ["--max-hours-per-speaker", str(self.a.max_hours_per_speaker)]
        if (self.extract_dir / "manifest.jsonl").exists() and count_lines(self.extract_dir / "manifest.jsonl") > 0 \
                and not self.a.force_stage == "extract":
            # resume inside extract: script skips already-cut wavs via manifest append logic
            pass
        run_cmd(args)
        n = count_lines(self.extract_dir / "manifest.jsonl")
        return {"manifest": str(self.extract_dir / "manifest.jsonl"), "rows": n}

    def do_filter(self):
        if not self.a.stock_filter:
            # Default OFF (evidence 2026-12-31 smoke): per-clip stock-bn
            # filtering rejected 89% of YODAS phrases -- the stock VAD
            # sporadically locks onto far-field/short clips (80/112 dropped
            # clips produced NO stock output at all), while the same path
            # transcribes FLEURS bn near-perfectly and whole YODAS files
            # sporadically. It measures the filter, not caption quality.
            # Caption heuristic filters (extract_yodas) + gold CER remain.
            print("stock filter DISABLED by default (see finetuning/DATA_SOURCES.md evidence); "
                  "pass --stock-filter to enable per-clip CER filtering")
            shutil.copy(self.extract_dir / "manifest.jsonl", self.filtered)
            return {"skipped": True, "reason": "per-clip stock VAD false-rejection measured 89% on YODAS",
                    "rows": count_lines(self.filtered)}
        run_cmd([PY, str(SCRIPTS / "filter_by_stock.py"), "--manifest", str(self.extract_dir / "manifest.jsonl"),
                 "--output", str(self.filtered), "--lang", "bn", "--max-cer", str(self.a.stock_max_cer)])
        total = count_lines(self.extract_dir / "manifest.jsonl")
        dropped = count_lines(self.filtered.with_suffix(".jsonl.dropped.jsonl"))
        self.gate_ratio("filter", dropped, total)
        return {"rows_in": total, "kept": count_lines(self.filtered), "dropped": dropped}

    def do_lexicon(self):
        self.require_key("lexicon")
        run_cmd([PY, str(SCRIPTS / "build_lexicon.py"), "--track", "bn_latn", "--provider", self.a.provider,
                 "--manifest", str(self.filtered), "--lexicon", str(self.lexicon),
                 "--batch-size", str(self.a.lexicon_batch)])
        n = count_lines(self.lexicon)
        return {"lexicon": str(self.lexicon), "entries": n}

    def do_review(self):
        if self.a.skip_review or self.a.provider == "rule":
            shutil.copy(self.lexicon, self.lexicon_reviewed)
            why = "--skip-review" if self.a.skip_review else "--provider rule (offline)"
            print(f"review SKIPPED ({why}): using creator lexicon as-is")
            return {"lexicon_reviewed": str(self.lexicon_reviewed), "skipped": True,
                    "entries": count_lines(self.lexicon_reviewed)}
        self.require_key("lexicon review")
        cmd = [PY, str(SCRIPTS / "review_lexicon.py"), "--track", "bn_latn", "--provider", self.a.provider,
               "--lexicon", str(self.lexicon), "--output", str(self.lexicon_reviewed),
               "--batch-size", "25"]
        if self.a.review_limit:
            cmd += ["--limit", str(self.a.review_limit)]
        run_cmd(cmd)
        return {"lexicon_reviewed": str(self.lexicon_reviewed), "entries": count_lines(self.lexicon_reviewed),
                "review_limit": self.a.review_limit}

    def do_apply(self):
        run_cmd([PY, str(SCRIPTS / "apply_lexicon.py"), "--track", "bn_latn",
                 "--input", str(self.filtered), "--lexicon", str(self.lexicon_reviewed),
                 "--output", str(self.converted)])
        total = count_lines(self.filtered)
        unknown = count_lines(self.converted.with_suffix(".jsonl.unknown.jsonl"))
        self.gate_ratio("apply_lexicon", unknown, total)
        return {"rows_in": total, "converted": count_lines(self.converted), "unknown_quarantined": unknown}

    def do_gold(self):
        if self.a.gold_romanizer == "llm":
            self.require_key("gold romanization")
        gold_provider = "groq" if self.a.provider == "rule" else self.a.provider
        cmd = [PY, str(SCRIPTS / "build_gold_fleurs.py"), "--config", "bn_in", "--track", "bn_latn",
               "--out-dir", str(self.gold_dir), "--provider", gold_provider, "--batch-size", "10",
               "--romanizer", self.a.gold_romanizer]
        if self.a.gold_limit:
            cmd += ["--limit", str(self.a.gold_limit)]
        run_cmd(cmd)
        ok = count_lines(self.gold)
        bad = count_lines(self.gold_dir / "gold.rejected.jsonl")
        self.gate_ratio("gold", bad, ok + bad)
        return {"gold": str(self.gold), "rows": ok, "rejected": bad}

    def do_prepare(self):
        cmd = [PY, str(SCRIPTS / "prepare_dataset.py"), "--track", "bn_latn",
               "--manifest", str(self.converted), "--out-dir", str(self.prepared),
               "--gold-test-manifest", str(self.gold)]
        if self.a.max_hours_per_speaker:
            cmd += ["--max-hours-per-speaker", str(self.a.max_hours_per_speaker)]
        run_cmd(cmd)
        stats = json.loads((self.prepared / "stats.json").read_text())
        self.gate_ratio("prepare", stats["rejected"], stats["input_rows"])
        return {"stats": stats}

    def do_baseline(self):
        unknown_provider = "rule" if (self.a.gold_romanizer == "rule" or self.a.provider == "rule") else self.a.provider
        if unknown_provider != "rule":
            self.require_key("baseline LLM unknowns")
        cmd = [PY, str(SCRIPTS / "score_baseline.py"), "--gold", str(self.gold),
               "--lexicon", str(self.lexicon_reviewed), "--lang", "bn", "--track", "bn_latn",
               "--out", str(self.baseline_out), "--unknown-provider", unknown_provider]
        if self.a.gold_limit:
            cmd += ["--limit", str(self.a.gold_limit)]
        r = run_cmd(cmd, capture=True)
        m = re.search(r'"baseline_cer":\s*([0-9.]+)', r.stdout or "")
        cer = float(m.group(1)) if m else None
        print(f"baseline CER={cer} (target <= {self.a.target_cer})")
        if cer is not None and cer <= self.a.target_cer:
            raise GateStop(f"baseline stock+lexicon CER={cer:.4f} already meets target "
                           f"{self.a.target_cer} (stock TinyASR bn band 0.026-0.046) -- "
                           f"training not justified; stopping to report")
        return {"baseline_cer": cer, "results": str(self.baseline_out)}

    def do_cloud(self):
        if self.a.cloud != "kaggle":
            return {"skipped": True}
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        username = None
        if kaggle_json.exists():
            username = json.loads(kaggle_json.read_text()).get("username")
        if not username:
            raise GateStop("kaggle.json not found at ~/.kaggle/kaggle.json (username unreadable)")
        slug = f"{username}/tinyasr-bn-latn-data"
        kernel_slug = f"{username}/tinyasr-bn-latn"
        upload = self.data / "bn_latn_upload"
        prepared_dst = upload / "prepared"
        if prepared_dst.exists():
            shutil.rmtree(prepared_dst)
        shutil.copytree(self.prepared, prepared_dst)
        ds_meta = {"title": "tinyasr-bn-latn-data", "id": slug,
                   "licenses": [{"name": "CC0-1.0"}]}
        (upload / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2))
        kaggle = str(Path(sys.executable).with_name("kaggle.exe")) if os.name == "nt" \
            else shutil.which("kaggle") or "kaggle"
        print(f"kaggle dataset: {slug} (staging {upload})")
        r = subprocess.run([kaggle, "datasets", "create", "-p", str(upload), "-r", "zip"])
        if r.returncode != 0:
            rv = subprocess.run([kaggle, "datasets", "version", "-p", str(upload), "-r", "zip", "-m", "bn_latn update"])
            if rv.returncode != 0:
                raise GateStop(f"kaggle dataset upload failed (exit {rv.returncode})")
        # Kaggle takes ~1-3 min after upload to index a new/updated dataset;
        # pushing the kernel before status=="ready" silently drops dataset_sources.
        for _ in range(30):
            st = subprocess.run([kaggle, "datasets", "status", slug], capture_output=True, text=True)
            if st.returncode == 0 and "ready" in (st.stdout or "").lower():
                print(f"dataset {slug} is ready")
                break
            print(f"waiting for dataset {slug} to finish processing...")
            time.sleep(20)
        else:
            raise GateStop(f"kaggle dataset {slug} did not become ready in time")
        staging = self.data / "kernel_staging"
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(ROOT / "cloud", staging)
        meta = json.loads((staging / "kernel-metadata.json").read_text())
        meta["id"] = kernel_slug
        meta["dataset_sources"] = [slug]
        (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=4))
        print(f"pushing kernel {kernel_slug} ...")
        subprocess.run([kaggle, "kernels", "push", "-p", str(staging)], check=True)
        deadline = time.time() + self.a.cloud_timeout * 60
        while time.time() < deadline:
            out = subprocess.run([kaggle, "kernels", "status", kernel_slug],
                                 capture_output=True, text=True).stdout
            print(out.strip()[-200:])
            if "COMPLETE" in out:
                break
            if "ERROR" in out:
                raise GateStop(f"kaggle kernel errored: {out[-500:]}")
            time.sleep(60)
        outdir = self.data / "kernel_output"
        subprocess.run([kaggle, "kernels", "output", kernel_slug, "-p", str(outdir)], check=False)
        return {"kernel": kernel_slug, "dataset": slug, "output_dir": str(outdir)}

    def run(self):
        print(f"bn_latn pipeline | smoke={self.a.smoke} provider={self.a.provider} "
              f"extract=({self.a.max_videos} videos, {self.a.max_hours}h) gold_limit={self.a.gold_limit or 'all'}")
        print(f"API key present: {bool(os.environ.get('GROQ_API_KEY') or os.environ.get('XAI_API_KEY') or os.environ.get('GROK_API_KEY'))} (value never printed)")
        self.stage("extract", self.do_extract)
        self.stage("filter", self.do_filter)
        self.stage("lexicon", self.do_lexicon)
        self.stage("review", self.do_review)
        self.stage("apply", self.do_apply)
        self.stage("gold", self.do_gold)
        self.stage("prepare", self.do_prepare)
        self.stage("baseline", self.do_baseline)
        m = self.stage("cloud", self.do_cloud)
        print(f"\nPIPELINE COMPLETE: {m}")
        print(f"prepared: {self.prepared} | gold: {self.gold} | baseline: {self.baseline_out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Tiny end-to-end proof (3 videos, 90 gold clips)")
    p.add_argument("--provider", choices=["groq", "grok", "rule", "mock"], default="groq")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--state-dir", type=Path, default=None)
    p.add_argument("--max-videos", type=int, default=0)
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--gold-limit", type=int, default=0)
    p.add_argument("--lexicon-batch", type=int, default=60,
                   help="Words per LLM call (qwen creator default; 120b reviewer uses 25)")
    p.add_argument("--stock-max-cer", type=float, default=0.45)
    p.add_argument("--max-hours-per-speaker", type=float, default=-1.0)
    p.add_argument("--gold-romanizer", choices=["llm", "rule"], default="llm",
                   help="llm = per-sentence LLM gold; rule = offline transliterator (quota fallback, labelled rule-based)")
    p.add_argument("--skip-review", action="store_true",
                   help="Skip LLM lexicon review (earlier full review changed only 1.2% of entries)")
    p.add_argument("--review-limit", type=int, default=200,
                   help="Review only the N most frequent lexicon entries (0=all)")
    p.add_argument("--stock-filter", action="store_true",
                   help="Enable per-clip stock CER filter (default off; measured 89% false rejection on YODAS short far-field clips)")
    p.add_argument("--max-reject-ratio", type=float, default=0.20)
    p.add_argument("--target-cer", type=float, default=0.05,
                   help="Stop if baseline CER <= this (stock TinyASR bn: 0.026 CV / 0.046 FLEURS)")
    p.add_argument("--cloud", choices=["none", "kaggle"], default="none")
    p.add_argument("--cloud-timeout", type=int, default=240, help="Minutes to poll kernel")
    p.add_argument("--force-stage", default="", help="Redo this stage even if its marker exists")
    a = p.parse_args()
    if a.state_dir is None:
        a.state_dir = a.data_root / ("run_all_smoke" if a.smoke else "run_all")
    if a.smoke:
        if not a.max_videos:
            a.max_videos = 3
        if not a.max_hours:
            a.max_hours = 0.25
        if not a.gold_limit:
            a.gold_limit = 90
        if a.max_hours_per_speaker < 0:
            a.max_hours_per_speaker = 0.0
    else:
        if not a.max_videos:
            a.max_videos = 400
        if not a.max_hours:
            a.max_hours = 20.0
        if a.max_hours_per_speaker < 0:
            a.max_hours_per_speaker = 1.0
    try:
        Pipeline(a).run()
    except GateStop as e:
        print(f"\nSTOP (gate): {e}")
        print(f"state/resume markers: {a.state_dir}")
        sys.exit(3)


if __name__ == "__main__":
    main()
