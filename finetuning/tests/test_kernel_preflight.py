"""Regression tests preventing syntax, typo, and config bugs in kernel.py and repo."""
import ast
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "finetuning" / "cloud"))

import kernel  # noqa: E402


def _python_files() -> list[Path]:
    files = [ROOT / "app.py", ROOT / "finetuning" / "run_all.py", ROOT / "finetuning" / "cloud" / "kernel.py"]
    files += sorted((ROOT / "finetuning" / "scripts").glob("*.py"))
    files += sorted((ROOT / "finetuning" / "tests").glob("*.py"))
    return [f for f in files if f.exists()]


def test_all_python_and_inline_c_parse():
    checked_inline = 0
    for f in _python_files():
        src = f.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.List) and len(node.elts) >= 3:
                vals = []
                for e in node.elts:
                    if isinstance(e, ast.Constant) and isinstance(e.value, str):
                        vals.append(e.value)
                    elif isinstance(e, ast.JoinedStr):
                        vals.append("".join(p.value if isinstance(p, ast.Constant) else "/tmp/dummy" for p in e.values))
                    else:
                        vals.append(None)
                if vals[1] == "-c" and vals[2] is not None:
                    ast.parse(vals[2], filename=f"{f}:{node.lineno}")
                    checked_inline += 1
    assert checked_inline >= 5, f"Expected >=5 inline -c snippets checked, got {checked_inline}"


def test_no_known_bad_patterns():
    ksrc = (ROOT / "finetuning" / "cloud" / "kernel.py").read_text(encoding="utf-8")
    assert "k2.__version__" not in ksrc, "k2 has no __version__; use getattr(k2, '__version__', ...)"
    assert "icrosoft" not in ksrc, "Stale 'icrosoft' typo must not reappear"
    assert "patch_tokenizer_py" not in ksrc, "Do not bypass train_tokenizer.py unknown-token error"
    assert "from numba import cuda; @" not in ksrc, "Decorator cannot follow ';' on the same line"


def test_schedule_checkpoint_alignment():
    for hrs in (0.5, 5.0, 18.82, 20.6, 50.0):
        s = kernel.compute_schedule(hrs, max_duration=240, save_every=500, qat_steps=1500)
        assert s["steps"] % s["save_every"] == 0, s
        assert s["qat_steps"] % s["save_every"] == 0, s
        assert (s["steps"] + s["qat_steps"]) % s["save_every"] == 0, s
        assert 0 < s["cooldown"] <= s["steps"], s


def test_recipe_uses_fp16_not_bf16():
    r = kernel.configure_recipe({"tokenizer_size": 1024, "args": {"use-bf16": 1}}, tok_size=500)
    assert r["tokenizer_size"] == 500
    assert r["args"]["use-bf16"] == 0
    assert r["args"]["use-fp16"] == 1


def test_clean_data_removes_unk_and_preserves_json():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        dst = Path(td) / "dst"
        (src / "audio").mkdir(parents=True)
        (dst / "audio").mkdir(parents=True)
        (src / "transcripts_train.txt").write_text("dam <unk>3000 tak\nok line\n", encoding="utf-8")
        (src / "train.jsonl").write_text(
            json.dumps({"id": "1", "audio": "audio/1.wav", "text": "dam <unk>3000 tak"}) + "\n",
            encoding="utf-8",
        )
        kernel.prepare_clean_data(src, dst)
        assert "<unk>" not in (dst / "transcripts_train.txt").read_text(encoding="utf-8")
        row = json.loads((dst / "train.jsonl").read_text(encoding="utf-8").strip())
        assert row == {"id": "1", "audio": "audio/1.wav", "text": "dam 3000 tak"}


if __name__ == "__main__":
    test_all_python_and_inline_c_parse()
    test_no_known_bad_patterns()
    test_schedule_checkpoint_alignment()
    test_recipe_uses_fp16_not_bf16()
    test_clean_data_removes_unk_and_preserves_json()
    print("ALL kernel preflight regression tests PASSED!")
