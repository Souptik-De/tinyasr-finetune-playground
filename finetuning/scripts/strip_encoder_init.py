#!/usr/bin/env python3
"""Strip a stock TinyASR checkpoint down to encoder-only weights.

For Track-B models the tokenizer changes completely (e.g. Bengali script ->
Romanized Latin), so token ids are remapped: the shipped decoder/joiner
embeddings no longer mean anything and must NOT be loaded. The acoustic
encoder is script-agnostic and transfers. Upstream trainers load v5-init
tensors whose shape matches, so saving only encoder* tensors gives a clean
encoder-only partial init (decoder/joiner start fresh).

Usage (on the GPU machine):
  python strip_encoder_init.py \
    --input checkpoints/float32/bn/model.safetensors \
    --output work/bn_encoder_init.pt
Then: finetune with --partial-init and INIT_CKPT=<output>.
"""
import argparse
from collections import Counter
from pathlib import Path


def load_state(path: Path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    import torch
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    return obj.get("model", obj)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--keep-prefixes", default="encoder.,encoder_embed.",
                   help="Comma-separated tensor prefixes to keep")
    a = p.parse_args()

    prefixes = tuple(a.keep_prefixes.split(","))
    state = load_state(a.input)
    top_level = Counter(k.split(".")[0] for k in state)
    # Verified against upstream HF headers (2026-12-31):
    #   bn Zapformer: encoder=538, encoder_embed=14, decoder=8, joiner=8 (574 total)
    #   hi Zipformer: encoder=761, encoder_embed=16, decoder=8, joiner=8 (795 total)
    # If a future checkpoint renames modules, fail loud instead of exporting
    # an empty/wrong init that training would silently start from scratch.
    if top_level.get("encoder", 0) == 0 or top_level.get("encoder_embed", 0) == 0:
        raise SystemExit(f"Checkpoint {a.input} has no encoder./encoder_embed. tensors; "
                         f"top-level modules: {dict(top_level)}. Refusing to strip.")
    kept = {k: v for k, v in state.items() if k.startswith(prefixes)}
    dropped = Counter(k.split(".")[0] for k in state if not k.startswith(prefixes))
    if not kept:
        raise SystemExit(f"No tensors matched prefixes {prefixes} in {a.input}; "
                         f"top-level modules present: {dict(top_level)}")
    print(f"checkpoint tensor census: {dict(top_level)}")
    import torch
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": kept}, str(a.output))
    print(f"kept {len(kept)}/{len(state)} tensors -> {a.output}")
    print(f"dropped modules: {dict(dropped)}")


if __name__ == "__main__":
    main()
