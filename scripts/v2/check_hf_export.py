"""Reload check for an exported v2 checkpoint (GPU box, after training; not run on the Mac).

    python scripts/v2/check_hf_export.py /workspace/hf_<run>_step20

Checks: the export has vision tensors and processor files; AutoProcessor and
AutoModelForImageTextToText load it; a text-only forward pass and a text+image forward pass give
finite logits; a short greedy text generation runs. Prints one JSON line and exits non-zero on
any failure. The image is synthetic: this checks that the vision path runs, not its quality.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED_FILES = ("config.json", "preprocessor_config.json", "tokenizer.json")


def main(export_dir: str) -> int:
    import numpy as np
    import torch
    from PIL import Image
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText, AutoProcessor

    root = Path(export_dir)
    missing = [name for name in REQUIRED_FILES if not (root / name).exists()]
    shards = sorted(root.glob("*.safetensors"))
    vision_keys = 0
    for shard in shards:
        with safe_open(str(shard), framework="pt") as handle:
            vision_keys += sum(1 for key in handle.keys() if "visual" in key or "vision" in key)
    report = {"export": str(root), "missing_files": missing, "shards": len(shards),
              "vision_tensors": vision_keys}

    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(
        root, dtype=torch.bfloat16 if device == "cuda" else torch.float32, local_files_only=True
    ).to(device).eval()

    with torch.inference_mode():
        text = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "Reply with OK."}]}],
            tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
            enable_thinking=False).to(device)
        text_logits = model(**text).logits
        gen = model.generate(**text, max_new_tokens=8, do_sample=False)
        report["text_sample"] = processor.decode(gen[0, text.input_ids.shape[1]:],
                                                 skip_special_tokens=True)
        report["text_logits_finite"] = bool(torch.isfinite(text_logits).all())

        image = Image.fromarray(np.tile(np.linspace(0, 255, 320, dtype=np.uint8), (320, 1))
                                ).convert("RGB")
        multimodal = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": image},
                                          {"type": "text", "text": "What is shown?"}]}],
            tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
            enable_thinking=False).to(device)
        image_logits = model(**multimodal).logits
        report["image_logits_finite"] = bool(torch.isfinite(image_logits).all())

    ok = (not missing and vision_keys > 0 and report["text_logits_finite"]
          and report["image_logits_finite"])
    report["ok"] = ok
    print(json.dumps(report))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check_hf_export.py <export_dir>")
    sys.exit(main(sys.argv[1]))
