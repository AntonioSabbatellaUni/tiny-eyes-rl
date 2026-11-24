"""Check Qwen3.5 text/image processor mapping using a real MiniWoB screenshot.

This is a processor preflight only. It does not run veRL, vLLM, or an RL update.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    image = Image.open(args.image).convert("RGB")
    prompt = "Read the topmost button label. Reply with the label only."

    def encode(content):
        return processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )

    text = encode([{"type": "text", "text": prompt}])
    multimodal = encode([
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ])
    assert "pixel_values" not in text
    assert "pixel_values" in multimodal
    ids = multimodal["input_ids"][0]
    tokenizer = processor.tokenizer
    markers = {
        token: tokenizer.convert_tokens_to_ids(token)
        for token in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
    }
    locations = {
        token: torch.where(ids == token_id)[0].tolist()
        for token, token_id in markers.items()
    }
    assert all(locations.values()), f"Missing expected image marker positions: {locations}"
    assert multimodal["pixel_values"].numel() > 0
    assert "image_grid_thw" in multimodal
    assert locations["<|vision_start|>"][0] < locations["<|image_pad|>"][0]
    assert locations["<|image_pad|>"][0] < locations["<|vision_end|>"][0]
    positions = {
        token: {"count": len(indices), "first": indices[0], "last": indices[-1]}
        for token, indices in locations.items()
    }
    print(json.dumps({
        "text_input_ids": int(text["input_ids"].shape[-1]),
        "text_has_pixels": False,
        "image_input_ids": int(ids.numel()),
        "markers": markers,
        "marker_positions": positions,
        "pixel_values_shape": list(multimodal["pixel_values"].shape),
        "image_grid_thw": multimodal["image_grid_thw"].tolist(),
        "processor_mapping": "PASS",
        "scope": "processor only; no vLLM rollout or veRL update",
    }, indent=2))


if __name__ == "__main__":
    main()
