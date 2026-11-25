"""Shared sampler for the v2 rollout drivers. Decode settings match miniwob_screen.py:
bf16, temperature 0.8, top_p 0.95, thinking disabled, 128 new tokens, chat stop tokens.

``make_sampler(checkpoint, model_url=...)`` returns the same callable either way: a local MPS
checkpoint, or the model server on the M5 (scripts/v2/model_server_up.sh) when --model-url is set.
The remote path does not import torch or transformers, so it runs in a slim container."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tiny_eyes.v2_policy import CHAT_STOP_TOKENS  # noqa: E402


class Sampler:
    def __init__(self, checkpoint: str, max_new_tokens: int = 128, temperature: float = 0.8,
                 top_p: float = 0.95) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, dtype=torch.bfloat16, local_files_only=True).to("mps").eval()
        self.stop_ids = sorted({self.processor.tokenizer.convert_tokens_to_ids(t)
                                for t in CHAT_STOP_TOKENS})
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p

    def __call__(self, messages: list[dict], seed: int) -> tuple[str, int, int]:
        """Returns (reply, generated_tokens, prompt_tokens)."""
        torch = self.torch
        torch.manual_seed(seed)
        torch.mps.manual_seed(seed)
        batch = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=False).to(self.model.device)
        n_prompt = int(batch.input_ids.shape[1])
        sampling = ({"do_sample": True, "temperature": self.temperature, "top_p": self.top_p}
                    if self.temperature > 0 else {"do_sample": False})
        with torch.inference_mode():
            out = self.model.generate(**batch, **sampling, max_new_tokens=self.max_new_tokens,
                                      eos_token_id=self.stop_ids)
        text = self.processor.decode(out[0, n_prompt:], skip_special_tokens=True).strip()
        return text, int(out.shape[1]) - n_prompt, n_prompt


def make_sampler(checkpoint: str | None, model_url: str | None = None,
                 model_name: str | None = None, temperature: float = 0.8):
    """A sampler with the rollout contract: (messages, seed) -> (reply, generated, prompt).

    model_url (e.g. http://localhost:8100/v1 on the 2019 Mac): the shared model server, bearer token
    from TINY_EYES_MODEL_TOKEN. Otherwise the local checkpoint on MPS.
    """
    if model_url:
        from tiny_eyes.v2_model_client import ModelClient, RemoteSampler, api_key_from_env
        return RemoteSampler(ModelClient(model_url, model=model_name, api_key=api_key_from_env()),
                             temperature=temperature)
    if not checkpoint:
        raise SystemExit("checkpoint path or --model-url required")
    return Sampler(checkpoint)
