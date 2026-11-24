# First local v2 smoke, 2026-11-24

The original post-trained Qwen3.5-0.8B completed one stock BrowserGym click-button
episode from its goal and flattened accessibility tree. It also read the topmost
button label from two real screenshots in separate, fresh image-only-question
contexts. These are development seeds. We changed the action prompt on seed 42.

| Seed | Input | Model reply | Result |
| --- | --- | --- | --- |
| 42 | Goal and AXTree, literal placeholder in prompt | `click('BID')` | Native reward 0, episode still active |
| 42 | Goal and AXTree, prose format instructions | `[12]` | Correct ID, rejected action syntax |
| 42 | Goal and AXTree, unrelated Save example using ID 97 | `click('12')` | Native reward 1, terminated, no truncation |
| 42 | Raw screenshot and topmost-button question | Submit | Exact match |
| 43 | Raw screenshot and same question | Okay | Exact match |

Separate scripted scorer controls on seed 42 gave reward 1 for Submit and 0 for
the other button. Both terminated. The text generation call checked for the
absence of pixel inputs. The screenshot calls used the original image processor.
The probe supplied each image directly to a fresh question. Model-initiated
screenshot requests, vLLM serving, and veRL multimodal updates remain untested.

## Reproduce on the local Apple Silicon host

From the repository root, using the existing BrowserGym image and isolated environment:

```sh
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 runs/v2-smoke/venv/bin/python scripts/v2/miniwob_smoke.py runs/v2-smoke/hf
```

- Model revision `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`. The downloaded shard SHA-256 matched the published LFS hash `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The original and local step40 shard headers both contained 153 vision tensors. Only the original was run.
- Python 3.12.12, Transformers 5.24.0, Torch 2.15.0, torchvision 0.29.2, Pillow 13.0.0. Greedy decoding, thinking disabled, maximum 64 new tokens, BF16 on MPS.
- BrowserGym MiniWoB 0.14.3 in local image `tiny-eyes-env`, image ID `sha256:2b6f29a938300dedbbcb54230ee576df26f313dd09faded4473e91c849e23923`. Browser worker ran with networking disabled.
- Local raw outputs: `runs/v2-smoke/probe.log`, `probe2.log`, and `probe3.log` in the same directory. The repository unit suite passed all 74 tests in the smoke environment.
