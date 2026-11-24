"""Does the base model act from a screenshot? Local probe, original Qwen3.5-0.8B, greedy.

Variants on the same MiniWoB seeds (fresh reset per episode):
  A_px    screenshot + goal, answer mouse_click(x, y) in screenshot pixels
  A_norm  screenshot + goal, answer mouse_click(x, y) on a 0-1000 grid (Qwen-VL grounding habit)
  B       screenshot + goal + AXTree, answer click('bid') / fill('bid', 'text')
  C       AXTree + goal only (text control), same answer format as B

  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 runs/v2-smoke/venv/bin/python \
      scripts/v2/image_action_probe.py runs/v2-smoke/hf > results/v2/image_action_probe.jsonl
"""
import base64
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TASKS = ["click-button", "click-dialog", "enter-text"]
SEEDS = [42, 43, 44, 45, 46]
VARIANTS = os.environ.get("VARIANTS", "A_px,A_norm,B,C").split(",")
MAX_STEPS = {"A_px": 4, "A_norm": 4, "A_bbox": 3, "B": 3, "C": 3}


def browser():
    import browsergym.miniwob  # noqa: F401 -- registers task IDs
    import gymnasium as gym
    from browsergym.core.action.highlevel import HighLevelActionSet
    from browsergym.utils.obs import flatten_axtree_to_str
    from PIL import Image

    actions = HighLevelActionSet(subsets=["bid", "coord"], strict=True, multiaction=False)
    env = None

    def emit(obs, **extra):
        image = Image.fromarray(obs["screenshot"])
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        print(json.dumps(dict(goal=obs["goal"], tree=flatten_axtree_to_str(obs["axtree_object"]),
                              png=base64.b64encode(buf.getvalue()).decode(),
                              size=list(image.size), **extra)), flush=True)

    try:
        for line in sys.stdin:
            cmd = json.loads(line)
            if cmd["cmd"] == "reset":
                if env is not None:
                    env.close()
                env = gym.make("browsergym/miniwob." + cmd["task"],
                               action_mapping=actions.to_python_code)
                obs, _ = env.reset(seed=cmd["seed"])
                emit(obs)
            else:
                obs, reward, terminated, truncated, info = env.step(cmd["action"])
                emit(obs, reward=float(reward), terminated=bool(terminated),
                     truncated=bool(truncated), error=obs.get("last_action_error") or "")
    finally:
        if env is not None:
            env.close()


EXAMPLES = {
    "A_px": "Example: goal 'Click Save', Save button drawn around pixel (310, 205) -> mouse_click(310, 205)\n"
            "To type, click the field first, then keyboard_type('text').",
    "A_norm": "Coordinates are on a 0-1000 grid over the image (0,0 top-left, 1000,1000 bottom-right).\n"
              "Example: goal 'Click Save', Save button at the image centre -> mouse_click(500, 500)\n"
              "To type, click the field first, then keyboard_type('text').",
    "B": "Example: goal 'Click Save', tree line [97] button 'Save' -> click('97')\n"
         "Example: goal 'Enter Bob', tree line [55] textbox '' -> fill('55', 'Bob')",
}
EXAMPLES["C"] = EXAMPLES["B"]
# Qwen-VL native grounding: bbox_2d on a 0-1000 grid, no copyable numbers in the prompt.
EXAMPLES["A_bbox"] = ('Locate on the screenshot the one element to act on next, and reply with JSON only: '
                      '{"bbox_2d": [x1, y1, x2, y2], "type_text": null} where type_text is the text '
                      'to type into that element, or null to just click it.')

ACTION_RE = re.compile(r"""(mouse_click\(\s*\d+(\.\d+)?\s*,\s*\d+(\.\d+)?\s*\)"""
                       r"""|keyboard_type\((['"]).*?\4\)|keyboard_press\((['"]).*?\5\)"""
                       r"""|click\((['"])[A-Za-z0-9]+\6\)|fill\((['"])[A-Za-z0-9]+\7\s*,\s*(['"]).*?\8\))""")


def prompt(variant, obs, history, size):
    w, h = size
    lines = (["You control a web page.", EXAMPLES[variant]] if variant == "A_bbox" else
             ["You control a web page. Output exactly one action and nothing else.",
              EXAMPLES[variant]])
    if variant == "A_px":
        lines.append(f"The screenshot is {w}x{h} pixels.")
    lines.append(f"Goal: {obs['goal']}")
    if variant in ("B", "C"):
        lines.append("Tree:\n" + obs["tree"])
    lines.append("Previous actions: " + ("; ".join(history) if history else "none"))
    lines.append("Action:")
    return "\n".join(lines)


def main(checkpoint):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True).to("mps").eval()

    def ask(text, image):
        content = [{"type": "text", "text": text}]
        if image is not None:
            content.insert(0, {"type": "image", "image": image})
        batch = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, return_dict=True,
            return_tensors="pt", add_generation_prompt=True, enable_thinking=False).to(model.device)
        assert ("pixel_values" in batch) == (image is not None)
        with torch.inference_mode():
            out = model.generate(**batch, do_sample=False, max_new_tokens=48)
        return processor.decode(out[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()

    command = ["docker", "run", "--rm", "-i", "--network", "none", "-v",
               f"{Path(__file__).resolve()}:/probe.py:ro", "tiny-eyes-env", "python",
               "/probe.py", "--browser"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          bufsize=1) as worker:
        def send(**cmd):
            worker.stdin.write(json.dumps(cmd) + "\n")
            worker.stdin.flush()
            return json.loads(worker.stdout.readline())

        for task in TASKS:
            for seed in SEEDS:
                for variant in VARIANTS:
                    obs = send(cmd="reset", task=task, seed=seed)
                    history, steps, reward, done = [], [], 0.0, False
                    for _ in range(MAX_STEPS[variant]):
                        image = (Image.open(io.BytesIO(base64.b64decode(obs["png"]))).convert("RGB")
                                 if variant != "C" else None)
                        reply = ask(prompt(variant, obs, history, obs["size"]), image)
                        if variant == "A_bbox":
                            box = re.search(r"bbox_2d\"?\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", reply)
                            if not box:
                                steps.append(dict(reply=reply, action=None))
                                break
                            x1, y1, x2, y2 = map(int, box.groups())
                            w, h = obs["size"]
                            cx, cy = (x1 + x2) / 2 * w / 1000, (y1 + y2) / 2 * h / 1000
                            text = re.search(r"type_text\"?\s*:\s*\"(.*?)\"", reply)
                            plan = [f"mouse_click({cx:.0f}, {cy:.0f})"]
                            if text:
                                plan.append(f"keyboard_type({json.dumps(text.group(1))})")
                            for action in plan:
                                obs = send(cmd="step", action=action)
                                reward = max(reward, obs["reward"])
                                steps.append(dict(reply=reply, action=action, error=obs["error"][:120]))
                                history.append(action)
                                if obs["terminated"] or obs["truncated"]:
                                    break
                            if obs["terminated"] or obs["truncated"]:
                                done = True
                                break
                            continue
                        m = ACTION_RE.search(reply)
                        if not m:
                            steps.append(dict(reply=reply, action=None))
                            break
                        action = m.group(0)
                        if variant == "A_norm" and action.startswith("mouse_click"):
                            x, y = map(float, re.findall(r"\d+(?:\.\d+)?", action))
                            w, h = obs["size"]
                            action = f"mouse_click({x * w / 1000:.0f}, {y * h / 1000:.0f})"
                        obs = send(cmd="step", action=action)
                        reward = max(reward, obs["reward"])
                        steps.append(dict(reply=reply, action=action, error=obs["error"][:120]))
                        history.append(action)
                        if obs["terminated"] or obs["truncated"]:
                            done = True
                            break
                    print(json.dumps(dict(task=task, seed=seed, variant=variant, reward=reward,
                                          terminated=done, steps=steps)), flush=True)
        worker.stdin.close()


if __name__ == "__main__":
    if sys.argv[1] == "--browser":
        browser()
    else:
        main(sys.argv[1])
