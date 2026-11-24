"""Local checkpoint smoke: one native click, then screenshot-only reads on two seeds."""
import base64
import io
import json
import re
import subprocess
import sys
from pathlib import Path


def browser():
    import browsergym.miniwob  # noqa: F401 -- registers task IDs
    import gymnasium as gym
    from browsergym.core.action.highlevel import HighLevelActionSet
    from browsergym.utils.obs import flatten_axtree_to_str
    from PIL import Image

    actions = HighLevelActionSet(subsets=["bid"], strict=True, multiaction=False)
    env = gym.make("browsergym/miniwob.click-button", action_mapping=actions.to_python_code)
    try:
        for seed in (42, 43):
            obs, _ = env.reset(seed=seed)
            if seed == 42:
                print(json.dumps([obs["goal"], flatten_axtree_to_str(obs["axtree_object"])]),
                      flush=True)
                reply = json.loads(input())
                if re.fullmatch(r"""click\((['"])[A-Za-z0-9]+\1\)""", reply):
                    _, reward, terminated, truncated, _ = env.step(reply)
                    result = dict(reward=float(reward), terminated=bool(terminated),
                                  truncated=bool(truncated))
                else:
                    result = {"error": "Expected one click with a quoted BID"}
                print(json.dumps(result), flush=True)
            image = io.BytesIO()
            Image.fromarray(obs["screenshot"]).save(image, format="PNG")
            print(base64.b64encode(image.getvalue()).decode(), flush=True)
    finally:
        env.close()


def smoke(checkpoint):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    ).to("mps").eval()

    def ask(prompt, image=None):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image", "image": image})
        batch = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, return_dict=True,
            return_tensors="pt", add_generation_prompt=True, enable_thinking=False,
        ).to(model.device)
        assert ("pixel_values" in batch) == (image is not None)
        with torch.inference_mode():
            output = model.generate(**batch, do_sample=False, max_new_tokens=64)
        return processor.decode(output[0, batch.input_ids.shape[1]:],
                                skip_special_tokens=True).strip()

    command = ["docker", "run", "--rm", "-i", "--network", "none", "-v",
               f"{Path(__file__).resolve()}:/smoke.py:ro", "tiny-eyes-env", "python",
               "/smoke.py", "--browser"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            goal, tree = json.loads(p.stdout.readline())
            reply = ask("Select the button named by the goal and output only the click action.\n"
                        "Example goal: click Save. Tree: [97] button 'Save'. Answer: click('97')\n"
                        f"Goal: {goal}\nTree:\n{tree}\nAnswer:")
            print(json.dumps({"goal": goal, "tree": tree, "action": reply}), flush=True)
            print(json.dumps(reply), file=p.stdin, flush=True)
            result = json.loads(p.stdout.readline())
            print(json.dumps(result), flush=True)
            passed = []
            for seed, expected in [(42, "Submit"), (43, "Okay")]:
                screenshot = Image.open(io.BytesIO(base64.b64decode(p.stdout.readline())))
                answer = ask("Read the label of the topmost button. Reply with the label only.",
                             screenshot)
                correct = answer.casefold() == expected.casefold()
                print(json.dumps(dict(seed=seed, expected=expected, answer=answer,
                                      correct=correct)), flush=True)
                passed.append(correct)
            assert result == {"reward": 1.0, "terminated": True, "truncated": False}
            assert all(passed), "Screenshot-only reading failed exact match"
        finally:
            p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("BrowserGym worker failed")


if __name__ == "__main__":
    if sys.argv[1] == "--browser":
        browser()
    else:
        smoke(sys.argv[1])
