import asyncio

from tiny_eyes.train.episode import EpisodeConfig, run_episode


class CharTok:
    """Toy tokenizer: one token per character, special markers kept atomic."""
    SPECIAL = ["</think>", "<|im_end|>", "<|im_start|>", "<think>", "<|endoftext|>"]

    def encode(self, s):
        out, i = [], 0
        while i < len(s):
            for sp in self.SPECIAL:
                if s.startswith(sp, i):
                    out.append(1000 + self.SPECIAL.index(sp))
                    i += len(sp)
                    break
            else:
                out.append(ord(s[i]))
                i += 1
        return out

    def decode(self, ids):
        return "".join(self.SPECIAL[t - 1000] if t >= 1000 else chr(t) for t in ids)


class FakeEnv:
    def __init__(self):
        self.actions, self.same_reply = [], []

    async def step(self, a, same_reply=False):
        self.actions.append(a)
        self.same_reply.append(same_reply)
        return {"obs": "[1] ok", "reward": 1.0 if a.startswith("click(2)") else 0.0,
                "done": a.startswith("click(2)"), "error": None}


def scripted_generate(tok, replies):
    it = iter(replies)

    async def gen(ids, max_tokens, stop):
        return tok.encode(next(it))[:max_tokens]
    return gen


def test_natural_think_then_success():
    tok, env = CharTok(), FakeEnv()
    gen = scripted_generate(tok, ["short thought</think>", "click(2)<|im_end|>"])
    ep = asyncio.run(run_episode(gen, env, tok, "goal", "[2] x", EpisodeConfig(think_budget=50)))
    assert ep.reward == 1.0 and ep.turns == 1 and ep.natural_finishes == 1
    assert env.actions == ["click(2)"]
    assert len(ep.response_ids) == len(ep.response_mask)
    assert tok.decode(ep.response_ids) == "short thought</think>\n\nclick(2)<|im_end|>"
    # only the "\n\n" after </think> is inserted by us
    assert [i for i, m in enumerate(ep.response_mask) if m == 0] == [len("short thought") + 1,
                                                                       len("short thought") + 2]


def test_forced_close_is_masked_and_env_turn_is_masked():
    tok, env = CharTok(), FakeEnv()
    gen = scripted_generate(tok, ["x" * 20, "click(1)", "y</think>", "click(2)<|im_end|>"])
    ep = asyncio.run(run_episode(gen, env, tok, "goal", "obs", EpisodeConfig(think_budget=10)))
    assert ep.turns == 2 and ep.reward == 1.0 and ep.natural_finishes == 1
    text = tok.decode(ep.response_ids)
    forced = text.index("</think>")
    assert ep.response_mask[len(tok.encode(text[:forced]))] == 0  # forced </think> not trained
    assert "<|im_start|>user" in text  # env observation inserted between turns
    user_start = len(tok.encode(text[: text.index("\n<|im_start|>user")]))
    assert ep.response_mask[user_start] == 0


def test_multi_action_turn():
    tok, env = CharTok(), FakeEnv()
    gen = scripted_generate(tok, ["ok</think>", 'fill(3, "a"); click(2)<|im_end|>'])
    ep = asyncio.run(run_episode(gen, env, tok, "g", "o", EpisodeConfig(think_budget=50)))
    assert env.actions == ['fill(3, "a")', "click(2)"] and ep.reward == 1.0
    assert env.same_reply == [False, True]  # click(2) resolves on the obs the model saw


def _mask_of(tok, ep, upto_text):
    return ep.response_mask[len(tok.encode(upto_text))]


def test_three_think_endings():
    """sampled close / budget-forced close / early EOS inside thinking."""
    tok = CharTok()
    for thought, budget, natural in [("abc</think>", 50, True), ("x" * 10, 10, False),
                                     ("ab<|im_end|>", 50, False)]:
        env = FakeEnv()
        gen = scripted_generate(tok, [thought, "click(2)<|im_end|>"])
        ep = asyncio.run(run_episode(gen, env, tok, "g", "o", EpisodeConfig(think_budget=budget)))
        text = tok.decode(ep.response_ids)
        assert ep.natural_finishes == natural
        assert "<|im_end|></think>" not in text  # trailing EOS dropped before a forced close
        close = text.index("</think>")
        assert _mask_of(tok, ep, text[:close]) == (1 if natural else 0)
        assert _mask_of(tok, ep, text[:close + 8]) == 0  # "\n\n" inserted
        assert all(ep.response_mask[: len(tok.encode(text[:close]))])  # thinking is sampled


def test_stop_token_not_returned_counts_as_sampled():
    """Some servers stop on </think> without returning it: the model still sampled it."""
    tok, env = CharTok(), FakeEnv()
    gen = scripted_generate(tok, ["short", "click(2)<|im_end|>"])
    ep = asyncio.run(run_episode(gen, env, tok, "g", "o", EpisodeConfig(think_budget=50)))
    text = tok.decode(ep.response_ids)
    assert ep.natural_finishes == 1 and text.startswith("short</think>\n\n")
    assert _mask_of(tok, ep, "short") == 1
