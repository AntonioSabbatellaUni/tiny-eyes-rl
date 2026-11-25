import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def replay(monkeypatch):
    # Exercise our sampler without requiring the CUDA/Ray trainer stack.
    def sample(self, *_args):
        return self.batch, {}

    verl_module = "verl.trainer.ppo.v1.replay_buffer"
    monkeypatch.setitem(sys.modules, verl_module, SimpleNamespace(
        ReplayBuffer=type("ReplayBuffer", (), {"sample": sample})
    ))
    queue = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "transfer_queue", queue)
    path = Path(__file__).resolve().parents[1] / "src/tiny_eyes/train/v2_grpo_buffer.py"
    spec = importlib.util.spec_from_file_location("test_grpo_buffer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, queue


def test_grpo_rejects_partial_batch_before_loading_rewards(replay):
    module, _ = replay
    buffer = module.CompleteGRPOReplayBuffer()
    buffer.trainer_mode = "sync"
    buffer.sampler_kwargs = SimpleNamespace(expected_sessions=2)
    buffer.batch = SimpleNamespace(keys=["prompt_0_0"], partition_id="train")
    with pytest.raises(RuntimeError, match="Incomplete GRPO batch"):
        buffer.sample(19, "train", 1)
    assert buffer.sample(19, "val", 1) == (buffer.batch, {})


def test_complete_groups_log_native_reward_variation(replay):
    module, queue = replay
    buffer = module.CompleteGRPOReplayBuffer()
    buffer.trainer_mode = "sync"
    buffer.sampler_kwargs = SimpleNamespace(expected_sessions=2)
    buffer.batch = SimpleNamespace(
        keys=["a_0_0", "b_1_0", "a_1_0", "b_0_0"], partition_id="train"
    )
    uids = ["a", "b", "a", "b"]
    reward_rows = [SimpleNamespace(sum=lambda score=score: SimpleNamespace(item=lambda: score))
                   for score in (1, 0, 1, 0.5)]
    queue.kv_batch_get = lambda **_: {
        "uid": SimpleNamespace(tolist=lambda: uids),
        "rm_scores": SimpleNamespace(unbind=lambda: reward_rows),
    }
    _, metrics = buffer.sample(1, "train", 2)
    assert metrics == {"grpo/groups": 2, "grpo/mixed_groups": 1}
    uids[0] = "wrong-prompt"
    with pytest.raises(RuntimeError, match="Stored GRPO prompt ID"):
        buffer.sample(1, "train", 2)


def test_grpo_rejects_wrong_output_count(replay):
    module, _ = replay
    with pytest.raises(RuntimeError, match="Expected one trajectory"):
        module.group_rows(["a_0_0", "a_0_1"], 1, 2)
    with pytest.raises(RuntimeError, match="Incomplete GRPO batch"):
        module.group_rows(["a_0_0", "a_2_0"], 1, 2)
