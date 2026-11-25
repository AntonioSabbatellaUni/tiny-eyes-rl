"""Validate veRL's training groups before computing GRPO advantages."""

from collections import defaultdict
from math import isfinite

import transfer_queue as tq
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer


def group_rows(keys, expected_groups, expected_sessions):
    """The v2 agent emits one trajectory per session, with output index zero."""
    if expected_sessions < 2:
        raise ValueError("GRPO requires at least two rollouts per prompt")
    groups = defaultdict(dict)
    for row, key in enumerate(keys):
        uid, session, output = key.rsplit("_", 2)
        session = int(session)
        if output != "0" or session in groups[uid]:
            raise RuntimeError(f"Expected one trajectory per GRPO session, got {key}")
        groups[uid][session] = row
    expected_ids = set(range(expected_sessions))
    incomplete = {uid: sorted(rows) for uid, rows in groups.items() if rows.keys() != expected_ids}
    if len(groups) != expected_groups or incomplete:
        raise RuntimeError(
            f"Incomplete GRPO batch: {len(groups)}/{expected_groups} prompt groups, "
            f"expected sessions 0..{expected_sessions - 1}; incomplete groups: {incomplete}. "
            "Check browser worker failures and pool capacity."
        )
    return groups


def _plain_list(values):
    """uid comes back as a numpy array or as tensordict's LinkedList (a list subclass)."""
    values = values.tolist() if hasattr(values, "tolist") else list(values)
    return [getattr(v, "data", v) for v in values]


def mixed_groups(groups, stored_uids, rewards):
    count = 0
    for uid, rows in groups.items():
        if any(stored_uids[row] != uid for row in rows.values()):
            raise RuntimeError(f"Stored GRPO prompt ID disagrees with replay key for {uid}")
        scores = {rewards[row] for row in rows.values()}
        if not all(isfinite(score) for score in scores):
            raise RuntimeError(f"Non-finite GRPO reward in group {uid}")
        count += len(scores) > 1
    return count


class CompleteGRPOReplayBuffer(ReplayBuffer):
    """Reject partial browser groups before an optimizer step can use them."""

    def sample(self, global_steps, partition_id, batch_size):
        if self.trainer_mode != "sync":
            raise ValueError("The v2 GRPO replay buffer requires synchronous training")
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        if partition_id != "train" or not batch.keys:
            return batch, metrics

        n = int(self.sampler_kwargs.expected_sessions)
        groups = group_rows(batch.keys, batch_size, n)
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["uid", "rm_scores"]
        )
        rewards = [float(scores.sum().item()) for scores in data["rm_scores"].unbind()]
        metrics["grpo/groups"] = len(groups)
        metrics["grpo/mixed_groups"] = mixed_groups(groups, _plain_list(data["uid"]), rewards)
        return batch, metrics
