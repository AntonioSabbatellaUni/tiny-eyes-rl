"""Check the pinned veRL dense micro-batch layout against fixed left/right padding on CPU."""

import argparse
import statistics
import time

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM


def response_log_probs(model, rows, prompt_width, response_width, compact):
    sequences = [torch.cat((prompt, response)) for prompt, response in rows]
    positions = [torch.arange(len(seq)) for seq in sequences]
    if compact:
        # Match FSDPEngineWithLMHead: left-align real tokens and pad to the micro-batch maximum.
        ids = pad_sequence(sequences, batch_first=True)
        position_ids = pad_sequence(positions, batch_first=True)
        starts = [0] * len(rows)
    else:
        ids = torch.zeros(len(rows), prompt_width + response_width, dtype=torch.long)
        position_ids = torch.zeros_like(ids)
        starts = [prompt_width - len(prompt) for prompt, _ in rows]
        for row, (start, seq, pos) in enumerate(zip(starts, sequences, positions)):
            ids[row, start : start + len(seq)] = seq
            position_ids[row, start : start + len(seq)] = pos

    mask = torch.zeros_like(ids)
    for row, (start, seq) in enumerate(zip(starts, sequences)):
        mask[row, start : start + len(seq)] = 1
    logits = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=position_ids.unsqueeze(0).expand(4, -1, -1),
        use_cache=False,
    ).logits

    scores = []
    for row, ((prompt, response), start) in enumerate(zip(rows, starts)):
        first = start + len(prompt) - 1
        log_probs = logits[row, first : first + len(response)].log_softmax(-1)
        response_scores = log_probs.gather(-1, response[:, None]).squeeze(-1)
        scores.append(torch.nn.functional.pad(response_scores, (0, response_width - len(response))))
    return torch.stack(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Local Qwen3.5-0.8B checkpoint directory (reads only config)")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    config = Qwen3_5TextConfig.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        hidden_size=32,
        intermediate_size=64,
        head_dim=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vocab_size=128,
        pad_token_id=0,
        attn_implementation="sdpa",
    )
    config.rope_parameters["mrope_section"] = [2, 1, 1]
    model = Qwen3_5ForCausalLM(config).float()
    rows = [
        (torch.randint(1, 128, (prompt,)), torch.randint(1, 128, (response,)))
        for prompt, response in [(37, 44), (65, 22), (79, 25), (45, 31)]
    ]

    def run(size, compact):
        return torch.cat(
            [
                response_log_probs(model, rows[i : i + size], 192, 320, compact)
                for i in range(0, len(rows), size)
            ]
        )

    for size in (1, 2):
        with torch.no_grad():
            padded, compact = run(size, False), run(size, True)
        torch.testing.assert_close(compact, padded, atol=1e-4, rtol=0)
        print(f"micro-batch {size}: max response log-prob error {(compact - padded).abs().max():.3g}")

        times = {False: [], True: []}
        for trial in range(6):
            for layout in (False, True) if trial % 2 == 0 else (True, False):
                model.zero_grad(set_to_none=True)
                start = time.perf_counter()
                run(size, layout).mean().backward()
                if trial:
                    times[layout].append(time.perf_counter() - start)
        padded_time, compact_time = map(statistics.median, times.values())
        print(
            f"  forward+backward: {padded_time:.3f}s padded, {compact_time:.3f}s compact "
            f"({padded_time / compact_time:.2f}x speedup)"
        )


if __name__ == "__main__":
    main()
