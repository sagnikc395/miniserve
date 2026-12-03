import json

import torch

from miniserve.config import EngineConfig
from miniserve.engine.engine import Engine
from miniserve.sampling import SamplingParams


class ThinkingTokenizer:
    eos_token_id = 0

    def get_vocab(self):
        return {"<think>": 1, "</think>": 2}

    def encode(self, text, **kwargs):
        return [3, 4]

    def decode(self, ids, **kwargs):
        return "".join(
            {3: "\n", 4: "\n", 5: "thinking", 6: "answer", 7: "extra"}.get(i, "")
            for i in ids
        )


class ScriptedRunner:
    def __init__(self, tokens):
        self.tokens = iter(tokens)

    def allocate_kv_cache(self):
        return 5

    def run(self, batch):
        sampled = [i for i, item in enumerate(batch) if item.completes_prompt]
        return (
            sampled,
            [[next(self.tokens)] for _ in sampled],
            torch.zeros(len(sampled), 8),
        )


def run(tmp_path, prompt, tokens, **kwargs):
    cfg = EngineConfig(
        model="unit-test",
        max_model_len=16,
        device="cpu",
        block_size=4,
        trace_dir=str(tmp_path),
    )
    engine = Engine(cfg, tokenizer=ThinkingTokenizer(), runner=ScriptedRunner(tokens))
    engine.add_request(prompt, SamplingParams(**kwargs), request_id="reasoning")
    outputs = []
    while engine.has_work():
        outputs.extend(engine.step())
    return outputs[-1], engine


def test_budget_handles_prompt_open_and_forces_full_separator(tmp_path):
    out, engine = run(
        tmp_path, [7, 1], [5, 7, 7, 7, 6, 0], max_thinking_tokens=1, trace=True
    )
    assert out.token_ids == [5, 2, 3, 4, 6, 0]
    assert out.text == "thinking\n\nanswer"
    assert (out.reasoning_tokens, out.thinking_exit_reason) == (1, "budget")
    trace = engine.traces["reasoning"]
    assert [entry["token_id"] for entry in trace if entry["forced"]] == [2, 3, 4]
    assert trace[0]["entropy"] > 0
    assert [
        json.loads(line)
        for line in (tmp_path / "reasoning.ndjson").read_text().splitlines()
    ] == trace


def test_generated_open_and_natural_or_unterminated_close(tmp_path):
    out, _ = run(tmp_path, [7], [1, 5, 2, 6, 0], max_thinking_tokens=2)
    assert (out.reasoning_tokens, out.thinking_exit_reason) == (1, "natural")
    out, _ = run(tmp_path, [7], [1, 5, 0])
    assert (out.reasoning_tokens, out.thinking_exit_reason) == (1, "unterminated")
