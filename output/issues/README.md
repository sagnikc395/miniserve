# Open issue demos

Recorded on an Apple M4 with PyTorch 2.14.1 and Python 3.13. The gateway demo
uses real loopback HTTP connections and a CPU-hosted SmolLM2 checkpoint.

| Issue | Evidence |
| --- | --- |
| [#2 Reasoning traces](https://github.com/sagnikc395/miniserve/issues/2) | [Budget, trace, metrics, and GSM8K sample](02-reasoning.txt) |
| [#3 Streaming gateway](https://github.com/sagnikc395/miniserve/issues/3) | [SSE usage, refund, rate limit, shedding, disconnect, and weighted admission test](03-gateway.txt) |
| [#4 Metal paged attention](https://github.com/sagnikc395/miniserve/issues/4) | [Numerical parity, timings, and real generation](04-metal.txt) |
| [#5 EAGLE-3](https://github.com/sagnikc395/miniserve/issues/5) | [Greedy parity, acceptance, per-token timing, and a sampled request](05-eagle.txt) |

Run these from the repository root. Model downloads are cached by Hugging Face.

```bash
curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length=8' -o /tmp/miniserve-gsm8k.json
uv run python -m demos.issue_demos reasoning --gsm8k /tmp/miniserve-gsm8k.json
uv run python -m demos.issue_demos gateway --device cpu
uv run pytest -v tests/test_gateway.py
uv run python -m demos.issue_demos metal
uv run main.py generate --model Qwen/Qwen3-0.6B --device mps --attention-backend metal \
  --max-model-len 128 --max-num-seqs 2 --max-num-batched-tokens 64 \
  --prompt 'The capital of France is' --max-tokens 8
uv run python -m demos.issue_demos eagle
```

The reasoning sweep uses the first eight GSM8K test rows and scores numbers
extracted from the final response. An absent answer marker counts as a miss.
Metal timings cover a single attention layer and include both kernel dispatches
for tiled contexts. EAGLE timings use three sequential requests at batch size
one. The draft is [Lichen-Creator's Qwen3-1.7B EAGLE-3 checkpoint](https://huggingface.co/Lichen-Creator/Qwen3-1.7B_eagle3).
