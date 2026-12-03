import warnings
from dataclasses import dataclass
from typing import Literal

# some basic configurations of things
import torch

from miniserve.platform import resolve_device


@dataclass
class EngineConfig:
    model: str
    device: torch.device | str = "auto"
    dtype: torch.dtype | None = None

    max_model_len: int = 4096
    attention_backend: Literal["auto", "sdpa", "torch", "flash_attn", "metal"] = "auto"
    # "compiled" hands the per-layer norm + rotary chain to torch.compile
    # (kernel fusion; there is no graph replay on MPS, see docs/MPS.md)
    decode_backend: Literal["eager", "compiled"] = "eager"
    # weight-only quantization of every Linear: "none" or "int8"
    quantization: Literal["none", "int8"] = "none"
    block_size: int = 16

    max_num_seqs: int = 16
    max_num_batched_tokens: int = 1024
    gpu_memory_utilization: float = 0.60

    enable_prefix_caching: bool = True
    use_cuda_graphs: bool = False  # CUDA only
    seed: int = 0
    trace_dir: str | None = None
    eagle_model: str | None = None
    eagle_tokens: int = 3

    def __post_init__(self):
        self.device = resolve_device(str(self.device))

        if self.dtype is None:
            if self.device.type == "cpu":
                self.dtype = torch.float32
            else:
                # follow the checkpoint: Qwen ships bf16, and bf16 and fp16
                # run at the same speed on MPS and CUDA. fp16 would overflow
                # the activations of the larger Qwen2.5 models.
                from miniserve.model.loader import checkpoint_dtype

                saved = checkpoint_dtype(self.model)
                if saved in (torch.float16, torch.bfloat16):
                    self.dtype = saved
                else:
                    self.dtype = (
                        torch.bfloat16 if self.device.type == "cuda" else torch.float16
                    )
        elif isinstance(self.dtype, str):
            self.dtype = getattr(torch, self.dtype)

        if self.attention_backend == "auto":
            # SDPA is the fast path on both CUDA and MPS. The torch reference
            # is only the default on CPU, where it is easier to debug.
            self.attention_backend = "torch" if self.device.type == "cpu" else "sdpa"

        if self.attention_backend == "flash_attn":
            warnings.warn("FlashAttention is not available in this build; using sdpa")
            self.attention_backend = "sdpa"

        if self.attention_backend == "metal" and self.device.type != "mps":
            raise ValueError("the Metal attention backend requires MPS")

        if self.device.type != "cuda":
            self.use_cuda_graphs = False
        elif self.attention_backend == "torch":
            # the reference backend has a Python loop per request, so there is
            # nothing stable to capture
            self.use_cuda_graphs = False

        if self.quantization not in ("none", "int8"):
            raise ValueError(f"unknown quantization {self.quantization!r}")

        if self.eagle_model:
            if not 1 <= self.eagle_tokens < self.max_num_batched_tokens:
                raise ValueError("EAGLE draft length must fit the step token budget")
            # shortcut: independent prefix reuse needs lookahead-aware hashing for draft KV.
            self.enable_prefix_caching = False
            self.use_cuda_graphs = False

        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError(
                "max_num_batched_tokens must be at least max_num_seqs "
                "(every running request needs at least one token per step)"
            )
