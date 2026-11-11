"""Weight-only int8 linear layers.

Decode is bandwidth-bound: every token streams the whole weight set through
memory. Storing weights as int8 with one fp16 scale per output channel halves
the bytes per token and halves the memory a checkpoint needs, which is what
lets Qwen3-8B fit next to a KV cache on a 24 GB Mac.

The matmul is `torch.ops.aten._weight_int8pack_mm`, a kernel PyTorch ships for
MPS, CUDA and CPU that dequantizes on the fly inside the GEMM, so the fp16
weights are never materialised. Measured on an M4 for a 4096 x 12288 layer:
one-token matvec 0.50 ms against 0.95 ms in fp16, and the same speed as fp16
at 1024 tokens (docs/MODELS.md).

Quantization happens tensor by tensor while the checkpoint is read, so loading
an 8B model never holds its fp16 weights in memory.
"""

import torch
from torch import nn

QUANT_METHODS = ("none", "int8")


class QLinear(nn.Module):
    """`nn.Linear` with int8 weights and per-output-channel fp16 scales.

    Row ranges can be filled independently (`load_rows`), which is what the
    loader needs for the fused qkv and gate/up projections: each checkpoint
    tensor lands in its own rows with its own scales.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        dtype = torch.get_default_dtype()
        self.register_buffer(
            "weight", torch.empty(out_features, in_features, dtype=torch.int8)
        )
        self.register_buffer("scales", torch.ones(out_features, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype))
        else:
            self.bias = None

    @torch.no_grad()
    def load_rows(self, start: int, weight: torch.Tensor):
        """Quantize `weight` ([rows, in]) into rows `start:start+rows`."""
        q, s = quantize_int8(weight.to(self.scales.dtype))
        self.weight[start : start + q.shape[0]].copy_(q)
        self.scales[start : start + q.shape[0]].copy_(s)

    def forward(self, x):
        shape = x.shape[:-1]
        y = torch.ops.aten._weight_int8pack_mm(
            x.reshape(-1, self.in_features).contiguous(), self.weight, self.scales
        )
        if self.bias is not None:
            y = y + self.bias
        return y.view(*shape, self.out_features)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, int8"


@torch.no_grad()
def quantize_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8: `weight ~= q * scale[:, None]`."""
    # stay in the weight's own dtype: an fp32 copy of a 1.2 GB embedding is a
    # transient the Metal allocator remembers as peak memory
    scale = weight.abs().amax(dim=1).float().clamp_min(1e-8) / 127.0
    q = weight.div(scale[:, None].to(weight.dtype)).round_().clamp_(-128, 127)
    return q.to(torch.int8), scale.to(weight.dtype)


def Linear(in_features: int, out_features: int, bias: bool = False, quant=None):
    """Build an fp linear or an int8 one, depending on the quantization method."""
    if quant in (None, "none"):
        return nn.Linear(in_features, out_features, bias=bias)
    if quant == "int8":
        return QLinear(in_features, out_features, bias=bias)
    raise ValueError(f"unknown quantization {quant!r}; known: {QUANT_METHODS}")


@torch.no_grad()
def write_rows(module: nn.Module, attr: str, start: int, tensor: torch.Tensor):
    """Copy a checkpoint tensor into rows of a projection, quantizing if needed.

    `attr` is "weight" or "bias". A fused projection (qkv, gate/up) receives
    several calls with different `start` offsets.
    """
    if isinstance(module, QLinear) and attr == "weight":
        module.load_rows(start, tensor)
        return
    target = getattr(module, attr)
    target[start : start + tensor.shape[0]].copy_(tensor)
