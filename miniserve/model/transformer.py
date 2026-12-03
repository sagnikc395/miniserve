import torch
from torch import nn

from miniserve.model.layers import DecoderLayer, RMSNorm, add_rmsnorm
from miniserve.model.quant import Linear


class Model(nn.Module):
    def __init__(
        self, cfg, max_position: int, attn_fn=None, quant=None, compile_chains=False
    ):
        super().__init__()

        if attn_fn is None:
            from miniserve.attention.backends import get_attention_fn

            attn_fn = get_attention_fn("torch")

        self.cfg = cfg
        self.quant = quant
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)

        self.layers = nn.ModuleList(
            DecoderLayer(cfg, i, attn_fn, quant, compile_chains)
            for i in range(cfg.num_hidden_layers)
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.tie = getattr(cfg, "tie_word_embeddings", False)

        # The LM head is its own projection even when the checkpoint ties it to
        # the embedding: with int8 weights the head needs a quantized copy,
        # and the embedding has to stay fp for the gather. In fp mode a tied
        # head simply reuses the embedding weight (no extra memory).
        if not self.tie or quant not in (None, "none"):
            self.lm_head = Linear(
                cfg.hidden_size, cfg.vocab_size, bias=False, quant=quant
            )

        # RoPE table, indexed by absolute position
        rope = (
            getattr(cfg, "rope_parameters", None)
            or getattr(cfg, "rope_scaling", None)
            or {}
        )

        theta = getattr(cfg, "rope_theta", None) or rope.get("rope_theta", 10000.0)
        D = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        # build the table in float64 on the CPU (MPS has no float64 at all),
        # then move the float32 result to wherever the model is being built
        device = torch.empty(0).device
        inv_freq = 1.0 / theta ** (
            torch.arange(0, D, 2, dtype=torch.float64, device="cpu") / D
        )
        freqs = torch.outer(
            torch.arange(max_position, dtype=torch.float64, device="cpu"), inv_freq
        )
        # duplicated across both halves of the head so `rotary` is the
        # rotate_half form: x * cos + rotate_half(x) * sin
        freqs = torch.cat([freqs, freqs], -1)
        self.register_buffer("cos", freqs.cos().float().to(device), persistent=False)
        self.register_buffer("sin", freqs.sin().float().to(device), persistent=False)

    def forward(self, input_ids, positions, aux_layers=()):
        cos, sin = self.cos[positions], self.sin[positions]
        x, residual = self.embed_tokens(input_ids), None
        features = []
        for i, layer in enumerate(self.layers):
            if i in aux_layers:
                features.append(x if residual is None else x + residual)
            x, residual = layer(x, residual, cos, sin)
        out = add_rmsnorm(self.norm, x, residual)[0]
        return (out, torch.cat(features, dim=-1)) if aux_layers else out

    def logits(self, hidden):
        if hasattr(self, "lm_head"):
            return self.lm_head(hidden)
        return hidden @ self.embed_tokens.weight.t()
