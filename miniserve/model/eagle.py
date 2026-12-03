"""Single-layer EAGLE-3 drafter with KV pages aligned to the target scheduler."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from miniserve.attention.paged_sdpa import _gather_prefix
from miniserve.model.layers import rotary
from miniserve.model.loader import checkpoint_path


class Eagle:
    def __init__(self, path, target, dtype, device):
        root = Path(checkpoint_path(path))
        cfg = json.loads((root / "config.json").read_text())
        h = target.cfg.hidden_size
        if (
            cfg.get("architectures") != ["LlamaForCausalLMEagle3"]
            or cfg["num_hidden_layers"] != 1
            or cfg["hidden_size"] != h
            or cfg["vocab_size"] != target.cfg.vocab_size
            or cfg["head_dim"] != target.cos.shape[1]
            or cfg.get("norm_before_residual", False)
            or cfg.get("fc_norm", False)
            or cfg.get("norm_output", False)
            or cfg.get("attention_bias", False)
        ):
            raise ValueError(
                "expected a compatible single-layer Llama EAGLE-3 checkpoint"
            )
        layers = target.cfg.num_hidden_layers
        self.layers = tuple(
            cfg.get("eagle_aux_hidden_state_layer_ids", (2, layers // 2, layers - 3))
        )
        if tuple(sorted(set(self.layers))) != self.layers or not all(
            0 <= i < layers for i in self.layers
        ):
            raise ValueError("invalid EAGLE-3 auxiliary layer indices")
        self.target, self.device, self.dtype = target, device, dtype
        self.heads, self.kv_heads, self.dim = (
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg["head_dim"],
        )
        self.eps = cfg["rms_norm_eps"]
        weights = {}
        for file in root.glob("*.safetensors"):
            with safe_open(file, framework="pt") as handle:
                for key in handle.keys():
                    if key != "t2d":
                        weights[key] = handle.get_tensor(key)

        def weight(name):
            return weights.pop(name).to(device=device, dtype=dtype)

        prefix = (
            "midlayer." if "midlayer.hidden_norm.weight" in weights else "layers.0."
        )
        self.input_norm = weight(prefix + "input_layernorm.weight")
        self.hidden_norm = weight(prefix + "hidden_norm.weight")
        self.post_norm = weight(prefix + "post_attention_layernorm.weight")
        self.norm = weight("norm.weight")
        self.fc = weight("fc.weight")
        if self.fc.shape != (h, h * len(self.layers)):
            raise ValueError(
                "EAGLE-3 feature projection does not match the target layers"
            )
        attn = prefix + "self_attn."
        self.qkv = torch.cat(
            [weight(attn + op + "_proj.weight") for op in ("q", "k", "v")]
        )
        self.o = weight(attn + "o_proj.weight")
        mlp = prefix + "mlp."
        self.gate_up = torch.cat(
            [weight(mlp + op + "_proj.weight") for op in ("gate", "up")]
        )
        self.down = weight(mlp + "down_proj.weight")
        self.head = weight("lm_head.weight")
        self.embedding = (
            weight("embed_tokens.weight")
            if "embed_tokens.weight" in weights
            else target.embed_tokens.weight
        )
        vocab = torch.arange(self.head.shape[0])
        if "d2t" in weights:
            vocab += weights["d2t"].long()
        if vocab.min() < 0 or vocab.max() >= cfg["vocab_size"]:
            raise ValueError(
                "EAGLE-3 vocabulary mapping is outside the target vocabulary"
            )
        self.vocab = vocab.to(device)
        self.bytes = sum(
            tensor.numel() * tensor.element_size()
            for name, tensor in vars(self).items()
            if isinstance(tensor, torch.Tensor)
            and (name != "embedding" or tensor is not target.embed_tokens.weight)
        )

    def allocate(self, pages, page_size):
        self.page_size = page_size
        self.k, self.v = torch.zeros(
            (2, pages, page_size, self.kv_heads, self.dim),
            device=self.device,
            dtype=self.dtype,
        ).unbind()

    def _run(self, feature, ids, start, pages, *, propose):
        end = start + len(ids)
        pos = torch.arange(start, end, device=self.device)
        tokens = torch.as_tensor(ids, device=self.device)
        embeds = F.rms_norm(
            F.embedding(tokens, self.embedding),
            self.input_norm.shape,
            self.input_norm,
            self.eps,
        )
        hidden = F.rms_norm(feature, self.hidden_norm.shape, self.hidden_norm, self.eps)
        combined = torch.cat([embeds, hidden], dim=-1)
        kv = self.kv_heads * self.dim
        q_size = self.heads * self.dim
        if propose:
            q, k, v = F.linear(combined, self.qkv).split([q_size, kv, kv], dim=-1)
        else:
            k, v = F.linear(combined, self.qkv[q_size:]).chunk(2, dim=-1)
        cos, sin = self.target.cos[start:end], self.target.sin[start:end]
        slots = (
            pages[pos // self.page_size].long() * self.page_size + pos % self.page_size
        )
        self.k.flatten(0, 1).index_copy_(
            0, slots, rotary(k.unflatten(-1, (self.kv_heads, self.dim)), cos, sin)
        )
        self.v.flatten(0, 1).index_copy_(
            0, slots, v.unflatten(-1, (self.kv_heads, self.dim))
        )
        if not propose:
            return None
        q = rotary(q.unflatten(-1, (self.heads, self.dim)), cos, sin)
        k, v = _gather_prefix(self.k, self.v, pages, end, self.page_size)
        attn = (
            F.scaled_dot_product_attention(
                q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), enable_gqa=True
            )
            .transpose(0, 1)
            .flatten(1)
        )
        residual = feature + F.linear(attn, self.o)
        x = F.rms_norm(residual, self.post_norm.shape, self.post_norm, self.eps)
        gate, up = F.linear(x, self.gate_up).chunk(2, dim=-1)
        feedback = residual + F.linear(F.silu(gate) * up, self.down)
        x = F.rms_norm(feedback, self.norm.shape, self.norm, self.eps)
        token = self.vocab[F.linear(x, self.head).argmax(dim=-1)].item()
        return token, feedback

    def propose(self, scheduled):
        req = scheduled.req
        feature, token = req.eagle_feature, req.token_ids[-1]
        pages = torch.tensor(req.block_ids, device=self.device)
        start = scheduled.num_computed - 1
        for i in range(scheduled.num_draft):
            token, feature = self._run(feature, [token], start + i, pages, propose=True)
            scheduled.draft_ids.append(token)

    def update(self, scheduled, aux):
        req = scheduled.req
        start = scheduled.num_computed
        feature = F.linear(aux, self.fc)
        complete = scheduled.completes_prompt
        # The final confirmed row pairs with the correction or bonus token
        # next step. Partial prefill rows already know their next input.
        next_feature = feature[-1:].clone() if complete else None
        ids = (req.token_ids[start + 1 :] + scheduled.draft_ids)[: len(aux) - complete]
        feature = feature[: len(ids)]
        if req.eagle_feature is not None and not scheduled.num_draft:
            feature = torch.cat([req.eagle_feature, feature])
            ids = [req.token_ids[start], *ids]
            start -= 1
        if ids:
            pages = torch.tensor(req.block_ids, device=self.device)
            self._run(feature, ids, start, pages, propose=False)
        req.eagle_feature = next_feature
