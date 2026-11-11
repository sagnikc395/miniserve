import glob
import os
import re
import warnings
from contextlib import contextmanager

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig

from miniserve.model.quant import QLinear, write_rows
from miniserve.model.transformer import Model

# layers.<i>.mlp.experts.<j>.<down|gate|up>_proj.weight -> one MoE expert tensor
EXPERT_KEY = re.compile(
    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(down_proj|gate_proj|up_proj)\.weight"
)

# <module path>.<q|k|v|gate|up>_proj.<weight|bias> -> a slice of a fused projection
FUSED_KEY = re.compile(r"(.*)\.(q_proj|k_proj|v_proj|gate_proj|up_proj)\.(weight|bias)")

# <module path>.<o|down|lm_head...>.weight -> a whole (possibly quantized) linear
LINEAR_KEY = re.compile(r"(.*)\.(weight|bias)")

# which fused projection a checkpoint tensor belongs to, and its position in it
FUSED_PARTS = {
    "q_proj": ("qkv_proj", 0),
    "k_proj": ("qkv_proj", 1),
    "v_proj": ("qkv_proj", 2),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}

CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.txt"]


def checkpoint_path(name: str) -> str:
    """Local directory for a model id, downloading only what the loader reads."""
    if os.path.isdir(name):
        return name
    return snapshot_download(name, allow_patterns=CHECKPOINT_PATTERNS)


def checkpoint_dtype(name: str) -> torch.dtype | None:
    """The dtype a checkpoint was saved in, or None if the config does not say."""
    try:
        cfg = AutoConfig.from_pretrained(checkpoint_path(name))
    except Exception:
        return None
    value = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
    if isinstance(value, str):
        value = getattr(torch, value, None)
    return value if isinstance(value, torch.dtype) else None


def shard_config(cfg, tp_size: int, tp_rank: int, expert_parallel: bool):
    # tensor parallelism is not implemented yet; the single-GPU path never
    # reaches this, so fail loudly instead of loading a silently wrong model
    raise NotImplementedError(
        f"tensor parallelism is not implemented (tp_size={tp_size})"
    )


def load_shard(fh, key: str, tp_rank: int = 0, tp_size: int = 1) -> torch.Tensor:
    # this rank's slice of a checkpoint tensor. With tp_size == 1 that is the
    # whole tensor; sharding needs per-key split dimensions, which do not exist yet.
    if tp_size > 1:
        raise NotImplementedError(
            f"tensor parallelism is not implemented (tp_size={tp_size})"
        )
    return fh.get_tensor(key)


@contextmanager
def skip_init():
    """Build modules without running their random initialisers.

    Every parameter is overwritten from the checkpoint anyway, and kaiming
    init over 8B parameters on the device is seconds of wasted work (and on
    MPS a burst of allocations) before the first weight is even read.
    """
    saved = {}
    for cls in (nn.Linear, nn.Embedding):
        saved[cls] = cls.reset_parameters
        cls.reset_parameters = lambda self: None
    try:
        yield
    finally:
        for cls, fn in saved.items():
            cls.reset_parameters = fn


def load_model(
    name: str,
    dtype,
    max_position: int,
    tp_rank: int = 0,
    tp_size: int = 1,
    expert_parallel: bool = False,
    device=None,
    attn_fn=None,
    quant=None,
    compile_chains=False,
):
    # a utility function to load weights into our model (this rank's shard of them)
    path = checkpoint_path(name)

    cfg = AutoConfig.from_pretrained(path)

    if tp_size > 1:
        cfg = shard_config(cfg, tp_size, tp_rank, expert_parallel)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device), skip_init():
            model = Model(cfg, max_position, attn_fn, quant, compile_chains)
    finally:
        torch.set_default_dtype(torch.float32)

    # every tensor we expect the checkpoint to fill: parameters, plus the int8
    # weights, which are buffers
    targets = dict(model.named_parameters())
    targets.update(
        (n, b) for n, b in model.named_buffers() if n.endswith("weight")
    )
    loaded, unused = set(), []
    with torch.no_grad():
        for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            with safe_open(f, "pt", device=str(device)) as fh:
                for key in fh.keys():
                    name_ = key.removeprefix("model.")

                    # MoE -> seperate tensors per expert go into the layer's stacked w13/ w2
                    if m := EXPERT_KEY.fullmatch(name_):
                        moe = model.layers[int(m[1])].mlp
                        if moe.load_expert(int(m[2]), m[3], fh, key, tp_rank, tp_size):
                            loaded.add(
                                f"layers.{m[1]}.mlp.{'w2' if m[3] == 'down_proj' else 'w13'}"
                            )

                    # q/k/v and gate/up : each goes into its row range of the fused projection.
                    # load shard still sees the original name, so under tensor parallelism it
                    # returns this GPU's slice of q (or k, ...) and each GPU's fused weights ends up
                    # [its q heads; its k heads; its v heads] , never a cu of the stack
                    elif m := FUSED_KEY.fullmatch(name_):
                        module = model.get_submodule(m[1])
                        fused, part = FUSED_PARTS[m[2]]
                        sizes = (
                            module.qkv_sizes
                            if fused == "qkv_proj"
                            else module.gate_up_sizes
                        )
                        start = sum(sizes[:part])
                        write_rows(
                            getattr(module, fused),
                            m[3],
                            start,
                            load_shard(fh, key, tp_rank, tp_size),
                        )
                        loaded.add(f"{m[1]}.{fused}.{m[3]}")
                    elif name_ in targets:
                        m = LINEAR_KEY.fullmatch(name_)
                        owner = model.get_submodule(m[1]) if m else None
                        if isinstance(owner, QLinear):
                            write_rows(owner, m[2], 0, load_shard(fh, key, tp_rank, tp_size))
                        else:
                            targets[name_].copy_(load_shard(fh, key, tp_rank, tp_size))
                        loaded.add(name_)
                    else:
                        unused.append(key)

        # a tied head that the checkpoint did not ship separately: in fp mode
        # `logits` reads the embedding directly; in int8 mode quantize a copy
        if model.tie and hasattr(model, "lm_head") and "lm_head.weight" not in loaded:
            write_rows(model.lm_head, "weight", 0, model.embed_tokens.weight)
            loaded.add("lm_head.weight")

    # weigh the checkpoint never filled would silently stay random , so fail here
    # this is usually a new architeture whose names dont match ours
    missing = sorted(set(targets) - loaded)
    assert not missing, (
        f"{len(missing)} parameters not found in the checkpoints e.g. {missing[:3]}"
    )

    # the other directions : checkpoint tensors we have no place for. harmless for a tied lm_head
    # but eg: Qwen1.5-MoE's shared_expert would be silently dropped
    unused = [u for u in unused if not (model.tie and u == "lm_head.weight")]
    if unused and tp_rank == 0:
        warnings.warn(f"ignored {len(unused)} checkpoint tensors, e.g {unused[:3]}")
    return model.eval()


def to_gpu(data, dtype=None, device="mps") -> torch.Tensor:
    ## host data (list or numpy) -> GPU tensor
    t = torch.as_tensor(data, dtype=dtype)
    device = torch.device(device)
    # pin_memory() is a CUDA transfer optimisation and a no-op elsewhere
    if device.type == "cuda":
        t = t.pin_memory()
    return t.to(device, non_blocking=True)
