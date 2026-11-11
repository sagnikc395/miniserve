import torch

from miniserve.sampling import SamplingParams

# candidates kept for the top-p path when top-k is off: the nucleus of a usable
# distribution is a few dozen tokens, so a few hundred is a safe bound and
# far cheaper than sorting the whole vocabulary (docs/V2.md P4)
_TOP_P_CANDIDATES = 512


def sample(logits, params: list[SamplingParams], token_ids=None):
    """Sample one token per row of `logits` ([B, V]).

    token_ids, when given, is a per-row list of forced token ids (teacher
    forcing for equivalence tests). A None entry samples normally.
    """
    if logits.shape[0] == 0:
        return []

    if all(p.temperature == 0 for p in params):
        tokens = logits.argmax(dim=-1).tolist()
    else:
        tokens = _sample_mixed(logits, params)

    if token_ids is not None:
        tokens = [
            int(forced) if forced is not None else tok
            for tok, forced in zip(tokens, token_ids)
        ]
    return tokens


def _sample_mixed(logits, params):
    """Per-row temperature / top-k / top-p, one batched call."""
    dev = logits.device
    V = logits.shape[-1]

    # one host-to-device copy for all per-row settings
    rows = torch.tensor(
        [
            [p.temperature or 1.0, p.top_k if p.top_k > 0 else V, p.top_p]
            for p in params
        ],
        device=dev,
        dtype=torch.float32,
    )
    temp, top_k, top_p = rows[:, 0], rows[:, 1], rows[:, 2]
    scaled = logits.float() / temp[:, None]

    # how many candidates we need to look at: every row's top-k, or a bounded
    # nucleus when top-k is off. Sorting 150k logits per row to pick from a few
    # dozen is the thing this avoids.
    k = max((p.top_k for p in params if p.top_k > 0), default=0)
    if any(p.top_k <= 0 and p.top_p < 1.0 for p in params):
        k = max(k, _TOP_P_CANDIDATES)
    if any(p.top_k <= 0 and p.top_p >= 1.0 and p.temperature > 0 for p in params):
        # plain temperature sampling wants the whole distribution: fall back
        # to the full sort rather than silently clipping the tail
        k = V
    k = max(1, min(k, V))

    cand_logits, cand_idx = scaled.topk(k, dim=-1)  # sorted descending
    probs = cand_logits.softmax(dim=-1)
    ranks = torch.arange(k, device=dev)[None, :]
    # exclusive cumulative mass: the token that crosses top_p is kept
    drop = (ranks >= top_k[:, None]) | (probs.cumsum(-1) - probs > top_p[:, None])
    drop[:, 0] = False  # the argmax always survives
    cand_logits = cand_logits.masked_fill(drop, float("-inf"))

    # Gumbel-Max: an exact draw from softmax(cand_logits)
    gumbel = -torch.empty_like(cand_logits).exponential_().log()
    choice = (cand_logits + gumbel).argmax(dim=-1)
    sampled = cand_idx.gather(1, choice[:, None])[:, 0]

    # rows with temperature 0 take their argmax, which is candidate 0
    greedy = torch.tensor([p.temperature == 0 for p in params], device=dev)
    return torch.where(greedy, cand_idx[:, 0], sampled).tolist()
