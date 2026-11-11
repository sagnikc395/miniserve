"""Paged attention on top of `F.scaled_dot_product_attention`.

Two paths share the page pool:

- `torch_ref_attention`: per request, gather its pages into a dense prefix and
  run SDPA with a bottom-right causal mask. The correctness oracle, and the
  path prefill chunks take (a chunk is compute-bound, so the gather is noise).
- `_decode_attention`: every decode row of the step (query length 1) in ONE
  gather and ONE SDPA call, with a key-padding mask over the rows' different
  context lengths. The mask costs nothing on the MPS kernel (measured 1.34 ms
  with and without, B=16, 2048 keys).

The gather itself uses `index_select`, not advanced indexing: on MPS
`pool[blocks]` runs an index kernel per gathered page and is 7-8x slower than
`pool.index_select(0, blocks)` for the same bytes (551 us vs 65 us at 2048
keys), and a 2-D index `pool[block_table]` is another 10x worse. That one
substitution is most of the win over the previous backend (docs/V2.md).
"""

import torch
import torch.nn.functional as F

from miniserve.attention.backends import AttentionFn


def _gather_prefix(k_cache, v_cache, block_table_row, kv_len, block_size):
    """Gather one request's live pages into a dense [kv_len, Hkv, D] prefix."""
    blocks = block_table_row[: -(-kv_len // block_size)]
    k = k_cache.index_select(0, blocks).flatten(0, 1)[:kv_len]
    v = v_cache.index_select(0, blocks).flatten(0, 1)[:kv_len]
    return k, v


def _decode_attention(q_rows, k_cache, v_cache, meta, scale):
    """All decode rows of the step through one SDPA.

    q_rows: [Bd, H, D], one query per decode request, in `meta.decode_rows`
    order. Returns [Bd, H, D].
    """
    Bd, H, D = q_rows.shape
    Hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    kv_len = meta.decode_kv_len  # max_blocks * block_size for these rows

    # one gather for the whole batch: [Bd * max_blocks, bs, Hkv, D]
    k = k_cache.index_select(0, meta.decode_block_index).view(Bd, kv_len, Hkv, D)
    v = v_cache.index_select(0, meta.decode_block_index).view(Bd, kv_len, Hkv, D)

    out = F.scaled_dot_product_attention(
        q_rows[:, :, None, :],  # [Bd, H, 1, D]
        k.transpose(1, 2),  # [Bd, Hkv, kv_len, D], a view, unit last stride
        v.transpose(1, 2),
        attn_mask=meta.decode_mask,
        scale=scale,
        enable_gqa=True,
    )
    return out[:, :, 0, :]


def _batched_attention(q, k_cache, v_cache, meta, scale, q_len):
    """One SDPA over the whole batch for a uniform query length > 1.

    Speculative verification uses this: every request runs the same k+1
    queries against its own context, bottom-right causal.
    """
    H, Hkv = q.shape[1], k_cache.shape[2]
    block_size = k_cache.shape[1]
    device = q.device

    seq_lens = meta.seq_lens_cpu
    batch = meta.num_seqs
    max_kv = max(seq_lens)
    total_q = batch * q_len

    # [B, H, Q, D]
    q_b = q[:total_q].view(batch, q_len, H, -1).transpose(1, 2)

    ks, vs = [], []
    for i in range(batch):
        kv_len = seq_lens[i]
        k, v = _gather_prefix(k_cache, v_cache, meta.block_table[i], kv_len, block_size)
        if kv_len < max_kv:
            pad = max_kv - kv_len
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
        # [Hkv, max_kv, D]
        ks.append(k.transpose(0, 1))
        vs.append(v.transpose(0, 1))

    k_b = torch.stack(ks)  # [B, Hkv, max_kv, D]
    v_b = torch.stack(vs)

    # bottom-right causal: this step's query j is at absolute position
    # kv_len - q_len + j, so it may read keys 0 .. that position
    key_pos = torch.arange(max_kv, device=device)
    lens = torch.tensor(seq_lens, device=device)
    q_pos = lens[:, None] - q_len + torch.arange(q_len, device=device)[None, :]
    allowed = key_pos[None, None, :] <= q_pos[:, :, None]
    # drop the padding of shorter sequences
    allowed &= key_pos[None, None, :] < lens[:, None, None]
    mask = allowed[:, None, :, :]  # [B, 1, Q, max_kv]

    out = F.scaled_dot_product_attention(
        q_b, k_b, v_b, attn_mask=mask, scale=scale, enable_gqa=True
    )
    return out.transpose(1, 2).reshape(total_q, H, -1)


def _prefill_rows(q, k_cache, v_cache, meta, scale, rows, out):
    """Per-request SDPA for the rows with more than one query (prefill chunks)."""
    bs = k_cache.shape[1]
    qsl, seq_lens = meta.query_start_loc_cpu, meta.seq_lens_cpu
    for i in rows:
        s, e, kv_len = qsl[i], qsl[i + 1], seq_lens[i]
        q_len = e - s
        k, v = _gather_prefix(k_cache, v_cache, meta.block_table[i], kv_len, bs)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        if q_len == kv_len:
            mask = None  # square causal: SDPA's own is_causal
        else:
            # bottom right causal, this step's queries are the last q_len
            # positions of a length kv_len sequence
            q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)
            mask = torch.arange(kv_len, device=q.device)[None, :] <= q_pos[:, None]
        sdpa = F.scaled_dot_product_attention(
            q[s:e].transpose(0, 1),
            k,
            v,
            attn_mask=mask,
            is_causal=mask is None,
            scale=scale,
            enable_gqa=True,
        )
        out[s:e] = sdpa.transpose(0, 1)


def torch_ref_attention(
    q,  # [T, H, D]
    k_cache,
    v_cache,
    meta,
    scale,
):
    """
    Paged attention reference.

    q:        [T, H, D]              packed queries for this step
    k/v_cache:[n_pages, bs, Hkv, D]  paged pool
    meta:     query_start_loc, seq_lens, block_table
    scale:    1/sqrt(D)

    For each request: gather its pages into a dense prefix, build a
    bottom-right causal mask, call SDPA. Slow (Python loop, copy of
    every context, host sync) but easy to verify.
    """
    out = torch.empty_like(q)

    H, Hkv, bs = q.shape[1], k_cache.shape[2], k_cache.shape[1]

    # qsl[i]:qsl[i+1] = this request's slice of packed q
    # seq_lens[i]     = full context length after this step (kv_len)
    qsl, seq_lens = meta.query_start_loc_cpu, meta.seq_lens_cpu

    for i in range(meta.num_seqs):
        s, e, kv_len = qsl[i], qsl[i + 1], seq_lens[i]
        q_len = e - s

        k, v = _gather_prefix(k_cache, v_cache, meta.block_table[i], kv_len, bs)

        # SDPA wants [H, kv_len, D]
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)

        # decode: one query row sees every key, so the mask only costs time
        if q_len == 1 or q_len == kv_len:
            mask = None
        else:
            # bottom right causal, this step's queries are the last q_len
            # positions of a length kv_len sequence
            q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)
            mask = torch.arange(kv_len, device=q.device)[None, :] <= q_pos[:, None]

        sdpa = F.scaled_dot_product_attention(
            q[s:e].transpose(0, 1),
            k,
            v,
            attn_mask=mask,
            is_causal=q_len == kv_len and q_len > 1,
            scale=scale,
            enable_gqa=True,
        )
        out[s:e] = sdpa.transpose(0, 1)

    return out


def paged_sdpa_attention() -> AttentionFn:
    """The SDPA backend's entry in the registry.

    Decode rows go through one batched call; prefill chunks (usually one or
    two per step) run per request; a uniform query length above 1 (speculative
    verification) uses the batched bottom-right-causal path.
    """

    def _attention(q, k_cache, v_cache, meta, scale):
        decode_rows, prefill_rows = meta.decode_rows, meta.prefill_rows
        if decode_rows is None:
            # metadata built without the step split (demos, tests): behave
            # like the reference on uniform q_len > 1, else per request
            qsl = meta.query_start_loc_cpu
            q_lens = [qsl[i + 1] - qsl[i] for i in range(meta.num_seqs)]
            if q_lens and len(set(q_lens)) == 1 and q_lens[0] > 1:
                return _batched_attention(q, k_cache, v_cache, meta, scale, q_lens[0])
            return torch_ref_attention(q, k_cache, v_cache, meta, scale)

        if not prefill_rows:
            # pure decode: rows are packed one query each, in order
            return _decode_attention(q, k_cache, v_cache, meta, scale)

        out = torch.empty_like(q)
        if decode_rows:
            idx = meta.decode_q_index
            out[idx] = _decode_attention(
                q.index_select(0, idx), k_cache, v_cache, meta, scale
            )
        _prefill_rows(q, k_cache, v_cache, meta, scale, prefill_rows, out)
        return out

    return _attention
