from dataclasses import dataclass

import torch


@dataclass
class AttnMetadata:
    # batch descriptor for one engine step, shared by every attention layer.

    # flat cache addresses for each of the T new tokens. (T-> Packed sequence length, eg: 6 tokens packed together)
    # slot = block_id * block_size + (t % block_size)
    slot_mapping: torch.Tensor

    # prefix sums of this step query lengths. request i owns q[qsl[i]:qsl[i+1]]
    query_start_loc: torch.Tensor  # [B+1]

    # prefix sums of full context lengths (kv_len)
    cu_seqlens_k: torch.Tensor

    # page table , Row i is req.block_ids padded to max_blocks , block / max_blocks
    # for every single sample, what blocks is it currently referencing
    # pad the shorter ones to the longer ones
    # padded to the max blocks
    block_table: torch.Tensor

    # live rows of block_table / entries in the cu_seqlens arrays
    # batch size
    num_seqs: int

    # max query input
    max_query_len: int

    # max(kv_len_i) this step; including the kvs
    max_seq_len: int

    # host copies so torch_ref can index in python without a GPU sync per request
    query_start_loc_cpu: list[int]

    # per request kv_len on host , not prefix summed
    # seq_lens_cpu[i] = cu_seqlens_k[i+1] - cu_seqlens_k[i]
    seq_lens_cpu: list[int]

    # the rows whose query length is exactly 1 (decode), and the rest, as
    # host lists; computed once per step so the backend does no per-layer work
    decode_rows: list[int] | None = None
    prefill_rows: list[int] | None = None

    # the decode rows' block tables as one flat index into the page pool,
    # [len(decode_rows) * max_blocks], and the key-padding mask for the same
    # rows, [len(decode_rows), 1, 1, max_blocks * block_size]. Both are built
    # once per step by the runner and reused by every layer.
    decode_block_index: torch.Tensor | None = None
    decode_mask: torch.Tensor | None = None
    decode_kv_len: int = 0

    # packed-row index of each decode row's single query (only needed on a
    # mixed step, when decode rows are interleaved with prefill chunks)
    decode_q_index: torch.Tensor | None = None
