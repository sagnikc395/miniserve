from functools import cache

import torch

from miniserve.attention.paged_sdpa import paged_sdpa_attention


@cache
def _kernel(dtype):
    scalar = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}[
        dtype
    ]
    return torch.mps.compile_shader(_SOURCE.replace("scalar_t", scalar))


def metal_attention():
    sdpa = paged_sdpa_attention()

    def attention(q, k, v, meta, scale):
        # shortcut: mixed batches and unsupported head widths use SDPA until a Metal kernel handles them.
        if (
            q.device.type != "mps"
            or not meta.decode_rows
            or meta.prefill_rows
            or q.shape[-1] > 256
            or q.shape[-1] % 4
        ):
            return sdpa(q, k, v, meta, scale)
        batch, heads, dim = q.shape
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        shader = _kernel(q.dtype)
        tiles = (meta.max_seq_len + 127) // 128
        partial = torch.empty(
            (batch * heads, tiles, dim + 2), device=q.device, dtype=torch.float32
        )
        shader.paged_decode(
            q.contiguous(),
            k,
            v,
            meta.block_table,
            meta.cu_seqlens_k,
            out,
            partial,
            heads,
            k.shape[2],
            dim,
            k.shape[1],
            meta.block_table.shape[1],
            tiles,
            scale,
            threads=(batch * heads * 256, tiles),
            group_size=(256, 1),
        )
        if tiles > 1:
            shader.merge_tiles(
                partial,
                out,
                dim,
                tiles,
                threads=(dim, batch * heads),
                group_size=(min(dim, 32), 1),
            )
        return out

    return attention


_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

kernel void paged_decode(
    device const scalar_t *q,
    device const scalar_t *k,
    device const scalar_t *v,
    device const int *table,
    device const int *cu_lens,
    device scalar_t *out,
    device float *partials,
    constant long &heads,
    constant long &kv_heads,
    constant long &dim,
    constant long &page_size,
    constant long &table_width,
    constant long &tiles,
    constant float &scale,
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint lanes = 32, simds = 8, max_dim = 256, vector_width = 4;
    uint seq = group.x / heads;
    uint kv_head = (group.x % heads) / (heads / kv_heads);
    uint length = cu_lens[seq + 1] - cu_lens[seq];
    uint base = group.x * dim;
    uint first = group.y * 128;
    uint end = min(length, first + 128);
    device float *tile = partials + (group.x * tiles + group.y) * (dim + 2);
    if (first >= end) {
        if (simd == 0 && lane == 0) {
            tile[dim] = -INFINITY;
            tile[dim + 1] = 0;
        }
        return;
    }
    device const int *pages = table + seq * table_width;
    using Vector = vec<scalar_t, vector_width>;
    device const Vector *qv = reinterpret_cast<device const Vector *>(q);
    device const Vector *kv = reinterpret_cast<device const Vector *>(k);
    device const Vector *vv = reinterpret_cast<device const Vector *>(v);
    uint vectors = dim / vector_width;
    float4 acc[max_dim / (lanes * vector_width)] = {};
    float4 query[max_dim / (lanes * vector_width)] = {};
    for (uint d = lane; d < vectors; d += lanes)
        query[d / lanes] = float4(qv[group.x * vectors + d]);

    float peak = -INFINITY, mass = 0;
    for (uint pos = first + simd; pos < end; pos += simds) {
        uint slot = pages[pos / page_size] * page_size + pos % page_size;
        uint offset = (slot * kv_heads + kv_head) * vectors;
        float score = 0;
        for (uint d = lane; d < vectors; d += lanes)
            score += dot(query[d / lanes], float4(kv[offset + d]));
        score = simd_sum(score) * scale;
        float next_peak = max(peak, score);
        float prev_weight = fast::exp(peak - next_peak);
        float weight = fast::exp(score - next_peak);
        mass = mass * prev_weight + weight;
        for (uint d = lane; d < vectors; d += lanes)
            acc[d / lanes] = acc[d / lanes] * prev_weight + weight * float4(vv[offset + d]);
        peak = next_peak;
    }

    threadgroup float4 partial[simds][max_dim / vector_width];
    threadgroup float peaks[simds], masses[simds];
    for (uint d = lane; d < vectors; d += lanes)
        partial[simd][d] = acc[d / lanes];
    if (lane == 0) {
        peaks[simd] = peak;
        masses[simd] = mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = simd * lanes + lane;
    if (d < vectors) {
        float global_peak = peaks[0], norm = 0;
        float4 sum = 0;
        for (uint i = 1; i < simds; ++i)
            global_peak = max(global_peak, peaks[i]);
        for (uint i = 0; i < simds; ++i) {
            float weight = fast::exp(peaks[i] - global_peak);
            sum += weight * partial[i][d];
            norm += weight * masses[i];
        }
        if (tiles == 1) {
            reinterpret_cast<device Vector *>(out)[base / vector_width + d] = Vector(sum / norm);
        } else {
            for (uint element = 0; element < vector_width; ++element)
                tile[d * vector_width + element] = sum[element];
            if (d == 0) {
                tile[dim] = global_peak;
                tile[dim + 1] = norm;
            }
        }
    }
}

kernel void merge_tiles(
    device const float *partials,
    device scalar_t *out,
    constant long &dim,
    constant long &tiles,
    uint2 id [[thread_position_in_grid]]
) {
    device const float *row = partials + id.y * tiles * (dim + 2);
    float peak = -INFINITY;
    for (uint t = 0; t < tiles; ++t)
        peak = max(peak, row[t * (dim + 2) + dim]);
    float sum = 0, norm = 0;
    for (uint t = 0; t < tiles; ++t) {
        device const float *tile = row + t * (dim + 2);
        if (tile[dim + 1] != 0) {
            float weight = fast::exp(tile[dim] - peak);
            sum += weight * tile[id.x];
            norm += weight * tile[dim + 1];
        }
    }
    out[id.y * dim + id.x] = scalar_t(sum / norm);
}
"""
