import time

import numpy as np
import torch

from miniserve.attention.backends import get_attention_fn
from miniserve.attention.forward_context import set_forward_context
from miniserve.attention.metadata import AttnMetadata
from miniserve.model.loader import load_model
from miniserve.model.sampling import sample
from miniserve.platform import device_memory, empty_device_cache, synchronize
from miniserve.runner import memory


class ModelRunner:
    # turns the scheduler's decisions into GPU tensors
    # and then runs the model

    def __init__(self, cfg):
        self.cfg = cfg
        # the device the whole runner lives on: cuda, mps or cpu
        self.device = cfg.device
        torch.manual_seed(cfg.seed)

        self.attn_fn = get_attention_fn(cfg.attention_backend)

        # load the model
        self.model = load_model(
            cfg.model,
            cfg.dtype,
            cfg.max_model_len,
            device=self.device,
            attn_fn=self.attn_fn,
            quant=cfg.quantization,
            compile_chains=cfg.decode_backend == "compiled",
        )
        self.eagle = None
        if cfg.eagle_model:
            from miniserve.model.eagle import Eagle

            self.eagle = Eagle(cfg.eagle_model, self.model, cfg.dtype, self.device)

        # the loader's transients (checkpoint tensors in their saved dtype,
        # quantization scratch) are gone; give them back before the KV sizing
        # pass reads the high-water mark. The order matters on MPS: the
        # driver only releases after the queued work has drained.
        synchronize(self.device)
        empty_device_cache(self.device)
        self.weight_bytes = sum(
            t.numel() * t.element_size()
            for t in [*self.model.parameters(), *self.model.buffers()]
        )
        if self.eagle:
            self.weight_bytes += self.eagle.bytes

        # get the model config
        mc = self.model.cfg

        # get the metadata
        self.H, self.Hkv = mc.num_attention_heads, mc.num_key_value_heads
        self.p = getattr(mc, "head_dim", None) or mc.hidden_size // self.H
        self.num_layers = mc.num_hidden_layers

        # set the max blocks per sequence (if our model supports lens upto 1024, and our block size
        # is 256, we can have at most 4 blocks)
        self.max_blocks_per_seq = -(-cfg.max_model_len // cfg.block_size)

        # build persistent buffers for the decode path
        N, S = cfg.max_num_batched_tokens, cfg.max_num_seqs

        # helper method to create an input with a given shape
        def z(*shape, dt=torch.int32):
            return torch.zeros(*shape, dtype=dt, device=self.device)

        # create some dummy inputs to act as our buffers; when we are decoding,
        # this lets CUDA graphs reuse the same addresses every step
        self.input_ids, self.positions = z(N, dt=torch.int64), z(N, dt=torch.int64)
        self.slot_mapping = z(N, dt=torch.int64)
        # when we are decoding, we do it on the CPU
        self.query_start_loc, self.cu_seqlens_k = z(S + 1), z(S + 1)
        self.block_table = z(S, self.max_blocks_per_seq)

        # host-side staging for the same buffers. `_prepare` fills these with
        # slice assignments and ships them with one copy each, instead of
        # building a Python list and a fresh tensor per field per step
        # (docs/V2.md P7)
        self.h_input_ids = np.zeros(N, dtype=np.int64)
        self.h_positions = np.zeros(N, dtype=np.int64)
        self.h_slots = np.zeros(N, dtype=np.int64)
        self.h_qsl = np.zeros(S + 1, dtype=np.int32)
        self.h_cu_k = np.zeros(S + 1, dtype=np.int32)
        self.h_block_table = np.zeros((S, self.max_blocks_per_seq), dtype=np.int32)
        # key positions 0..max_model_len-1, for the decode padding mask
        self.key_pos = torch.arange(
            self.max_blocks_per_seq * cfg.block_size, device=self.device
        )

        # a place to store the graphs : batch size -> (graph, output tensor)
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}

    @torch.inference_mode()
    def allocate_kv_cache(self):
        # we first have to allocate the KV Cache
        # run the largest possible batch without a cache, measure peak memory
        # created by the activations and intermediate computations and give the
        # rest to KV (up to the set gpu_memory_utilization)
        device, cfg = self.device, self.cfg

        # 1. ensure that ATTN_META is just None for now
        with set_forward_context(None):
            # reset the status (CUDA keeps a persistent high-water mark)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            elif device.type == "mps":
                torch.mps.synchronize()

            # measure the high water mark of weights + activations + workspace
            # for the largest packed step we will ever run
            n = cfg.max_num_batched_tokens
            result = self.model(
                self.input_ids[:n], self.positions[:n],
                self.eagle.layers if self.eagle else (),
            )
            h = result[0] if self.eagle else result

            # logits path sized for a full decode batch (one row per seq slot)
            sample_rows = cfg.max_num_seqs * (1 + cfg.eagle_tokens if self.eagle else 1)
            logits = self.model.logits(h[:sample_rows]).softmax(-1)

            # read the high-water mark, then drop the profiling tensors below.
            # CUDA keeps an explicit peak counter; on MPS the driver allocation
            # never shrinks, so it acts as one.
            if device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(device)
                free, total = torch.cuda.mem_get_info(device)
                # total -> whole GPU
                # free -> unused right now
                # reserved -> torch's caching allocator arena
                # other -> bytes held by someone else (or untracked)
                other = total - free - torch.cuda.memory_reserved(device)
            else:
                total = device_memory(device)[0]
                # MPS uses unified memory: recommended_max_memory() is Metal's
                # working-set budget. There is also no peak counter, but the
                # driver allocation never shrinks, so it is the high-water mark
                # of weights + activations.
                if device.type == "mps":
                    torch.mps.synchronize()
                    peak = torch.mps.driver_allocated_memory()
                else:
                    # CPU is a debugging path; just account for the weights.
                    peak = self.weight_bytes
                other = 0

        # drop the tensors; the peak has already been recorded
        del logits, h, result

        # bytes per page: K and V, every layer, block_size tokens, one KV head
        # per group, head_dim each, in the configured dtype
        bytes_per_block = memory.kv_cache_bytes_per_block(
            self.num_layers,
            cfg.block_size,
            self.Hkv,
            self.p,
            cfg.dtype,
        )
        if self.eagle:
            bytes_per_block += memory.kv_cache_bytes_per_block(
                1, cfg.block_size, self.eagle.kv_heads, self.eagle.dim, cfg.dtype
            )

        # never allocate more pages than the scheduler could ever hand out;
        # the +1 is the reserved null page 0.
        max_blocks = cfg.max_num_seqs * self.max_blocks_per_seq + 1
        budget = memory.kv_cache_budget(total, cfg.gpu_memory_utilization, other, peak)
        num_blocks = memory.num_blocks(budget, bytes_per_block, max_blocks)

        if num_blocks < 2:
            raise RuntimeError(
                "not enough memory for a KV cache: "
                f"budget={budget / 2**30:.2f} GB after {peak / 2**30:.2f} GB of "
                f"weights and activations, bytes_per_block={bytes_per_block}, "
                f"device={device}. Raise gpu_memory_utilization, lower "
                "max_model_len or max_num_seqs, or use --quantization int8."
            )

        # every layer gets one tensor shaped [2, num_blocks, block_size, Hkv, D].
        # All layers share the same page ids, so one block table serves them all.
        shape = (2, num_blocks, cfg.block_size, self.Hkv, self.p)
        if self.eagle:
            self.eagle.allocate(num_blocks, cfg.block_size)
        for layer in self.model.layers:
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
            if attn is not None:
                attn.kv_cache = torch.zeros(shape, dtype=cfg.dtype, device=device)

        print(
            f"[miniserve] weights: {self.weight_bytes / 2**30:.1f} GB, "
            f"peak with activations: {peak / 2**30:.1f} GB; "
            f"KV Cache: {num_blocks} blocks x {cfg.block_size} tokens "
            f"= {num_blocks * cfg.block_size} tokens "
            f"({num_blocks * bytes_per_block / 2**30:.1f} GB)"
        )

        self.num_blocks = num_blocks
        return num_blocks

    def _prepare(self, batch, pad_to=0, forward_graph=False):
        """Pack the scheduled requests into one token stream.

        Returns (T, meta, logit_rows, sampled): T packed tokens, the attention
        metadata, the packed row index of each request whose sample is real
        this step, and the batch indices those rows belong to. A chunked
        prefill that stops mid-prompt gets no logit row at all, so the LM head
        never runs for a sample the engine would throw away (docs/V2.md P5).
        """
        bs = self.cfg.block_size
        B = max(len(batch), pad_to)
        dev = self.device

        ids, pos, slots = self.h_input_ids, self.h_positions, self.h_slots
        qsl, cu_k = self.h_qsl, self.h_cu_k
        bt = self.h_block_table
        bt[:B] = 0
        qsl[0] = 0
        cu_k[0] = 0

        seq_lens = []
        logit_rows, sampled = [], []
        decode_rows, prefill_rows = [], []
        t = 0
        for i, s in enumerate(batch):
            start, n = s.num_computed, s.num_new
            p = np.arange(start, start + n)
            blocks = np.asarray(s.req.block_ids, dtype=np.int32)

            # 1. pack together each batch into a single stream
            live = s.req.token_ids[start : start + n]
            ids[t : t + n] = live + s.draft_ids
            pos[t : t + n] = p
            # slot = page * bs + offset, destination of index_copy_ for each
            # new token
            slots[t : t + n] = blocks[p // bs] * bs + p % bs
            # page-table row
            bt[i, : len(blocks)] = blocks

            t += n
            # request i owns q[qsl[i]:qsl[i+1]]
            qsl[i + 1] = t
            # kv_len after this step's write
            kv_len = start + n
            seq_lens.append(kv_len)
            cu_k[i + 1] = cu_k[i] + kv_len

            if n == 1:
                decode_rows.append(i)
            else:
                prefill_rows.append(i)
            # last packed row -> the rows we project through the LM head, but
            # only when the sample is real (the prompt ends in this step)
            if s.completes_prompt:
                logit_rows.append(t - 1)
                sampled.append(i)

        for i in range(len(batch), pad_to):
            ids[t] = 0
            pos[t] = 0
            slots[t] = 0
            t += 1
            qsl[i + 1] = t
            seq_lens.append(1)
            cu_k[i + 1] = cu_k[i] + 1
            decode_rows.append(i)

        T = t
        # now need to write this to persistent buffers
        # fixed addresses for CUDA graphs
        self.input_ids[:T].copy_(torch.from_numpy(ids[:T]))
        self.positions[:T].copy_(torch.from_numpy(pos[:T]))
        self.slot_mapping[:T].copy_(torch.from_numpy(slots[:T]))
        self.query_start_loc[: B + 1].copy_(torch.from_numpy(qsl[: B + 1]))
        self.cu_seqlens_k[: B + 1].copy_(torch.from_numpy(cu_k[: B + 1]))
        self.block_table[:B].copy_(torch.from_numpy(bt[:B]))

        # build the attn metadata
        max_seq = self.cfg.max_model_len if forward_graph else max(seq_lens or [1])

        meta = AttnMetadata(
            self.slot_mapping[:T],
            self.query_start_loc[: B + 1],
            self.cu_seqlens_k[: B + 1],
            self.block_table[:B],
            B,
            max(s.num_new for s in batch) if batch else 1,  # max_query_len
            max_seq,
            qsl[: B + 1].tolist(),
            seq_lens,  # host copies for torch_ref
            decode_rows,
            prefill_rows,
        )

        metal_decode = (
            self.cfg.attention_backend == "metal" and not prefill_rows
            and self.p <= 256 and self.p % 4 == 0
        )
        if decode_rows and not metal_decode:
            # everything the batched decode path needs, built once per step:
            # the decode rows' page ids as one flat index, and a key-padding
            # mask over their (different) context lengths
            lens = np.array([seq_lens[i] for i in decode_rows], dtype=np.int64)
            max_blocks = int(-(-lens.max() // bs))
            if forward_graph:
                max_blocks = self.max_blocks_per_seq
            rows = torch.as_tensor(decode_rows, device=dev)
            meta.decode_block_index = (
                self.block_table[:B, :max_blocks].index_select(0, rows).reshape(-1)
            )
            kv_len = max_blocks * bs
            meta.decode_kv_len = kv_len
            lens_t = torch.from_numpy(lens).to(dev)
            meta.decode_mask = (self.key_pos[:kv_len][None, :] < lens_t[:, None])[
                :, None, None, :
            ]
            if prefill_rows:
                meta.decode_q_index = torch.as_tensor(
                    [qsl[i] for i in decode_rows], device=dev, dtype=torch.long
                )

        return T, meta, logit_rows, sampled

    @torch.inference_mode()
    def graph_sizes(self):
        # decode graph bucket sizes: fine-grained at the bottom (1,2,4) where
        # small batches are common, then every 8 up to max_num_seqs
        max_seqs = self.cfg.max_num_seqs
        sizes = sorted({1, 2, 4, max_seqs} | set(range(8, max_seqs + 1, 8)))
        return [s for s in sizes if s <= max_seqs]

    @torch.inference_mode()
    def capture_cuda_graphs(self):
        t = time.time()

        # start with the worst case and let the smaller graphs share its pool
        pool = torch.cuda.graph_pool_handle()

        for batch_size in reversed(self.graph_sizes()):
            T, meta, _, _ = self._prepare([], pad_to=batch_size, forward_graph=True)

            # the layers read the descriptor back through the context var, so
            # the capture has to run inside the same binding as the warmup pass
            with set_forward_context(meta):
                self.model(self.input_ids[:T], self.positions[:T])
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    out = self.model(self.input_ids[:T], self.positions[:T])

            # this graph reads the buffers defined above and writes to `out`
            self.graphs[batch_size] = (g, out)

        print(
            f"[miniserve] captured ({len(self.graphs)}) decode CUDA graphs "
            f"in ({time.time() - t:.2f}) s."
        )

    @torch.inference_mode()
    def run(self, batch):
        """Run one step. Returns sampled batch indices, their token lists and logits."""
        eagle_rows = [
            i for i, s in enumerate(batch)
            if self.eagle and s.req.params.max_tokens > 1
            and not (s.req.params.trace or s.req.params.return_logprobs
                     or s.req.params.forced_token_ids or s.req.params.max_thinking_tokens is not None)
        ]
        for s in batch:
            if s.num_draft:
                self.eagle.propose(s)

        aux = None
        # if every request is decoding, we can use a captured graph
        is_decode = all(s.num_new == 1 for s in batch)

        size = next((s for s in self.graph_sizes() if s >= len(batch)), None)

        if self.graphs and is_decode and size is not None:
            T, meta, rows, sampled = self._prepare(
                batch, pad_to=size, forward_graph=True
            )
            graph, out = self.graphs[size]
            with set_forward_context(meta):
                graph.replay()
            hidden = out
        else:
            T, meta, rows, sampled = self._prepare(batch)
            with set_forward_context(meta):
                result = self.model(self.input_ids[:T], self.positions[:T],
                                    self.eagle.layers if eagle_rows else ())
                if eagle_rows:
                    hidden, aux = result
                else:
                    hidden = result

        offsets, projection_rows = [], []
        for i, row in zip(sampled, rows):
            offsets.append(len(projection_rows))
            projection_rows.extend(range(row - batch[i].num_draft, row + 1))
        all_logits = self.model.logits(hidden[projection_rows]) if sampled else None
        drafts = len(projection_rows) != len(sampled)
        logits = all_logits[offsets] if drafts else all_logits

        # teacher forcing: each request may force the token at its current
        # generation index; None means sample normally
        params, forced = [], []
        for i in sampled:
            p = batch[i].req.params
            params.append(p)
            step = len(batch[i].req.output_ids)
            if p.forced_token_ids and step < len(p.forced_token_ids):
                forced.append(p.forced_token_ids[step])
            else:
                forced.append(None)

        rejected = {}
        if drafts:
            # The drafter proposes a single token at each position. Sampling
            # from the target and accepting only a match preserves the
            # target distribution, including the correction on a mismatch.
            expanded_params = [
                p for i, p in zip(sampled, params) for _ in range(1 + batch[i].num_draft)
            ]
            expanded_forced = [
                f for i, f in zip(sampled, forced) for _ in range(1 + batch[i].num_draft)
            ]
            predicted = sample(all_logits, expanded_params, token_ids=expanded_forced)
            tokens = [predicted[offset] for offset in offsets]
        else:
            overrides = forced if any(f is not None for f in forced) else None
            tokens = sample(logits, params, token_ids=overrides) if sampled else []
        outputs = []
        for i, offset, token in zip(sampled, offsets, tokens):
            s = batch[i]
            if not s.num_draft:
                outputs.append([token])
                continue
            verified = predicted[offset:offset + s.num_draft + 1]
            accepted = next((j for j, (draft, actual) in enumerate(zip(s.draft_ids, verified))
                             if draft != actual), s.num_draft)
            outputs.append(verified[:accepted + 1])
            rejected[i] = s.num_draft - accepted
        for i in eagle_rows:
            start, end = meta.query_start_loc_cpu[i:i + 2]
            self.eagle.update(batch[i], aux[start:end - rejected.get(i, 0)])
        return sampled, outputs, logits
