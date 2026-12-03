from collections import OrderedDict

from miniserve.core.sequence import Request


class KVCacheManager:
    def __init__(self, num_blocks, block_size, enable_caching):
        self.block_size = block_size
        self.enable_caching = enable_caching

        # so block 2 cannot be evicted while other requests are still using it
        self.ref_cnt = [0] * num_blocks

        # if a physical block contains a cached prefix, then what prefix does it represent
        self.block_hash: list[int | None] = [None] * num_blocks

        # our LRU queue , to free up the blocks , list of of our unused blocks
        # maps the block_index and the hash
        self.free: OrderedDict[int, None] = OrderedDict(
            (i, None) for i in range(1, num_blocks)
        )

        # now given this prefix hash, where is its kv data (hash -> physical block) ?
        self.hash_to_block: dict[int, int] = {}

    @property
    def num_free(self):
        # keep track of how many available blocks
        return len(self.free)

    def update_hashes(self, req: Request):
        bs = self.block_size
        while len(req.block_hashes) < (req.num_tokens // bs):
            # only hash a full block
            i = len(req.block_hashes)
            parent = req.block_hashes[-1] if req.block_hashes else None
            req.block_hashes.append(
                hash((parent, tuple(req.token_ids[i * bs : (i + 1) * bs])))
            )

    def find_cached_prefix(self, req: Request):
        # if we are not doing prefix caching, this wont work
        if not self.enable_caching:
            return []

        self.update_hashes(req)

        # [A B C D E F G H I]
        # [A B C D E F G H X]
        # A-H IS IN KV Cache and Hashed , technically reused the previos once then | X and predict the next token
        # use only the maximally matching blocks , so atleast 1 token to compute on
        max_blocks = (req.num_tokens - 1) // self.block_size
        # cache hits
        hits = []
        for h in req.block_hashes[:max_blocks]:
            block_id = self.hash_to_block.get(h)
            if block_id is None:
                break
            hits.append(block_id)

        return hits

    def allocate(self, req: Request, num_new_tokens: int, cached: list[int]) -> bool:
        if not self.reserve(req, num_new_tokens, cached):
            return False
        total = req.num_computed_tokens + len(cached) * self.block_size + num_new_tokens
        self.register_full_blocks(req, total)
        return True

    def reserve(self, req: Request, num_new_tokens: int, cached: list[int]) -> bool:
        # can assign our blocks to the page table
        # num_new_tokens = 1 (generally per decoding step)
        total = req.num_computed_tokens + len(cached) * self.block_size + num_new_tokens

        # ceil: the partial last block still needs a page of its own
        total_needed_blocks = -(-total // self.block_size)

        need = total_needed_blocks - len(req.block_ids) - len(cached)
        reclaim = sum(1 for b in cached if self.ref_cnt[b] == 0)

        if max(need, 0) + reclaim > self.num_free:
            # not enough spots left
            return False

        # claim the cached blocks
        for block_idx in cached:
            # santiy check
            if self.ref_cnt[block_idx] == 0:
                # remove from free list and reclaim
                del self.free[block_idx]

            self.ref_cnt[block_idx] += 1
            req.block_ids.append(block_idx)

        # allocated new blocks
        for _ in range(max(need, 0)):
            b, _ = self.free.popitem(last=False)  # gives the first item
            h = self.block_hash[b]
            if h is not None:
                # b is still holding a cached prefix, invalidate it before reusing
                if self.hash_to_block.get(h) == b:
                    del self.hash_to_block[h]
                self.block_hash[b] = None

            self.ref_cnt[b] = 1
            req.block_ids.append(b)

        return True

    def trim(self, req: Request):
        needed = -(-req.num_computed_tokens // self.block_size)
        while len(req.block_ids) > needed:
            block = req.block_ids.pop()
            self.ref_cnt[block] -= 1
            if self.ref_cnt[block] == 0:
                self.free[block] = None

    def register_full_blocks(self, req: Request, num_tokens: int):
        if not self.enable_caching:
            return

        self.update_hashes(req=req)

        for i in range(min(num_tokens, req.num_tokens) // self.block_size):
            block, h = req.block_ids[i], req.block_hashes[i]
            if self.block_hash[block] is None:
                # created new block that currently doesnt have an assignment
                self.block_hash[block] = h
                self.hash_to_block.setdefault(h, block)

    def free_request(self, req: Request):
        for b in reversed(req.block_ids):
            self.ref_cnt[b] -= 1
            if self.ref_cnt[b] == 0:
                self.free[b] = None
        req.block_ids = []
