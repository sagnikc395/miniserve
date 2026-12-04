from collections import deque
from dataclasses import dataclass, field
import time

from miniserve.config import EngineConfig
from miniserve.core.kv_cache import KVCacheManager
from miniserve.core.sequence import Request


@dataclass
class ScheduledRequest:
    req: Request  # live request
    num_computed: int  # kv present before the forward pass
    num_new: int  # how many tokens this forward pass will process
    num_draft: int = 0
    draft_ids: list[int] = field(default_factory=list)

    @property
    def completes_prompt(self):
        # true -> this step reaches the end of the current sequence (finish prefill or decode). Smapled next token will be real and we append it
        # false -> chunked prefill stops mid prompt , we still run these tokens to write KV, but the last positions sampled token will be junk and just throw it away, next step continues from the prompt
        return self.num_computed + self.num_new >= self.req.num_tokens


class Scheduler:
    # called once per step, which requests run, and how many tokens each
    # 1. Running requests fo first.
    # 2. Then admit waitiing requests while there is token budget
    def __init__(self, cfg: EngineConfig, kv: KVCacheManager):
        self.cfg = cfg
        self.kv = kv
        self.waiting: deque[Request] = deque()  # FIFO of not yet admitted requests
        self.running: list[Request] = []  # currently holding KV pages
        self.preemptions = 0

    def add(self, req: Request):
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def preempt(self, idx: int) -> Request:
        # evict running[idx], hand its blocks back and requeue it at the front
        # so it is the first thing retried next step
        victim = self.running.pop(idx)
        self.kv.free_request(victim)
        victim.num_computed_tokens = 0
        victim.eagle_feature = None
        self.waiting.appendleft(victim)
        self.preemptions += 1
        return victim

    def schedule(self) -> list[ScheduledRequest]:
        budget = self.cfg.max_num_batched_tokens

        # for each request id, how many tokens will we run this step ?
        plan = {}

        # if we evict anyone, dont admit anyone new work
        preempted = False

        # running requests
        i = 0

        while i < len(self.running) and budget > 0:
            # what request
            req = self.running[i]

            # actively decoding , new tokens to generate
            n = min(req.num_tokens - req.num_computed_tokens, budget)

            if n <= 0:
                i += 1
                continue

            while not self.kv.reserve(req, n, []):
                # as long as it doesnt fit in our kv cache, we have an issue and we need to evict things
                # KV RUNNING OUT OF SPACE WHEN a comes, so c gets evicted.
                # evict the newest request; once req is the only one left it has
                # outgrown the cache and is preempted itself
                victim_idx = max(len(self.running) - 1, i)
                victim = self.preempt(victim_idx)
                # all the tokens that we have gone back
                budget += plan.pop(victim.request_id, (0, 0))[0]
                # something has been skipped
                preempted = True

                if victim is req:
                    # grown past the boundaries and kv cache
                    break

            if i >= len(self.running) or self.running[i] is not req:
                # req was the victim, and the list already shrank at i
                continue

            # this request is responsible for these many tokens
            draft = 0
            if n == 1 and req.eagle_feature is not None:
                # Leave a token of budget for each existing request and never
                # preempt one just to make room for a speculative verification.
                draft = max(0, min(
                    self.cfg.eagle_tokens,
                    budget - n - (len(self.running) - i - 1),
                    req.params.max_tokens - req.num_output_tokens - 1,
                    self.cfg.max_model_len - req.num_tokens - 1,
                    (len(self.kv.ref_cnt) - 1) * self.cfg.block_size - req.num_tokens - 1,
                ))
                while draft and not self.kv.reserve(req, n + draft, []):
                    draft -= 1
            plan[req.request_id] = (n + draft, draft)

            budget -= n + draft
            i += 1

        # currently waiting request
        while (
            not preempted
            and self.waiting
            and budget > 0
            and len(self.running) < self.cfg.max_num_seqs
        ):
            # for something in the waiting list and some budget remaining
            req = self.waiting[0]
            cached = self.kv.find_cached_prefix(req)
            # how many tokens that I have - how many can i borrow from precomputed
            n = min(req.num_tokens - len(cached) * self.cfg.block_size, budget)

            if not self.kv.reserve(req, n, cached):
                # couldnt fit this particular request, this budget based on our total token count
                break

            self.waiting.popleft()
            if req.first_scheduled is None:
                # once only: a preempted (readmitted) request would otherwise
                # report a near-zero queue time (docs/MONITORING.md §3)
                req.first_scheduled = time.perf_counter()

            req.num_computed_tokens = len(cached) * self.cfg.block_size
            # if some request can get evicted we can recompute and keep track of what the best cache hit we had
            req.num_cached_tokens = max(req.num_cached_tokens, req.num_computed_tokens)

            self.running.append(req)

            plan[req.request_id] = (n, 0)
            # decrease budget by n tokens
            budget -= n

        # emit the batch in running order
        batch = []
        for req in self.running:
            if req.request_id in plan:
                n, draft = plan[req.request_id]
                batch.append(
                    ScheduledRequest(req, req.num_computed_tokens, n, draft)
                )

                # advance optimistically
                req.num_computed_tokens += n

        return batch

    def finish(self, req: Request, reason: str) -> None:
        req.finished, req.finish_reason = True, reason
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free_request(req)
