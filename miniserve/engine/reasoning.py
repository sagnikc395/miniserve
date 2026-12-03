from collections import deque
from dataclasses import dataclass, field


@dataclass
class Reasoning:
    opening: int
    closing: int
    separator: list[int]
    budget: int | None
    phase: str = "before"
    count: int = 0
    exit_reason: str | None = None
    pending: deque[int] = field(default_factory=deque)

    def accept(self, sampled: int, stop_ids=()) -> tuple[int, str, bool]:
        if self.phase == "inside" and self.count == self.budget:
            self.pending.extend([self.closing, *self.separator])
        forced = bool(self.pending)
        token = self.pending.popleft() if forced else sampled
        phase = self.phase
        if phase == "before" and token == self.opening:
            self.phase = "inside"
        elif phase == "inside":
            if token == self.closing:
                self.phase = "after"
                self.exit_reason = "budget" if forced else "natural"
            elif token not in stop_ids:
                self.count += 1
        return token, phase, forced
