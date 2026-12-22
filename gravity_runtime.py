"""Bounded in-process state; all mutations run on the bot event loop."""
from collections import OrderedDict, deque
from dataclasses import dataclass
from time import monotonic
from typing import Callable
from uuid import uuid4

RequestKey = tuple[int, int, int | None]


@dataclass
class Pending:
    latitude: float
    longitude: float
    callback_id: str
    deadline: float
    claimed: bool = False


class PendingStore:
    def __init__(
        self, capacity: int = 10_000, ttl: float = 600, clock: Callable[[], float] = monotonic
    ):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self.entries: OrderedDict[RequestKey, Pending] = OrderedDict()

    def prune(self) -> None:
        now = self.clock()
        while self.entries and next(iter(self.entries.values())).deadline <= now:
            self.entries.popitem(last=False)

    def start(self, key: RequestKey, latitude: float, longitude: float) -> Pending | None:
        self.prune()
        self.entries.pop(key, None)
        if len(self.entries) >= self.capacity:
            return None
        pending = Pending(latitude, longitude, uuid4().hex, self.clock() + self.ttl)
        self.entries[key] = pending
        return pending

    def get(self, key: RequestKey) -> Pending | None:
        self.prune()
        return self.entries.get(key)

    def claim(self, key: RequestKey, pending: Pending) -> bool:
        if self.get(key) is not pending or pending.claimed:
            return False
        pending.claimed = True
        return True

    def finish(self, key: RequestKey, pending: Pending, *, retry: bool = False) -> None:
        if self.get(key) is pending:
            if retry:
                pending.claimed = False
            else:
                del self.entries[key]


class RateLimiter:
    def __init__(
        self, capacity: int = 10_000, limit: int = 5, window: float = 1.0,
        clock: Callable[[], float] = monotonic,
    ):
        self.capacity = capacity
        self.limit = limit
        self.window = window
        self.clock = clock
        self.buckets: OrderedDict[int, deque[float]] = OrderedDict()

    def _prune(self, now: float) -> None:
        while self.buckets:
            oldest = next(iter(self.buckets.values()))
            if oldest[-1] + self.window > now:
                break
            self.buckets.popitem(last=False)

    def prune(self) -> None:
        self._prune(self.clock())

    def allow(self, user_id: int) -> bool:
        now = self.clock()
        self._prune(now)
        bucket = self.buckets.get(user_id)
        if bucket is None:
            if len(self.buckets) >= self.capacity:
                return False
            bucket = self.buckets[user_id] = deque()
        while bucket and bucket[0] + self.window <= now:
            bucket.popleft()
        if len(bucket) >= self.limit:
            return False
        bucket.append(now)
        self.buckets.move_to_end(user_id)
        return True
