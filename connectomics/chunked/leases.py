"""Generation-fenced work ranges on TensorStore file or GCS key-value stores."""

from __future__ import annotations

import json
import random
import threading
import time
from functools import lru_cache
from typing import Any, Callable
from uuid import uuid4

from .run import BlockRunConfigMismatch


def open_store(uri: str, manifest: dict[str, Any]) -> Any:
    import tensorstore as ts

    if not uri.startswith(("gs://", "file:///")):
        raise ValueError("Use a dedicated gs:// or absolute file:// run prefix.")
    store = ts.KvStore.open(uri.rstrip("/") + "/").result()
    payload = json.dumps(manifest, sort_keys=True, default=str).encode()
    current = store.read("run.json").result()
    if current.state == "missing":
        if store.write("run.json", payload, if_equal=current.stamp.generation).result().generation:
            return store
        current = store.read("run.json").result()
    if current.value != payload:
        raise BlockRunConfigMismatch(f"Run manifest differs at {uri}. Use a fresh prefix.")
    return store


class LeasedStage:
    """A range record holds a lease plus one immutable artifact prefix per committed block.

    A replacement worker starts at the length of the committed prefix list. CAS on
    the record fences late writes from a previous owner, even after a long pause.
    """

    def __init__(self, store: Any, stage: str, count: int, *, width: int = 64, ttl: float = 300):
        if count < 1 or width < 1 or ttl <= 0:
            raise ValueError("Stage length, range width and lease duration must be positive.")
        self.store = store
        self.stage = stage
        self.count = count
        self.width = width
        self.ttl = ttl
        self.ranges = (count + width - 1) // width
        self._committed = lru_cache(maxsize=256)(self._read_completed_range)

    def _key(self, number: int) -> str:
        return f"state/{self.stage}/{number}.json"

    def _size(self, number: int) -> int:
        return min(self.width, self.count - number * self.width)

    def _read_completed_range(self, number: int) -> list[str]:
        record = json.loads(self.store[self._key(number)])
        if len(record["done"]) != self._size(number):
            raise RuntimeError(f"Incomplete range {self.stage}/{number}")
        return record["done"]

    def artifact(self, index: int) -> str:
        if not 0 <= index < self.count:
            raise IndexError(index)
        number, offset = divmod(index, self.width)
        return self._committed(number)[offset]

    def _run_range(self, number: int, process: Callable[[int, str], None]) -> bool:
        key = self._key(number)
        current = self.store.read(key).result()
        generation = current.stamp.generation
        record = json.loads(current.value) if current.state == "value" else {"done": []}
        done = record["done"]
        size = self._size(number)
        if len(done) == size:
            return True
        if record.get("until", 0) > time.time():
            return False
        token = uuid4().hex
        record["owner"] = token
        lock = threading.Lock()
        stop = threading.Event()

        def update(prefix: str | None = None) -> bool:
            nonlocal generation
            with lock:
                if not generation:
                    return False
                if prefix is not None:
                    done.append(prefix)
                record["until"] = time.time() + self.ttl
                encoded = json.dumps(record).encode()
                generation = self.store.write(key, encoded, if_equal=generation).result().generation
                return bool(generation)

        if not update():
            return False

        def renew() -> None:
            while not stop.wait(self.ttl / 3):
                if not update():
                    return

        heartbeat = threading.Thread(target=renew, daemon=True)
        heartbeat.start()
        try:
            while len(done) < size:
                index = number * self.width + len(done)
                prefix = f"attempts/{self.stage}/{token}/{index}"
                process(index, prefix)
                if not update(prefix):
                    return False
            return True
        finally:
            stop.set()
            heartbeat.join()

    def run(self, process: Callable[[int, str], None]) -> None:
        """Race workers through a tree of ranges. Completed subtrees cost one lookup."""

        def visit(start: int, end: int) -> bool:
            if end - start == 1:
                return self._run_range(start, process)
            key = f"complete/{self.stage}/{start}-{end}"
            if self.store.read(key).result().state == "value":
                return True
            middle = (start + end) // 2
            children = [(start, middle), (middle, end)]
            random.shuffle(children)
            complete = [visit(*child) for child in children]
            if all(complete):
                self.store[key] = b"1"
                return True
            return False

        while not visit(0, self.ranges):
            time.sleep(min(self.ttl / 3, 5))
