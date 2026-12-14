"""A process-local, byte-bounded cache shared by lazy CZI reads."""

from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock

import numpy as np


class PixelCache:
    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.nbytes = 0
        self._values = OrderedDict()
        self._pending = {}
        self._lock = Lock()

    def get(self, key, load):
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
                return self._values[key]
            pending = self._pending.get(key)
            owner = pending is None
            if owner:
                pending = self._pending[key] = Future()
        if not owner:
            return pending.result()
        try:
            value = np.ascontiguousarray(load())
            value.setflags(write=False)
            with self._lock:
                if value.nbytes <= self.max_bytes:
                    while self.nbytes + value.nbytes > self.max_bytes:
                        _, evicted = self._values.popitem(last=False)
                        self.nbytes -= evicted.nbytes
                    self._values[key] = value
                    self.nbytes += value.nbytes
            pending.set_result(value)
            return value
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self._lock:
                del self._pending[key]


PIXELS = PixelCache(256 * 1024**2)
