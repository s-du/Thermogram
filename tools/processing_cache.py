"""Disposable, bounded derived-image cache; never owns project/annotation data."""
from collections import OrderedDict
from pathlib import Path
from threading import RLock, Event
import hashlib
import os
import tempfile

import numpy as np


def file_signature(path):
    if not path:
        return None
    path = os.path.normcase(os.path.abspath(path))
    try:
        stat = os.stat(path)
        return path, stat.st_size, stat.st_mtime_ns
    except OSError:
        return path, None, None


def byte_size(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (tuple, list)):
        return sum(byte_size(item) for item in value)
    return 0


class ProcessingCache:
    """Thread-safe byte-bounded LRU with single-flight generation and lazy disk bridges.

    RAM holds immutable arrays. Files exist only for legacy path-only consumers,
    in a private session directory; originals and annotations are never deleted.
    Active consumers retain their arrays safely after LRU eviction.
    """
    def __init__(self, memory_limit=512 * 1024 ** 2, disk_limit=1024 * 1024 ** 2):
        self.memory_limit = int(memory_limit)
        self.disk_limit = int(disk_limit)
        self._items, self._files = OrderedDict(), OrderedDict()
        self._bytes = self._disk_bytes = 0
        self._lock = RLock()
        self._flights = {}
        self._directory = None
        self._closed = False
        self.hits = self.misses = 0

    @property
    def memory_bytes(self):
        with self._lock:
            return self._bytes

    def get(self, key):
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return entry[0]

    def put(self, key, value):
        def freeze(item):
            if isinstance(item, np.ndarray):
                item.setflags(write=False)
            elif isinstance(item, (tuple, list)):
                for child in item:
                    freeze(child)
        freeze(value)
        size = byte_size(value)
        with self._lock:
            if self._closed:
                return value
            old = self._items.pop(key, None)
            if old:
                self._bytes -= old[1]
            if size <= self.memory_limit:
                self._items[key] = value, size
                self._bytes += size
            while self._bytes > self.memory_limit and self._items:
                _, (_, removed_size) = self._items.popitem(last=False)
                self._bytes -= removed_size
        return value

    def get_or_create(self, key, create):
        while True:
            value = self.get(key)
            if value is not None:
                return value
            with self._lock:
                if self._closed:
                    raise RuntimeError('This processing session has closed')
                # A producer may have published between get() and this lock.
                value = self.get(key)
                if value is not None:
                    return value
                event = self._flights.get(key)
                if event is None:
                    event = self._flights[key] = Event()
                    self.misses += 1
                    break
            # Never hold a stripe lock while generating dependent entries
            # (raw -> calibration maps, rendered IR -> RGB -> maps).
            event.wait()
        try:
            return self.put(key, create())
        finally:
            with self._lock:
                self._flights.pop(key, None)
                event.set()

    def materialize(self, key, array, extension='.png'):
        """Atomically publish a file only when an API explicitly needs a path."""
        import cv2
        with self._lock:
            if self._closed:
                raise RuntimeError('This processing session has closed')
            entry = self._files.get((key, extension))
            if entry and os.path.isfile(entry[0]):
                self._files.move_to_end((key, extension))
                return entry[0]
        success, encoded = cv2.imencode(extension, array, [cv2.IMWRITE_PNG_COMPRESSION, 1]
                                       if extension == '.png' else [])
        if not success:
            raise ValueError('Could not encode cached image')
        with self._lock:
            if self._closed:
                raise RuntimeError('This processing session has closed')
            if self._directory is None:
                self._directory = tempfile.TemporaryDirectory(prefix='thermogram-cache-')
            path = str(Path(self._directory.name, hashlib.sha256(repr(key).encode()).hexdigest() + extension))
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self._directory.name, suffix='.tmp', delete=False) as stream:
                    temporary = stream.name
                    stream.write(encoded.tobytes())
                os.replace(temporary, path)
            finally:
                if temporary is not None and os.path.isfile(temporary):
                    os.remove(temporary)
            old = self._files.pop((key, extension), None)
            if old:
                self._disk_bytes -= old[1]
            self._files[(key, extension)] = path, encoded.nbytes
            self._disk_bytes += encoded.nbytes
            # Keep the just-published bridge valid, even if a single image
            # exceeds the budget. Older bridges can always be regenerated.
            while self._disk_bytes > self.disk_limit and len(self._files) > 1:
                _, (old_path, size) = self._files.popitem(last=False)
                try:
                    os.remove(old_path)
                except OSError:
                    pass
                self._disk_bytes -= size
            return path

    def close(self):
        with self._lock:
            self._closed = True
            self._items.clear()
            self._files.clear()
            self._bytes = self._disk_bytes = 0
            if self._directory is not None:
                self._directory.cleanup()
                self._directory = None


_DEFAULT_CACHE = ProcessingCache()


def cache_for_image(image):
    return getattr(image, 'processing_cache', None) or _DEFAULT_CACHE
