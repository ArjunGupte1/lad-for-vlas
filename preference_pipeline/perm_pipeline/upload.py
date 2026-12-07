"""Bounded, serialized background uploads with immutable index snapshots."""
from concurrent.futures import ThreadPoolExecutor
import threading


class BackgroundPublisher:
    def __init__(self, publisher, *, prune=False, max_pending=10, batch_size=10):
        if not isinstance(max_pending, int) or max_pending < 1:
            raise ValueError('hf.max_pending_uploads must be a positive integer')
        if not isinstance(batch_size, int) or not 1 <= batch_size <= max_pending:
            raise ValueError('hf.upload_batch_size must be between 1 and hf.max_pending_uploads')
        self.batch_size = batch_size
        self.buffer_paths = set()
        self.buffer_snapshots = {}
        self.buffer_count = 0
        self.publisher = publisher
        self.prune = prune
        self.slots = threading.BoundedSemaphore(max_pending)
        self.executor = None
        self.error = None
        self.pending = 0
        self.lock = threading.Lock()

    def __enter__(self):
        if self.publisher.enabled:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hf-upload')
        return self

    def check(self):
        if self.error is not None:
            raise RuntimeError('Background HF upload failed; unuploaded files are retained. Rerun to resume.') from self.error

    def submit(self, paths, *, trajectory=True):
        if self.executor is None:
            return
        self.check()
        if trajectory:
            while not self.slots.acquire(timeout=.2):
                self.check()
        try:
            self.check()
            # Keep the newest manifest snapshot for the entire batch. Artifact
            # paths are a union, so every referenced new trajectory is included.
            snapshots = {p: (self.publisher.root / p).read_bytes() for p in paths
                         if p == 'config.json' or p.startswith('generation/')}
        except BaseException:
            if trajectory:
                self.slots.release()
            raise
        self.buffer_paths.update(paths)
        self.buffer_snapshots.update(snapshots)
        if trajectory:
            with self.lock:
                self.pending += 1
            self.buffer_count += 1
        if self.buffer_count >= self.batch_size:
            self._flush()

    def _flush(self):
        if not self.buffer_paths and not self.buffer_count:
            return
        paths, snapshots, count = tuple(sorted(self.buffer_paths)), self.buffer_snapshots, self.buffer_count
        self.buffer_paths, self.buffer_snapshots, self.buffer_count = set(), {}, 0
        self.executor.submit(self._upload, paths, snapshots, count)

    def _upload(self, paths, snapshots, count):
        try:
            if self.error is None:
                self.publisher.publish(paths, prune=self.prune, required=True, snapshots=snapshots)
        except BaseException as exc:
            self.error = exc
        finally:
            with self.lock:
                self.pending -= count
            for _ in range(count):
                self.slots.release()

    def __exit__(self, exc_type, exc, traceback):
        if self.executor is not None:
            self._flush()
            self.executor.shutdown(wait=True)
        if exc_type is None:
            self.check()
