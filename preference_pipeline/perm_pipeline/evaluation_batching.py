"""One prediction thread batches independent simulator requests; no model copies per worker."""
from concurrent.futures import Future
import queue
import threading
import time
from .configuration import finite_float, integer_setting


class BatchPredictor:
    def __init__(self, predict, max_batch=8, wait_ms=20):
        max_batch = integer_setting(max_batch, 'max_batch')
        wait_ms = finite_float(wait_ms, 'batch_wait_ms')
        self.predict, self.max_batch, self.wait = predict, max_batch, wait_ms / 1000
        self.requests = queue.Queue()
        self.batches = self.items = 0
        self.seconds = 0.
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, request):
        future = Future()
        self.requests.put((request, future))
        return future.result()

    def _run(self):
        while True:
            first = self.requests.get()
            if first is None:
                return
            slots = [first]
            deadline = time.monotonic() + self.wait
            while len(slots) < self.max_batch:
                try:
                    slots.append(self.requests.get(timeout=max(0., deadline - time.monotonic())))
                except queue.Empty:
                    break
            started = time.monotonic()
            try:
                values = self.predict([request for request, _ in slots])
                if len(values) != len(slots):
                    raise ValueError('Prediction batch size differs from request count')
                for (_, future), value in zip(slots, values):
                    future.set_result(value)
            except Exception as error:
                for _, future in slots:
                    future.set_exception(error)
            self.batches += 1
            self.items += len(slots)
            self.seconds += time.monotonic() - started

    def stats(self):
        return dict(batches=self.batches, requests=self.items, inference_seconds=self.seconds,
                    mean_batch_size=self.items / self.batches if self.batches else 0.)

    def close(self):
        # Call after clients finish: no new submissions may race shutdown.
        self.requests.put(None)
        self.thread.join()
