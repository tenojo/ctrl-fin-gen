"""Concurrent CPU parsing with independent persistent model subprocesses.

The lightweight coordinator threads only handle I/O. Each has its own isolated
Trankit process; no model instance or protocol pipe is shared between threads.
"""

from concurrent.futures import ThreadPoolExecutor
from math import ceil
import os
from threading import Barrier, Lock, local

from ..parsing_batches import parse_batch
from .nlp import TrankitParser
from .internal_batches import validate_batch_size


class TrankitParserPool:
    def __init__(self, *, workers=1, threads=None, device=None, python=None, cache_dir=None,
                 tokenizer_batch_size=None, tagger_batch_size=None):
        validate_batch_size(tokenizer_batch_size, 'tokenizer_batch_size')
        validate_batch_size(tagger_batch_size, 'tagger_batch_size')
        self.tokenizer_batch_size = tokenizer_batch_size
        self.tagger_batch_size = tagger_batch_size
        if type(workers) is not int or workers < 1:
            raise ValueError('workers must be a positive integer.')
        self.device = device or os.environ.get('CTRL_FIN_GEN_TRANKIT_DEVICE') or 'cpu'
        if self.device != 'cpu':
            raise ValueError('Multiple parser workers require CPU. For CUDA, use one worker and --batch-size.')
        if threads is None:
            try:
                threads = int(os.environ.get('SLURM_CPUS_PER_TASK') or workers)
            except ValueError:
                raise ValueError('SLURM_CPUS_PER_TASK must be a positive integer.') from None
        if type(threads) is not int or threads < workers:
            raise ValueError('The CPU thread budget must be at least the number of parser workers.')
        self.workers, self.total_threads = workers, threads
        self.threads = threads // workers
        self._options = {'threads': self.threads, 'device': 'cpu', 'python': python, 'cache_dir': cache_dir}
        for key in ('tokenizer_batch_size', 'tagger_batch_size'):
            value = getattr(self, key)
            if value is not None:
                self._options[key] = value
        self._executor = None
        self._local, self._lock = local(), Lock()
        self._parsers = []
        self._closed = False
        self.last_batch = None

    @property
    def metadata(self):
        return {'workers': self.workers, 'threads_per_worker': self.threads,
                'internal_batch_size_overrides': {'tokenizer': self.tokenizer_batch_size,
                                                  'tagger': self.tagger_batch_size},
                'total_threads': self.total_threads,
                'models': [parser.metadata for parser in self._parsers]}

    def _client(self):
        if not hasattr(self._local, 'parser'):
            parser = TrankitParser(**self._options)
            self._local.parser = parser
            with self._lock:
                self._parsers.append(parser)
        return self._local.parser

    def _pool(self):
        if self._closed:
            raise RuntimeError('The parser pool is closed.')
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='trankit')
        return self._executor

    def start(self):
        # Force every executor thread to participate, even if start() is quick.
        # A benchmark must account for all model startup before timing inference.
        barrier = Barrier(self.workers)
        def start_worker(_):
            barrier.wait()
            self._client().start()
        list(self._pool().map(start_worker, range(self.workers)))
        return self

    def parse(self, text):
        return self._pool().submit(lambda: self._client().parse(text)).result()

    def parse_many(self, texts):
        if not isinstance(texts, list):
            raise ValueError('texts must be a list.')
        if not texts:
            return []
        size = ceil(len(texts) / self.workers)
        chunks = [texts[offset:offset + size] for offset in range(0, len(texts), size)]
        completed = list(self._pool().map(lambda chunk: parse_batch(self._client(), chunk), chunks))
        batches = [info for _, info in completed]
        self.last_batch = {'policy': 'independent_cpu_workers_v1', 'workers': self.workers,
                           'inputs': len(texts), 'worker_batches': batches}
        failures = [info['fallback'] for info in batches if info.get('fallback')]
        if failures:
            self.last_batch['fallback'] = '; '.join(dict.fromkeys(failures))
        return [outcome for outcomes, _ in completed for outcome in outcomes]

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
        finally:
            for parser in self._parsers:
                parser.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
