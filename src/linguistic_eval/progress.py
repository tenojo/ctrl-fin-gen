"""Small, line-based progress reports that also work in Slurm logs."""

import sys
from time import monotonic


def stderr_progress(message):
    print(message, file=sys.stderr, flush=True)


class ProgressTracker:
    def __init__(self, label, total, report=None, *, unit='items', interval=10):
        self.label, self.total, self.report = label, total, report
        self.unit, self.interval = unit, interval
        self.started = monotonic()
        self.last_report = None

    def update(self, completed, detail='', *, force=False):
        if self.report is None:
            return
        now = monotonic()
        if (not force and completed != self.total and self.last_report is not None
                and now - self.last_report < self.interval):
            return
        elapsed = now - self.started
        percent = 100 * completed / self.total if self.total else 100
        message = (f'{self.label}: {completed}/{self.total} {self.unit} ({percent:.1f}%); '
                   f'elapsed {elapsed:.1f}s')
        if completed and elapsed > 0:
            rate = completed / elapsed
            message += f'; {rate:.2f} {self.unit}/s'
            if completed < self.total:
                message += f'; ETA {(self.total - completed) / rate:.0f}s'
        if detail:
            message += '; ' + detail
        self.report(message)
        self.last_report = now
