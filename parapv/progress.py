"""Human-readable CLI progress, independent of configuration-bound execution."""
from __future__ import annotations

import sys
import time
from datetime import datetime


def duration(seconds):
    if seconds is None:
        return '--'
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f'{hours:d}:{minutes:02d}:{seconds:02d}'


class ProgressLogger:
    """Track selected-source visits across the executor's sequential variants.

    A read-only preview supplies the denominators and variant order. Source
    visits include saved results and service failures, so reaching 100% means
    the invocation has visited its scope, not that every source succeeded.
    """

    def __init__(self, preview, *, stream=None, clock=None):
        self.stream = stream if stream is not None else sys.stderr
        self.clock = clock if clock is not None else time.monotonic
        label = preview.get('annotation_mode', preview['prompt_mode'])
        variants = preview.get('variants', {label: preview})
        self.phases = [(mode, result['selected_count']) for mode, result in variants.items()
                       if not result.get('blocked') and result['selected_count']]
        self.total = sum(count for _, count in self.phases)
        self.stage = preview['stage']
        self.blocked = [mode for mode, result in variants.items() if result.get('blocked')]
        self.phase_index = 0
        self.phase_processed = 0
        self.offset = 0
        self.processed = 0
        self.started = self.clock()
        self.previous_time = self.started
        self.previous_processed = 0
        self.rate = None

    def write(self, message):
        stamp = datetime.now().astimezone().isoformat(timespec='seconds')
        print(f'[{stamp}] {message}', file=self.stream, flush=True)

    def start(self):
        self.write(f'Starting {self.stage}: {self.total:,} selected source visits; '
                   'saved results will be skipped.')
        self.display('start')
        for mode in self.blocked:
            self.write(f'{self.stage}/{mode}: blocked; primary work remains unresolved.')

    def display(self, label):
        elapsed = self.clock() - self.started
        percent = self.processed / self.total * 100 if self.total else 100
        remaining = self.total - self.processed
        eta = 0 if remaining == 0 else (remaining / self.rate if self.rate else None)
        speed = f'{self.rate:.2f} sources/s' if self.rate else '-- sources/s'
        # Avoid showing 100.0% due to rounding while work remains.
        percent_text = '100.0' if remaining == 0 else f'{min(percent, 99.9):.1f}'
        self.write(f'{self.stage}/{label} | {self.processed:,}/{self.total:,} '
                   f'({percent_text}%) | elapsed {duration(elapsed)} | '
                   f'{speed} | ETA {duration(eta)}')

    def __call__(self, event):
        if self.phase_processed == self.phases[self.phase_index][1]:
            self.offset += self.phase_processed
            self.phase_index += 1
        mode, _ = self.phases[self.phase_index]
        self.phase_processed = event['processed']
        self.processed = self.offset + self.phase_processed
        now = self.clock()
        delta = now - self.previous_time
        if delta > 0:
            self.rate = (self.processed - self.previous_processed) / delta
        self.previous_time, self.previous_processed = now, self.processed
        self.display(mode)

    def finish(self, result):
        variants = result.get('variants', {'shared': result})
        counts = {key: sum(report.get(key, 0) for report in variants.values())
                  for key in ('generated', 'accepted', 'rejected', 'annotated', 'exhausted', 'pending', 'unresolved_errors')}
        self.write(f'Finished {self.stage} in {duration(self.clock() - self.started)} | '
                   + ' | '.join(f'{key}={value:,}' for key, value in counts.items()))

