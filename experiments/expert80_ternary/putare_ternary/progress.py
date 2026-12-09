"""Safe, content-free progress events for long-running stages."""
import contextvars
import datetime
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

_current = contextvars.ContextVar('putare_progress', default=None)

class Progress:
    # 2026-11-13: 생성 내용은 기록하지 않고 느린 Drive 쓰기를 제한한다.
    def __init__(self, stage, root, cadence=5, durable_cadence=30):
        self.stage, self.path = stage, Path(root) / 'progress-events.jsonl'
        self.cadence, self.durable_cadence = cadence, durable_cadence
        self.context = {}
        self.last_stdout = self.last_durable = float('-inf')

    def emit(self, kind, *, force=False, **fields):
        now = time.monotonic()
        event = {'type': kind, 'stage': self.stage, 'time': datetime.datetime.now(datetime.timezone.utc).isoformat(), **self.context, **fields}
        payload = json.dumps(event, ensure_ascii=False, separators=(',', ':'))
        if force or now - self.last_stdout >= self.cadence:
            print('PUTARE_PROGRESS ' + payload, flush=True)
            self.last_stdout = now
        if force or now - self.last_durable >= self.durable_cadence:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as stream:
                stream.write(payload + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            self.last_durable = now

@contextmanager
def use_progress(progress):
    token = _current.set(progress)
    try:
        yield
    finally:
        _current.reset(token)

def current_progress():
    return _current.get()

def report(kind, *, force=False, **fields):
    progress = current_progress()
    if progress is not None:
        progress.emit(kind, force=force, **fields)
