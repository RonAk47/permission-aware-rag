"""One JSON-line trace per ask(), written to traces/traces.jsonl.

Traces can hold restricted text, so they stay local (git-ignored). A failed write is
logged but never breaks the answer. Extra sinks can be passed via Tracer(sinks=[...]).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import TRACE_ID_RE, Trace

log = logging.getLogger(__name__)

Sink = Callable[[dict[str, Any]], None]


class StageTimer:
    """Collects wall-clock milliseconds per stage: `with timer.stage("generate"): ...`."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round((time.perf_counter() - start) * 1000, 2)


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Tracer:
    def __init__(self, path: Path | str, sinks: list[Sink] | None = None) -> None:
        self.path = Path(path)
        self.sinks = list(sinks or [])
        self._lock = threading.Lock()

    def record(self, trace: Trace) -> bool:
        """Append the trace. Returns False (and logs) on failure instead of raising."""
        data = trace.to_dict()
        ok = True
        try:
            line = json.dumps(data, ensure_ascii=False, default=str)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # 0o600: traces contain restricted text, so only the owner may read them.
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except Exception:  # noqa: BLE001 - tracing must never break an answer
            log.exception("could not write trace %s", trace.trace_id)
            ok = False
        for sink in self.sinks:
            try:
                sink(data)
            except Exception:  # noqa: BLE001
                log.exception("trace sink %r failed for %s", sink, trace.trace_id)
        return ok

    def iter_traces(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    log.warning("skipping malformed trace line %d", n)

    def find(self, trace_id: str) -> dict[str, Any] | None:
        if not TRACE_ID_RE.match(trace_id):
            raise ValueError("trace id must look like tr_ followed by 6 hex characters")
        found = None
        for t in self.iter_traces():
            if t.get("trace_id") == trace_id:
                found = t  # keep the last one if an id ever repeats
        return found


class NullTracer(Tracer):
    """Records nothing (for experiments that run thousands of queries)."""

    def __init__(self) -> None:
        super().__init__(Path(os.devnull))

    def record(self, trace: Trace) -> bool:
        return True
