"""Regres.ai Python SDK client for spot auditing AI outputs.

Usage::

    from regresai import RegresAI

    client = RegresAI(
        api_key="regres_live_xxx",
        project_id="your-project-uuid",
        sample_rate=0.10,
    )

    client.record(
        input={"query": "What is the weather?"},
        output={"answer": "Sunny, 72F"},
        model_version="gpt-4-0125",
        confidence_score=0.92,
    )

    # Decorator pattern
    @client.audit(model_version="gpt-4-0125")
    def process(input_data):
        return my_agent.run(input_data)
"""

import atexit
import json
import math
import random
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

import requests

__version__ = "0.1.0"

DEFAULT_BASE_URL = "https://app.regres.ai"
DEFAULT_SAMPLE_RATE = 0.05
DEFAULT_BATCH_SIZE = 50
DEFAULT_FLUSH_INTERVAL = 5.0  # seconds
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF = 1.0  # seconds
DEFAULT_RESERVOIR_SIZE = 10000
DEFAULT_RESERVOIR_WINDOW = 3600  # seconds
MAX_BATCH_SIZE = 100


@dataclass
class Entry:
    """Represents a single AI interaction to audit."""

    input: Any
    output: Any
    model_version: str = ""
    agent_version: str = ""
    confidence_score: Optional[float] = None
    execution_time_ms: int = 0
    session_id: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    occurred_at: Optional[datetime] = None
    idempotency_key: str = ""


class _Reservoir:
    """Fixed-size rate limiter per time window."""

    def __init__(self, max_size: int, window_seconds: float):
        self._max_size = max_size
        self._window = window_seconds
        self._count = 0
        self._window_start = time.monotonic()
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            now = time.monotonic()
            if now - self._window_start >= self._window:
                self._count = 0
                self._window_start = now
            if self._count >= self._max_size:
                return False
            self._count += 1
            return True


class _Sampler:
    """Decides whether to sample an entry based on configured strategy."""

    def __init__(
        self,
        strategy: str,
        sample_rate: float,
        confidence_alpha: float = 2.0,
        confidence_field: str = "",
        strata_fields: Optional[List[str]] = None,
    ):
        self._strategy = strategy
        self._sample_rate = sample_rate
        self._confidence_alpha = confidence_alpha
        self._confidence_field = confidence_field
        self._strata_fields = strata_fields or []

    def should_sample(self, entry: Entry) -> bool:
        if self._strategy == "confidence":
            return self._confidence_sample(entry)
        elif self._strategy == "stratified":
            return self._stratified_sample(entry)
        elif self._strategy == "composite":
            return self._confidence_sample(entry) or self._stratified_sample(entry)
        else:  # random
            return random.random() < self._sample_rate

    def _confidence_sample(self, entry: Entry) -> bool:
        confidence = 1.0
        if entry.confidence_score is not None:
            confidence = entry.confidence_score
        elif self._confidence_field:
            confidence = self._extract_float(
                entry.output, self._confidence_field, 1.0
            )

        effective_rate = self._sample_rate * (
            1.0 + self._confidence_alpha * (1.0 - confidence)
        )
        effective_rate = min(effective_rate, 1.0)
        return random.random() < effective_rate

    def _stratified_sample(self, entry: Entry) -> bool:
        # Simple proportional sampling within strata
        return random.random() < self._sample_rate

    @staticmethod
    def _extract_float(obj: Any, path: str, default: float) -> float:
        """Extract a float from a nested dict using dot notation."""
        if not isinstance(obj, dict):
            try:
                obj = json.loads(json.dumps(obj))
            except (TypeError, ValueError):
                return default
        parts = path.split(".")
        current = obj
        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default
        try:
            return float(current)
        except (TypeError, ValueError):
            return default


class RegresAI:
    """Regres.ai spot audit SDK client.

    Samples production AI inputs/outputs and sends them to Regres.ai
    for accuracy monitoring. Sampling happens client-side.

    Args:
        api_key: Your Regres.ai API key (regres_live_xxx).
        project_id: The project UUID to send entries to.
        base_url: API base URL (default: https://app.regres.ai).
        sample_rate: Probability of sampling each entry (0.0-1.0, default: 0.05).
        sampling_strategy: "random", "confidence", "stratified", "composite".
        confidence_field: JSON path to confidence in output for confidence sampling.
        confidence_alpha: Boost factor for low-confidence (default: 2.0).
        strata_fields: Fields for stratified sampling.
        reservoir_size: Max entries per time window (default: 10000).
        reservoir_window: Window in seconds (default: 3600).
        batch_size: Entries per API batch (default: 50).
        flush_interval: Seconds between flushes (default: 5.0).
        max_retries: Number of retry attempts (default: 3).
        retry_backoff: Base backoff in seconds (default: 1.0).
    """

    def __init__(
        self,
        api_key: str,
        project_id: str,
        base_url: str = DEFAULT_BASE_URL,
        sample_rate: float = DEFAULT_SAMPLE_RATE,
        sampling_strategy: str = "random",
        confidence_field: str = "",
        confidence_alpha: float = 2.0,
        strata_fields: Optional[List[str]] = None,
        reservoir_size: int = DEFAULT_RESERVOIR_SIZE,
        reservoir_window: float = DEFAULT_RESERVOIR_WINDOW,
        batch_size: int = DEFAULT_BATCH_SIZE,
        flush_interval: float = DEFAULT_FLUSH_INTERVAL,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    ):
        if not api_key:
            raise ValueError("api_key is required")
        if not project_id:
            raise ValueError("project_id is required")

        self._api_key = api_key
        self._project_id = project_id
        self._base_url = base_url.rstrip("/")
        self._batch_size = min(batch_size, MAX_BATCH_SIZE)
        self._flush_interval = flush_interval
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff

        self._sampler = _Sampler(
            strategy=sampling_strategy,
            sample_rate=max(0.0, min(1.0, sample_rate)),
            confidence_alpha=confidence_alpha,
            confidence_field=confidence_field,
            strata_fields=strata_fields,
        )
        self._reservoir = _Reservoir(reservoir_size, reservoir_window)

        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": f"regresai-python/{__version__}",
            }
        )

        self._buffer: List[dict] = []
        self._lock = threading.Lock()
        self._closed = False

        # Background flush thread
        self._stop_event = threading.Event()
        self._flush_thread = threading.Thread(
            target=self._flush_loop, daemon=True, name="regresai-flush"
        )
        self._flush_thread.start()

        # Flush on exit
        atexit.register(self.close)

    def record(
        self,
        input: Any,
        output: Any,
        model_version: str = "",
        agent_version: str = "",
        confidence_score: Optional[float] = None,
        execution_time_ms: int = 0,
        session_id: str = "",
        tags: Optional[Dict[str, str]] = None,
        occurred_at: Optional[datetime] = None,
        idempotency_key: str = "",
    ) -> None:
        """Record an AI interaction for spot auditing.

        The entry is sampled according to the configured strategy.
        Most calls return immediately without network I/O.
        """
        if self._closed:
            raise RuntimeError("Client is closed")

        entry = Entry(
            input=input,
            output=output,
            model_version=model_version,
            agent_version=agent_version,
            confidence_score=confidence_score,
            execution_time_ms=execution_time_ms,
            session_id=session_id,
            tags=tags or {},
            occurred_at=occurred_at,
            idempotency_key=idempotency_key,
        )

        # Apply sampling
        if not self._sampler.should_sample(entry):
            return

        # Check reservoir
        if not self._reservoir.try_acquire():
            return

        # Build wire entry
        wire = {
            "project_id": self._project_id,
            "input": entry.input,
            "output": entry.output,
            "sdk_metadata": {
                "sdk": "python",
                "version": __version__,
                "strategy": self._sampler._strategy,
            },
        }

        if entry.model_version:
            wire["model_version"] = entry.model_version
        if entry.agent_version:
            wire["agent_version"] = entry.agent_version
        if entry.confidence_score is not None:
            wire["confidence_score"] = entry.confidence_score
        if entry.execution_time_ms > 0:
            wire["execution_time_ms"] = entry.execution_time_ms
        if entry.session_id:
            wire["session_id"] = entry.session_id
        if entry.tags:
            wire["tags"] = entry.tags
        if entry.occurred_at:
            wire["occurred_at"] = entry.occurred_at.isoformat()
        else:
            wire["occurred_at"] = datetime.now(timezone.utc).isoformat()
        if entry.idempotency_key:
            wire["idempotency_key"] = entry.idempotency_key

        with self._lock:
            self._buffer.append(wire)
            should_flush = len(self._buffer) >= self._batch_size

        if should_flush:
            self.flush()

    def audit(
        self,
        model_version: str = "",
        agent_version: str = "",
        tags: Optional[Dict[str, str]] = None,
    ) -> Callable:
        """Decorator that automatically records function inputs/outputs.

        Usage::

            @client.audit(model_version="gpt-4")
            def process(input_data):
                return my_agent.run(input_data)
        """

        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args, **kwargs):
                start = time.monotonic()
                result = func(*args, **kwargs)
                elapsed_ms = int((time.monotonic() - start) * 1000)

                # Use first positional arg as input, or kwargs
                input_data = args[0] if args else kwargs

                self.record(
                    input=input_data,
                    output=result,
                    model_version=model_version,
                    agent_version=agent_version,
                    execution_time_ms=elapsed_ms,
                    tags=tags,
                )
                return result

            return wrapper

        return decorator

    def flush(self) -> None:
        """Send all buffered entries immediately."""
        with self._lock:
            if not self._buffer:
                return
            entries = self._buffer[:]
            self._buffer = []

        # Send in batches
        for i in range(0, len(entries), MAX_BATCH_SIZE):
            batch = entries[i : i + MAX_BATCH_SIZE]
            self._send_batch(batch)

    def close(self) -> None:
        """Flush remaining entries and release resources."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        self._flush_thread.join(timeout=10)
        self.flush()
        self._session.close()

    def _flush_loop(self) -> None:
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=self._flush_interval)
            if not self._closed:
                try:
                    self.flush()
                except Exception:
                    pass  # Best effort

    def _send_batch(self, entries: List[dict]) -> None:
        url = f"{self._base_url}/api/v1/audit/ingest/batch"
        payload = {"entries": entries}

        last_error = None
        for attempt in range(self._max_retries + 1):
            if attempt > 0:
                backoff = self._retry_backoff * (2 ** (attempt - 1))
                time.sleep(backoff)

            try:
                resp = self._session.post(url, json=payload, timeout=30)
                if 200 <= resp.status_code < 300:
                    return
                if 400 <= resp.status_code < 500:
                    # Client error, don't retry
                    return
                last_error = Exception(f"API returned {resp.status_code}")
            except requests.RequestException as e:
                last_error = e

        # Re-buffer on failure (best effort)
        if last_error:
            with self._lock:
                self._buffer = entries + self._buffer

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
