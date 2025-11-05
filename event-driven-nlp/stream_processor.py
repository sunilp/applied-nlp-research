"""Stream processor for real-time NLP inference.

Processes text messages from a queue, runs NLP models, and publishes
results. Handles batching, retries, and dead-letter routing.
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A message from the stream."""
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class ProcessedResult:
    """Result of NLP processing."""
    message_id: str
    model_name: str
    output: Any
    processing_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class NLPProcessor(ABC):
    """Base class for NLP processors in the stream."""

    @abstractmethod
    def process(self, text: str) -> Any:
        ...

    @abstractmethod
    def process_batch(self, texts: List[str]) -> List[Any]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class StreamProcessor:
    """Process text streams through NLP pipelines.

    Supports:
    - Single message and micro-batch processing
    - Multiple NLP models in parallel (fan-out)
    - Dead-letter queue for failed messages
    - Configurable retry logic
    """

    def __init__(
        self,
        processors: List[NLPProcessor],
        batch_size: int = 16,
        max_retries: int = 3,
        on_result: Optional[Callable[[ProcessedResult], None]] = None,
        on_dead_letter: Optional[Callable[[Message, Exception], None]] = None,
    ):
        self.processors = processors
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.on_result = on_result
        self.on_dead_letter = on_dead_letter
        self._buffer: List[Message] = []
        self._stats = {"processed": 0, "failed": 0, "retried": 0}

    def process_message(self, message: Message) -> List[ProcessedResult]:
        """Process a single message through all NLP processors."""
        results = []
        for processor in self.processors:
            start = time.time()
            try:
                output = self._with_retry(processor.process, message.text)
                elapsed = (time.time() - start) * 1000
                result = ProcessedResult(
                    message_id=message.id,
                    model_name=processor.name,
                    output=output,
                    processing_time_ms=elapsed,
                )
                results.append(result)
                if self.on_result:
                    self.on_result(result)
                self._stats["processed"] += 1
            except Exception as e:
                self._stats["failed"] += 1
                logger.error(f"Failed to process message {message.id}: {e}")
                if self.on_dead_letter:
                    self.on_dead_letter(message, e)
        return results

    def add_to_buffer(self, message: Message) -> Optional[List[ProcessedResult]]:
        """Add message to buffer. Process when buffer is full."""
        self._buffer.append(message)
        if len(self._buffer) >= self.batch_size:
            return self.flush_buffer()
        return None

    def flush_buffer(self) -> List[ProcessedResult]:
        """Process all buffered messages as a batch."""
        if not self._buffer:
            return []

        messages = self._buffer
        self._buffer = []

        all_results = []
        texts = [m.text for m in messages]

        for processor in self.processors:
            start = time.time()
            try:
                outputs = processor.process_batch(texts)
                elapsed = (time.time() - start) * 1000
                per_msg_time = elapsed / len(messages)

                for msg, output in zip(messages, outputs):
                    result = ProcessedResult(
                        message_id=msg.id,
                        model_name=processor.name,
                        output=output,
                        processing_time_ms=per_msg_time,
                    )
                    all_results.append(result)
                    if self.on_result:
                        self.on_result(result)
                self._stats["processed"] += len(messages)
            except Exception as e:
                logger.error(f"Batch processing failed: {e}")
                # Fall back to single-message processing
                for msg in messages:
                    all_results.extend(self.process_message(msg))

        return all_results

    def _with_retry(self, fn: Callable, *args, **kwargs) -> Any:
        """Execute with retry logic."""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_error = e
                self._stats["retried"] += 1
                if attempt < self.max_retries - 1:
                    time.sleep(0.1 * (2 ** attempt))  # Exponential backoff
        raise last_error

    @property
    def stats(self) -> Dict[str, int]:
        return self._stats.copy()

