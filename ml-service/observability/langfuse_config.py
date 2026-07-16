"""
Langfuse tracing adapter for FinLens.

The real Langfuse client is optional so local development and CI can run without
credentials. Callers use trace_event(); when LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY are set and langfuse is installed, events are sent to
Langfuse. Otherwise they are logged locally.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TraceResult:
    enabled: bool
    name: str
    metadata: dict[str, Any]


def is_langfuse_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def trace_event(name: str, **metadata: Any) -> TraceResult:
    if not is_langfuse_enabled():
        logger.info("Langfuse disabled; trace=%s metadata=%s", name, metadata)
        return TraceResult(enabled=False, name=name, metadata=metadata)

    try:
        from langfuse import Langfuse  # type: ignore

        client = Langfuse()
        client.trace(name=name, metadata=metadata)
        return TraceResult(enabled=True, name=name, metadata=metadata)
    except Exception as exc:  # pragma: no cover - optional integration
        logger.warning("Langfuse trace failed, continuing without trace: %s", exc)
        return TraceResult(enabled=False, name=name, metadata=metadata)
