"""Langfuse tracing: on when its keys are set, a silent no-op otherwise (docs/ARCHITECTURE.md §9).

The LangChain ``CallbackHandler`` records every graph node as a span (the
deterministic ones included: ``decide``, ``run_tools``, ``verify``), every
model call as a generation with its tokens, and the node inputs and outputs.
Nothing else in the agent knows about Langfuse.

Needs the ``obs`` extra; ``langfuse`` is imported only when tracing is on, so
the agent runs without it.
"""

import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

KEY_ENV = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")

logger = logging.getLogger(__name__)
_warned = False


def tracing_enabled() -> bool:
    """True when both Langfuse keys are set in the environment.

    The host comes from ``LANGFUSE_BASE_URL`` (Langfuse's own default: its EU
    cloud). Keys are read from the environment only, never from a file.
    """
    return all(os.environ.get(name) for name in KEY_ENV)


def get_callbacks() -> list[Any]:
    """LangChain callbacks for one graph invocation: the Langfuse handler, or ``[]``.

    Without keys, logs one warning per process and traces nothing.
    """
    global _warned
    if not tracing_enabled():
        if not _warned:
            logger.warning("Langfuse keys not set (%s): tracing is off.", ", ".join(KEY_ENV))
            _warned = True
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def trace_metadata(thread_id: str) -> dict[str, Any]:
    """LangChain ``metadata`` that groups every invocation of a thread into one Langfuse session.

    A clarification produces two invocations (the question, then the resume
    with the reply): two traces, one session.
    """
    return {"langfuse_session_id": thread_id}


@contextmanager
def trace_attributes(
    *, version: str, tags: Sequence[str], metadata: Mapping[str, str]
) -> Iterator[None]:
    """Attach ``version``, ``tags`` and ``metadata`` to every trace created inside the block.

    Used by eval runs so traces can be filtered by run id, system, split and
    model, and two versions compared. Metadata values are strings, as Langfuse
    requires for propagated attributes. A no-op when tracing is off.
    """
    if not tracing_enabled():
        yield
        return
    from langfuse import propagate_attributes

    with propagate_attributes(version=version, tags=list(tags), metadata=dict(metadata)):
        yield


def flush() -> None:
    """Send queued traces before a short-lived process exits. A no-op when tracing is off."""
    if tracing_enabled():
        from langfuse import get_client

        get_client().flush()
