"""Observabilidade estruturada em JSONL (logs/traces.jsonl) para execuções do agente LangGraph."""

from __future__ import annotations

import contextvars
import functools
import json
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, Field

F = TypeVar("F", bound=Callable[..., Any])


class StageMetric(BaseModel):
    """Métrica individual de uma etapa ou ferramenta acionada no grafo."""

    name: str
    latency_ms: float
    status: str = "ok"
    detail: str | None = None


class AgentTraceRecord(BaseModel):
    """Schema de auditoria persistido como linha JSON em logs/traces.jsonl."""

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    question: str
    tools_triggered: list[str] = Field(default_factory=list)
    spatial_queries: list[str] = Field(default_factory=list)
    stages: list[StageMetric] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    retries_count: int = 0
    errors: list[str] = Field(default_factory=list)


_ACTIVE_TRACE: contextvars.ContextVar[AgentTraceRecord | None] = contextvars.ContextVar(
    "_ACTIVE_TRACE",
    default=None,
)


def get_active_trace() -> AgentTraceRecord | None:
    """Retorna o trace ativo no contexto atual de execução, se houver."""
    return _ACTIVE_TRACE.get()


def record_tool_invocation(
    tool_name: str,
    latency_ms: float,
    status: str = "ok",
    detail: str | None = None,
) -> None:
    """Registra uma ferramenta acionada no trace ativo."""
    trace = _ACTIVE_TRACE.get()
    if trace is None:
        return
    if tool_name not in trace.tools_triggered:
        trace.tools_triggered.append(tool_name)
    trace.stages.append(
        StageMetric(
            name=tool_name,
            latency_ms=round(latency_ms, 2),
            status=status,
            detail=detail,
        )
    )


def record_spatial_query(sql_or_wkt: str) -> None:
    """Registra uma consulta espacial/SQL executada no DuckDB durante o trace ativo."""
    trace = _ACTIVE_TRACE.get()
    if trace is not None:
        trace.spatial_queries.append(sql_or_wkt.strip())


def record_llm_usage(
    input_tokens: int = 0,
    output_tokens: int = 0,
    latency_ms: float = 0.0,
    retries: int = 0,
) -> None:
    """Acumula consumo de tokens, retentativas e latência LLM no trace ativo."""
    trace = _ACTIVE_TRACE.get()
    if trace is None:
        return
    trace.input_tokens += input_tokens
    trace.output_tokens += output_tokens
    trace.retries_count += retries
    trace.stages.append(
        StageMetric(name="gemini_api_call", latency_ms=round(latency_ms, 2))
    )


@contextmanager
def trace_execution(
    question: str,
    log_path: str | Path = Path("logs/traces.jsonl"),
) -> Iterator[AgentTraceRecord]:
    """Context manager que captura métricas e grava o registro JSONL ao final da execução."""
    record = AgentTraceRecord(question=question)
    token = _ACTIVE_TRACE.set(record)
    t0 = time.perf_counter()
    try:
        yield record
    except Exception as exc:
        record.errors.append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record.total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _ACTIVE_TRACE.reset(token)

        target = Path(log_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")


def trace_agent_run(log_path: str | Path = Path("logs/traces.jsonl")) -> Callable[[F], F]:
    """Decorador para envolver o método de consulta do agente LangGraph com telemetria JSONL."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            question = kwargs.get("question") or kwargs.get("query")
            if question is None:
                # Extrai primeira string posicional (ignorando self)
                for arg in args:
                    if isinstance(arg, str):
                        question = arg
                        break
            question_str = str(question or "<sem_pergunta>")
            with trace_execution(question=question_str, log_path=log_path):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
