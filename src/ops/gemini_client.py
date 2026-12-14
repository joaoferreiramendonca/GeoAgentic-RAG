"""Cliente Google Gemini blindado com throttling proativo (RPM), retry/jitter (tenacity) e FinOps."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.ops.config import GeoAgenticSettings
from src.ops.telemetry import record_llm_usage

logger = logging.getLogger(__name__)


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """Identifica erros 429 RESOURCE_EXHAUSTED ou indisponibilidade transitória (503)."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in (429, 503):
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("429", "RESOURCE_EXHAUSTED", "RATE LIMIT", "QUOTA", "503", "UNAVAILABLE")
    )


@dataclass(slots=True)
class FinOpsStats:
    """Contabilidade acumulada de chamadas, tokens e latência por ciclo de execução."""

    total_requests: int = 0
    total_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_latency_ms: float = 0.0

    def reset(self) -> None:
        self.total_requests = 0
        self.total_retries = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_latency_ms = 0.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "total_retries": self.total_retries,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "total_latency_ms": round(self.total_latency_ms, 2),
        }


class ProactiveRPMThrottle:
    """Controlador thread-safe que garante espaçamento dinâmico e teto na janela de 60s."""

    WINDOW_SEC = 60.0

    def __init__(self, max_rpm: int) -> None:
        self.max_rpm = max(1, max_rpm)
        self.min_interval = self.WINDOW_SEC / float(self.max_rpm)
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()
        self._last_exec_ts: float | None = None

    def acquire(self) -> float:
        """Aguarda dinamicamente se necessário para respeitar max_rpm. Retorna tempo dormido (s)."""
        with self._lock:
            now = time.monotonic()
            cutoff = now - self.WINDOW_SEC
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()

            wait_for_pacing = 0.0
            if self._last_exec_ts is not None:
                elapsed = now - self._last_exec_ts
                if elapsed < self.min_interval:
                    wait_for_pacing = self.min_interval - elapsed

            wait_for_window = 0.0
            if len(self._timestamps) >= self.max_rpm:
                wait_for_window = max(0.0, (self._timestamps[0] + self.WINDOW_SEC) - now + 0.05)

            sleep_sec = max(wait_for_pacing, wait_for_window)
            if sleep_sec > 0.005:
                time.sleep(sleep_sec)

            exec_now = time.monotonic()
            self._timestamps.append(exec_now)
            self._last_exec_ts = exec_now
            return sleep_sec


class ResilientGeminiClient:
    """Wrapper FinOps e Rate-Limit para LLM, VLM e Batch Embeddings da SDK google-genai."""

    def __init__(
        self,
        settings: GeoAgenticSettings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or GeoAgenticSettings()
        if client is not None:
            self._client = client
        else:
            api_key = self.settings.require_api_key()
            self._client = genai.Client(api_key=api_key)

        self.throttle = ProactiveRPMThrottle(max_rpm=self.settings.gemini_max_rpm)
        self.stats = FinOpsStats()

    def _extract_usage_tokens(self, response: Any, fallback_input_text: str = "") -> tuple[int, int]:
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            if in_tok > 0 or out_tok > 0:
                return in_tok, out_tok

        est_in = max(1, len(fallback_input_text) // 4)
        out_text = getattr(response, "text", "") or ""
        est_out = max(0, len(out_text) // 4)
        return est_in, est_out

    def _execute_with_resilience(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Aplica throttling proativo antes de cada tentativa e retry/jitter via tenacity."""
        attempt_counter = {"count": 0}

        @retry(
            retry=retry_if_exception(_is_retryable_gemini_error),
            stop=stop_after_attempt(self.settings.gemini_max_retries),
            wait=wait_exponential_jitter(initial=2.0, max=60.0, jitter=1.5),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        def _wrapped_call() -> Any:
            attempt_counter["count"] += 1
            if attempt_counter["count"] > 1:
                self.stats.total_retries += 1
            self.throttle.acquire()
            return fn(*args, **kwargs)

        t0 = time.perf_counter()
        result = _wrapped_call()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.total_requests += 1
        self.stats.total_latency_ms += elapsed_ms
        return result, elapsed_ms, max(0, attempt_counter["count"] - 1)

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.1,
        response_mime_type: str | None = None,
    ) -> str:
        """Gera resposta textual via Gemini LLM contabilizando tokens e latência."""
        cfg_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if response_mime_type:
            cfg_kwargs["response_mime_type"] = response_mime_type

        response, elapsed_ms, retries = self._execute_with_resilience(
            self._client.models.generate_content,
            model=self.settings.gemini_llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        in_tok, out_tok = self._extract_usage_tokens(response, prompt)
        self.stats.input_tokens += in_tok
        self.stats.output_tokens += out_tok
        record_llm_usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=elapsed_ms,
            retries=retries,
        )
        return (getattr(response, "text", None) or "").strip()

    def analyze_image(
        self,
        image_path: str | Path,
        prompt: str,
        max_dim: int = 1024,
    ) -> str:
        """Executa inspeção visual (VLM) redimensionando a imagem localmente para economizar tokens."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Artefato visual não encontrado: {path}")

        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            if max(rgb_img.size) > max_dim:
                rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            response, elapsed_ms, retries = self._execute_with_resilience(
                self._client.models.generate_content,
                model=self.settings.gemini_vlm_model,
                contents=[rgb_img, prompt],
                config=types.GenerateContentConfig(temperature=0.1),
            )

        in_tok, out_tok = self._extract_usage_tokens(response, prompt)
        self.stats.input_tokens += in_tok
        self.stats.output_tokens += out_tok
        record_llm_usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=elapsed_ms,
            retries=retries,
        )
        return (getattr(response, "text", None) or "").strip()

    def embed_batch(
        self,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 16,
    ) -> list[list[float]]:
        """Gera embeddings em lotes controlados respeitando max_rpm do Free Tier."""
        clean_texts = [t.strip() if t and t.strip() else "documento vazio" for t in texts]
        if not clean_texts:
            return []

        all_embeddings: list[list[float]] = []
        for idx in range(0, len(clean_texts), batch_size):
            batch = clean_texts[idx : idx + batch_size]
            response, elapsed_ms, retries = self._execute_with_resilience(
                self._client.models.embed_content,
                model=self.settings.gemini_embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.settings.embedding_dim,
                ),
            )
            est_in = sum(max(1, len(item) // 4) for item in batch)
            self.stats.input_tokens += est_in
            record_llm_usage(
                input_tokens=est_in,
                output_tokens=0,
                latency_ms=elapsed_ms,
                retries=retries,
            )
            for emb in getattr(response, "embeddings", None) or []:
                all_embeddings.append(list(emb.values))

        return all_embeddings
