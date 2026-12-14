"""Centralized client: Gemini (LLM/VLM/Structured) + Local Embeddings."""

from __future__ import annotations

import functools
import logging
import os
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

from google import genai
from google.genai import types
from PIL import Image

from .config import GeoAgenticConfig

logger = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


def estimate_tokens(text: str) -> int:
    if not text:
        return 1
    return max(1, len(text) // 3)


class DualQuotaRateLimiter:
    """Thread-safe sliding window controller (61s) for RPM and TPM of Gemini calls."""

    WINDOW_SEC = 61.0

    def __init__(self, max_rpm: int, max_tpm: int) -> None:
        self.max_rpm = max(1, max_rpm)
        self.max_tpm = max(1000, max_tpm)
        self.min_interval = 60.0 / float(self.max_rpm)
        self._lock = threading.Lock()
        self._history: deque[tuple[float, int]] = deque()
        self._last_call_ts: float = 0.0
        self.total_calls: int = 0
        self.total_estimated_tokens: int = 0

    def _prune_old_entries(self, now: float) -> None:
        cutoff = now - self.WINDOW_SEC
        while self._history and self._history[0][0] <= cutoff:
            self._history.popleft()

    def acquire(self, estimated_tokens: int = 500) -> None:
        tokens = max(1, int(estimated_tokens))
        with self._lock:
            while True:
                now = time.monotonic()
                self._prune_old_entries(now)
                wait_reasons: list[float] = []

                if self._last_call_ts > 0:
                    elapsed = now - self._last_call_ts
                    if elapsed < self.min_interval:
                        wait_reasons.append(self.min_interval - elapsed)

                if len(self._history) >= self.max_rpm:
                    wait_reasons.append((self._history[0][0] + self.WINDOW_SEC) - now + 0.25)

                used_tokens = sum(t for _, t in self._history)
                if self._history and (used_tokens + tokens) > self.max_tpm:
                    acc = used_tokens
                    for ts, tok in self._history:
                        acc -= tok
                        if (acc + tokens) <= self.max_tpm:
                            wait_reasons.append((ts + self.WINDOW_SEC) - now + 0.25)
                            break

                sleep_needed = max(wait_reasons) if wait_reasons else 0.0
                if sleep_needed > 0.05:
                    time.sleep(sleep_needed)
                    continue

                exec_ts = time.monotonic()
                self._history.append((exec_ts, tokens))
                self._last_call_ts = exec_ts
                self.total_calls += 1
                self.total_estimated_tokens += tokens
                break


def _is_rate_limit_or_transient_error(exc: Exception) -> bool:
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in (429, 503):
        return True
    msg = str(exc).upper()
    return any(token in msg for token in ("429", "RESOURCE_EXHAUSTED", "RATE LIMIT", "QUOTA", "503", "UNAVAILABLE"))


def _extract_server_retry_delay(exc: Exception) -> float | None:
    match = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", str(exc), re.IGNORECASE)
    return float(match.group(1)) if match else None


def gemini_rate_limited_retry(method: F) -> F:
    @functools.wraps(method)
    def wrapper(self: "GeminiClient", *args: Any, **kwargs: Any) -> Any:
        attempt = 0
        while True:
            try:
                return method(self, *args, **kwargs)
            except Exception as exc:
                attempt += 1
                if not _is_rate_limit_or_transient_error(exc) or attempt > self.config.max_retries:
                    raise
                server_delay = _extract_server_retry_delay(exc)
                if server_delay is not None:
                    total_sleep = min(self.config.max_backoff_sec, server_delay + random.uniform(1.0, 2.5))
                else:
                    total_sleep = min(
                        self.config.max_backoff_sec,
                        self.config.base_backoff_sec * (2 ** (attempt - 1)) + random.uniform(1.0, 2.5),
                    )
                logger.warning("Rate limit (429/503) on Gemini (attempt %d). Waiting %.1fs...", attempt, total_sleep)
                time.sleep(total_sleep)

    return wrapper  # type: ignore[return-value]


class GeminiClient:
    """Encapsulates Gemini calls (LLM/VLM/Structured) and local or API-based embeddings."""

    def __init__(self, config: GeoAgenticConfig) -> None:
        config.validate()
        self.config = config
        self.rate_limiter = DualQuotaRateLimiter(max_rpm=config.max_rpm, max_tpm=config.max_tpm)
        self.client = genai.Client(api_key=config.google_api_key)
        self._local_embedder: Any = None

        if self.config.use_local_embeddings:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                torch.set_num_threads(max(1, os.cpu_count() or 2))

            backend = self.config.local_embedding_backend if device == "cpu" else "torch"
            try:
                self._local_embedder = SentenceTransformer(
                    self.config.local_embedding_model,
                    device=device,
                    backend=backend,
                )
            except Exception as exc:
                logger.warning("Fallback for backend='torch' (%s): %s", type(exc).__name__, exc)
                self._local_embedder = SentenceTransformer(
                    self.config.local_embedding_model,
                    device=device,
                )

            self._local_embedder.max_seq_length = self.config.local_max_seq_length

    @staticmethod
    def _estimate_contents_tokens(contents: list[types.Content], system_instruction: str = "") -> int:
        total_chars = len(system_instruction)
        for content in contents:
            for part in content.parts or []:
                if getattr(part, "text", None):
                    total_chars += len(part.text)
                elif getattr(part, "function_response", None):
                    total_chars += len(str(part.function_response))
                elif getattr(part, "function_call", None):
                    total_chars += len(str(part.function_call))
        return estimate_tokens("x" * total_chars) + 400

    @gemini_rate_limited_retry
    def generate_agent_step(
        self,
        contents: list[types.Content],
        system_instruction: str,
        tools: list[types.Tool] | None = None,
        temperature: float = 0.1,
    ) -> types.GenerateContentResponse:
        est_tokens = self._estimate_contents_tokens(contents, system_instruction)
        self.rate_limiter.acquire(estimated_tokens=est_tokens)

        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            tools=tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        return self.client.models.generate_content(
            model=self.config.llm_model,
            contents=contents,
            config=gen_config,
        )

    @gemini_rate_limited_retry
    def generate_structured(
        self,
        prompt: str,
        response_schema: Any,
        temperature: float = 0.0,
    ) -> tuple[Any, int, int]:
        """Performs structured generation (Pydantic) respecting the rate-limiter and retry."""
        est_tokens = estimate_tokens(prompt) + 300
        self.rate_limiter.acquire(estimated_tokens=est_tokens)

        resp = self.client.models.generate_content(
            model=self.config.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
        parsed = response_schema.model_validate_json(resp.text)
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", est_tokens) or est_tokens) if usage else est_tokens
        out_tok = (
            int(getattr(usage, "candidates_token_count", estimate_tokens(resp.text or "")) or 1)
            if usage
            else estimate_tokens(resp.text or "")
        )
        return parsed, in_tok, out_tok

    @gemini_rate_limited_retry
    def analyze_visual_artifact(self, image_path: str | Path, prompt: str) -> str:
        path = Path(image_path)
        if not path.exists():
            return f"Error: image file not found at '{path}'."

        self.rate_limiter.acquire(estimated_tokens=estimate_tokens(prompt) + 1200)

        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            max_dim = self.config.vlm_max_image_dim
            if max(rgb_img.size) > max_dim:
                rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            response = self.client.models.generate_content(
                model=self.config.vlm_model,
                contents=[rgb_img, prompt],
                config=types.GenerateContentConfig(temperature=0.1),
            )
        return (response.text or "").strip()

    @gemini_rate_limited_retry
    def _embed_single_batch_remote(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        est_tokens = sum(estimate_tokens(t) for t in texts)
        self.rate_limiter.acquire(estimated_tokens=est_tokens)
        result = self.client.models.embed_content(
            model=self.config.embedding_model,
            contents=list(texts),
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.config.embedding_dim,
            ),
        )
        return [list(emb.values) for emb in (result.embeddings or [])]

    def embed_texts_batched(
        self,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        clean_texts = [(t[:1000] if t and t.strip() else "empty geospatial document") for t in texts]
        if not clean_texts:
            return []

        if self._local_embedder is not None:
            import torch

            prefix = "query: " if task_type == "RETRIEVAL_QUERY" else "passage: "
            prefixed = [f"{prefix}{t}" for t in clean_texts]

            with torch.inference_mode():
                embs = self._local_embedder.encode(
                    prefixed,
                    batch_size=self.config.embedding_batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            return embs.astype("float32").tolist()

        all_vectors: list[list[float]] = []
        batch_size = self.config.embedding_batch_size
        for idx in range(0, len(clean_texts), batch_size):
            batch = clean_texts[idx : idx + batch_size]
            all_vectors.extend(self._embed_single_batch_remote(batch, task_type=task_type))
        return all_vectors
