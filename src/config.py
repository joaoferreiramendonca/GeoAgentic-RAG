"""Global settings optimized for CPU/GPU and Gemini."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv


def resolve_google_api_key() -> str:
    load_dotenv(override=False)
    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "google_api_key", "gemini_api_key"):
        api_key = os.getenv(env_name, "").strip()
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
            return api_key

    try:
        from google.colab import userdata  # type: ignore

        for secret_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "google_api_key", "gemini_api_key"):
            try:
                secret_val = userdata.get(secret_name)
                if secret_val and str(secret_val).strip():
                    clean = str(secret_val).strip()
                    os.environ["GOOGLE_API_KEY"] = clean
                    return clean
            except Exception:
                continue
    except Exception as exc:
        warnings.warn(
            f"Colab Secrets inaccessible in this process ({type(exc).__name__}). "
            "If using '!python', export os.environ['GOOGLE_API_KEY'] in the kernel beforehand.",
            RuntimeWarning,
            stacklevel=2,
        )

    return ""


@dataclass(slots=True)
class GeoAgenticConfig:
    """Operational parameters of the GeoAgentic-RAG pipeline."""

    google_api_key: str = field(default_factory=resolve_google_api_key)

    llm_model: str = "gemini-2.5-flash"
    vlm_model: str = "gemini-2.5-flash"

    use_local_embeddings: bool = True
    local_embedding_model: str = "intfloat/multilingual-e5-small"
    local_embedding_backend: str = "openvino"
    local_max_seq_length: int = 256
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    max_rpm: int = 10
    max_tpm: int = 24_000
    max_retries: int = 5
    base_backoff_sec: float = 10.0
    max_backoff_sec: float = 60.0

    max_agent_iterations: int = 4
    langgraph_recursion_limit: int = 16

    base_dir: Path = field(default_factory=lambda: Path.cwd())
    raw_data_dir: Path = field(default_factory=lambda: Path("data/raw"))
    extracted_media_dir: Path = field(default_factory=lambda: Path("data/extracted_media"))
    duckdb_path: Path = field(default_factory=lambda: Path("data/geoagentic.duckdb"))

    target_crs: str = "EPSG:4326"
    metric_crs: str = "EPSG:3857"
    polygon_simplify_tolerance: float = 0.0005
    max_polygon_vertices: int = 1500
    vlm_max_image_dim: int = 1024

    def ensure_directories(self) -> None:
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_media_dir.mkdir(parents=True, exist_ok=True)
        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    def validate(self) -> None:
        if not self.google_api_key:
            raise EnvironmentError(
                "Set GOOGLE_API_KEY in the environment (os.environ['GOOGLE_API_KEY']) or in Colab Secrets."
            )
