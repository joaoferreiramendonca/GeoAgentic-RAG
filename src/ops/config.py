"""Gerenciamento centralizado de configurações via pydantic-settings (.env + Colab Secrets)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GeoAgenticSettings(BaseSettings):
    """Configurações tipadas com resolução automática de segredos no Colab ou .env local."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Credenciais e limites do Google Gemini Free Tier
    google_api_key: str = Field(default="", validation_alias="GOOGLE_API_KEY")
    gemini_llm_model: str = Field(default="gemini-2.5-flash", validation_alias="GEMINI_LLM_MODEL")
    gemini_vlm_model: str = Field(default="gemini-2.5-flash", validation_alias="GEMINI_VLM_MODEL")
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        validation_alias="GEMINI_EMBEDDING_MODEL",
    )
    gemini_max_rpm: int = Field(default=12, ge=1, le=120, validation_alias="GEMINI_MAX_RPM")
    gemini_max_retries: int = Field(default=5, ge=1, le=10, validation_alias="GEMINI_MAX_RETRIES")

    # Armazenamento e telemetria
    duckdb_path: Path = Field(default=Path("data/geoagentic.duckdb"), validation_alias="DUCKDB_PATH")
    traces_log_path: Path = Field(
        default=Path("logs/traces.jsonl"),
        validation_alias="TRACES_LOG_PATH",
    )
    embedding_dim: int = Field(default=768, ge=64, le=3072, validation_alias="EMBEDDING_DIM")
    environment: Literal["colab", "local", "ci"] = Field(
        default="colab",
        validation_alias="APP_ENV",
    )

    @model_validator(mode="after")
    def _resolve_colab_secrets_and_dirs(self) -> GeoAgenticSettings:
        """Busca GOOGLE_API_KEY nos Secrets do Colab caso não esteja no ambiente/.env."""
        if not self.google_api_key:
            try:
                from google.colab import userdata  # type: ignore[import-not-found]

                secret_val = userdata.get("GOOGLE_API_KEY")
                if secret_val:
                    self.google_api_key = secret_val.strip()
                    os.environ["GOOGLE_API_KEY"] = self.google_api_key
            except Exception:
                # Ambiente fora do Colab ou segredo ainda não cadastrado
                pass

        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        self.traces_log_path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def require_api_key(self) -> str:
        """Garante que a chave da API esteja presente antes de chamadas externas."""
        if not self.google_api_key.strip():
            raise OSError(
                "GOOGLE_API_KEY ausente. Defina no arquivo .env ou nos Secrets do Google Colab."
            )
        return self.google_api_key
