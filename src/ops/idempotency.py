"""Controle de idempotência via SHA-256 no DuckDB para evitar reingestão e gasto de cota."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import duckdb

SHAPEFILE_SIDECAR_EXTS = (".shp", ".shx", ".dbf", ".prj", ".cpg")


def compute_artifact_sha256(artifact_path: str | Path) -> tuple[str, int]:
    """
    Calcula hash SHA-256 determinístico baseado no conteúdo e tamanho total em bytes:
    - Arquivos únicos (.pdf, .geojson, .tif): hash puro dos bytes (invariante a renomeação).
    - Shapefiles (.shp): agrega todos os sidecars existentes (.shp, .shx, .dbf, .prj, .cpg).
    - File Geodatabases (.gdb): percorre todos os arquivos internos ordenados por caminho relativo.
    """
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Artefato não encontrado para cálculo de hash: {path}")

    hasher = hashlib.sha256()
    total_bytes = 0

    if path.is_dir():
        files_to_hash = sorted(p for p in path.rglob("*") if p.is_file())
        for file_item in files_to_hash:
            hasher.update(file_item.relative_to(path).as_posix().encode("utf-8"))
            with file_item.open("rb") as fp:
                while chunk := fp.read(65536):
                    hasher.update(chunk)
                    total_bytes += len(chunk)
    elif path.suffix.lower() == ".shp":
        files_to_hash = sorted(
            p
            for ext in SHAPEFILE_SIDECAR_EXTS
            if (p := path.with_suffix(ext)).exists() and p.is_file()
        )
        for file_item in files_to_hash:
            hasher.update(file_item.suffix.lower().encode("utf-8"))
            with file_item.open("rb") as fp:
                while chunk := fp.read(65536):
                    hasher.update(chunk)
                    total_bytes += len(chunk)
    else:
        with path.open("rb") as fp:
            while chunk := fp.read(65536):
                hasher.update(chunk)
                total_bytes += len(chunk)

    return hasher.hexdigest(), total_bytes


class IngestionIdempotencyManager:
    """Gerencia a tabela `ingested_files` no DuckDB para bloquear reprocessamento duplicado."""

    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self.con = connection
        self._ensure_table()

    def _ensure_table(self) -> None:
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS ingested_files (
                sha256 VARCHAR PRIMARY KEY,
                file_path VARCHAR NOT NULL,
                file_name VARCHAR NOT NULL,
                modality VARCHAR NOT NULL,
                file_size_bytes BIGINT NOT NULL,
                records_count INTEGER NOT NULL,
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

    def is_already_ingested(self, artifact_path: str | Path) -> bool:
        """Retorna True se o conteúdo (SHA-256) do artefato já estiver registrado no DuckDB."""
        digest, _ = compute_artifact_sha256(artifact_path)
        row = self.con.execute(
            "SELECT 1 FROM ingested_files WHERE sha256 = ? LIMIT 1;",
            [digest],
        ).fetchone()
        return row is not None

    def mark_ingested(
        self,
        artifact_path: str | Path,
        modality: str,
        records_count: int,
    ) -> str:
        """Registra o hash SHA-256 do artefato após conclusão da ingestão."""
        path = Path(artifact_path)
        digest, size_bytes = compute_artifact_sha256(path)
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        self.con.execute(
            """
            INSERT INTO ingested_files (
                sha256, file_path, file_name, modality, file_size_bytes, records_count, ingested_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (sha256) DO UPDATE SET
                file_path = EXCLUDED.file_path,
                records_count = EXCLUDED.records_count,
                ingested_at = EXCLUDED.ingested_at;
            """,
            [digest, str(path), path.name, modality, size_bytes, int(records_count), now_utc],
        )
        return digest

    def summary(self) -> dict[str, int]:
        """Retorna total de arquivos únicos e soma de registros indexados."""
        row = self.con.execute(
            "SELECT COUNT(*), COALESCE(SUM(records_count), 0) FROM ingested_files;"
        ).fetchone()
        return {
            "unique_files": int(row[0]) if row else 0,
            "total_records": int(row[1]) if row else 0,
        }
