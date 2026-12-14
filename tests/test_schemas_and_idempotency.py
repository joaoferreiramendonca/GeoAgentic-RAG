"""Testes unitários para validação WGS84, reprojeção CRS e idempotência SHA-256 no DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from pydantic import ValidationError

from src.ops.idempotency import IngestionIdempotencyManager, compute_artifact_sha256
from src.ops.schemas import (
    BoundingBoxWGS84,
    SpatialQueryParams,
    WGS84Point,
    reproject_coords_to_wgs84,
)


def test_wgs84_point_rejects_invalid_coordinates() -> None:
    """Coordenadas fora de [-180..180, -90..90] ou NaN devem falhar na validação."""
    valid = WGS84Point(longitude=-34.8731, latitude=-7.9408)
    assert valid.to_wkt() == "POINT(-34.8731 -7.9408)"

    with pytest.raises(ValidationError):
        WGS84Point(longitude=185.0, latitude=-8.0)

    with pytest.raises(ValidationError):
        WGS84Point(longitude=-35.0, latitude=-95.0)

    with pytest.raises(ValidationError):
        WGS84Point(longitude=float("nan"), latitude=-8.0)


def test_reproject_sirgas2000_utm25s_to_wgs84() -> None:
    """Reprojeção de SIRGAS 2000 / UTM zone 25S (EPSG:31985) deve retornar WGS84 válido."""
    # Coordenada aproximada na Região Metropolitana do Recife / Paulista-PE
    pt_wgs84 = reproject_coords_to_wgs84(x=293500.0, y=9121500.0, source_crs="EPSG:31985")
    assert -35.2 < pt_wgs84.longitude < -34.6
    assert -8.2 < pt_wgs84.latitude < -7.7


def test_spatial_query_params_prevents_sql_injection() -> None:
    """Identificadores SQL maliciosos devem ser bloqueados pelo schema Pydantic."""
    with pytest.raises(ValidationError):
        SpatialQueryParams(
            table_name="geo_documents; DROP TABLE geo_documents--",
            point=WGS84Point(longitude=-34.87, latitude=-7.94),
        )

    valid_query = SpatialQueryParams(
        predicate="ST_DWithin",
        bbox=BoundingBoxWGS84(min_lon=-34.9, min_lat=-8.0, max_lon=-34.8, max_lat=-7.9),
        distance_degrees=0.01,
        layer_filter="Setores",
    )
    where_sql, params = valid_query.build_where_clause()
    assert "ST_DWithin(geom, ST_GeomFromText(?), ?)" in where_sql
    assert params[1] == 0.01
    assert params[2] == "Setores"


def test_idempotency_blocks_duplicate_files_and_detects_shapefile_changes(tmp_path: Path) -> None:
    """Valida bloqueio de reingestão por SHA-256 e sensibilidade a alterações em sidecars .dbf."""
    con = duckdb.connect(":memory:")
    manager = IngestionIdempotencyManager(con)

    # 1. Teste com arquivo PDF único
    pdf_file = tmp_path / "relatorio_sgb.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 conteudo tecnico simulado")

    assert manager.is_already_ingested(pdf_file) is False
    digest_1 = manager.mark_ingested(pdf_file, modality="pdf", records_count=14)
    assert len(digest_1) == 64
    assert manager.is_already_ingested(pdf_file) is True

    # Cópia em outro diretório com mesmo conteúdo continua bloqueada pelo SHA-256
    copied_pdf = tmp_path / "subpasta" / "copia_relatorio.pdf"
    copied_pdf.parent.mkdir()
    copied_pdf.write_bytes(b"%PDF-1.4 conteudo tecnico simulado")
    assert manager.is_already_ingested(copied_pdf) is True

    # 2. Teste com Shapefile multi-arquivo (.shp + .dbf)
    shp_file = tmp_path / "setores.shp"
    dbf_file = tmp_path / "setores.dbf"
    shp_file.write_bytes(b"SHP_GEOMETRY_BYTES_V1")
    dbf_file.write_bytes(b"DBF_ATTRIBUTES_V1")

    hash_v1, _ = compute_artifact_sha256(shp_file)
    manager.mark_ingested(shp_file, modality="vector", records_count=8)
    assert manager.is_already_ingested(shp_file) is True

    # Alterar apenas a tabela de atributos (.dbf) deve invalidar o cache de idempotência
    dbf_file.write_bytes(b"DBF_ATTRIBUTES_V2_UPDATED")
    hash_v2, _ = compute_artifact_sha256(shp_file)
    assert hash_v1 != hash_v2
    assert manager.is_already_ingested(shp_file) is False
    con.close()
