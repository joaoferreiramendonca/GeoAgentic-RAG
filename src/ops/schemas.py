"""Modelos Pydantic rigorosos para validação WGS84, parâmetros SQL/espaciais e saída do agente."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pyproj import Transformer

SAFE_SQL_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")


class WGS84Point(BaseModel):
    """Coordenada geográfica validada estritamente em WGS84 (EPSG:4326)."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    longitude: float = Field(..., ge=-180.0, le=180.0, description="Longitude decimal em graus.")
    latitude: float = Field(..., ge=-90.0, le=90.0, description="Latitude decimal em graus.")

    def to_wkt(self) -> str:
        """Serializa o ponto como WKT padrão."""
        return f"POINT({self.longitude} {self.latitude})"


class BoundingBoxWGS84(BaseModel):
    """Envelope retangular validado em WGS84 (EPSG:4326)."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    min_lon: float = Field(..., ge=-180.0, le=180.0)
    min_lat: float = Field(..., ge=-90.0, le=90.0)
    max_lon: float = Field(..., ge=-180.0, le=180.0)
    max_lat: float = Field(..., ge=-90.0, le=90.0)

    @model_validator(mode="after")
    def _validate_bounds_order(self) -> BoundingBoxWGS84:
        if self.min_lon >= self.max_lon:
            raise ValueError(f"min_lon ({self.min_lon}) deve ser menor que max_lon ({self.max_lon}).")
        if self.min_lat >= self.max_lat:
            raise ValueError(f"min_lat ({self.min_lat}) deve ser menor que max_lat ({self.max_lat}).")
        return self

    def to_wkt(self) -> str:
        """Serializa o BBox como polígono WKT fechado."""
        return (
            f"POLYGON(({self.min_lon} {self.min_lat}, {self.max_lon} {self.min_lat}, "
            f"{self.max_lon} {self.max_lat}, {self.min_lon} {self.max_lat}, "
            f"{self.min_lon} {self.min_lat}))"
        )


def reproject_coords_to_wgs84(x: float, y: float, source_crs: str = "EPSG:31985") -> WGS84Point:
    """Reprojeta um par de coordenadas de um CRS projetado/geográfico para WGS84 validado."""
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x, y)
    return WGS84Point(longitude=float(lon), latitude=float(lat))


class SpatialQueryParams(BaseModel):
    """Valida identificadores e predicados espaciais antes de montar SQL no DuckDB."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    table_name: str = Field(default="geo_documents")
    geom_column: str = Field(default="geom")
    predicate: Literal["ST_Intersects", "ST_DWithin", "ST_Contains", "ST_Within"] = Field(
        default="ST_Intersects"
    )
    point: WGS84Point | None = None
    bbox: BoundingBoxWGS84 | None = None
    distance_degrees: float | None = Field(default=None, gt=0.0, le=10.0)
    layer_filter: str | None = Field(default=None, max_length=128)
    top_k: int = Field(default=5, ge=1, le=50)

    @field_validator("table_name", "geom_column")
    @classmethod
    def _validate_sql_identifier(cls, value: str) -> str:
        if not SAFE_SQL_IDENTIFIER_RE.match(value):
            raise ValueError(f"Identificador SQL inválido ou inseguro: '{value}'.")
        return value

    @model_validator(mode="after")
    def _validate_geometry_requirements(self) -> SpatialQueryParams:
        if self.point is None and self.bbox is None:
            raise ValueError("Informe ao menos 'point' ou 'bbox' para a consulta espacial.")
        if self.predicate == "ST_DWithin" and self.distance_degrees is None:
            raise ValueError("O predicado 'ST_DWithin' exige 'distance_degrees' > 0.")
        return self

    def build_where_clause(self) -> tuple[str, list[Any]]:
        """Gera cláusula WHERE parametrizada (prevenindo SQL injection) e lista de parâmetros."""
        target_wkt = self.point.to_wkt() if self.point is not None else self.bbox.to_wkt()  # type: ignore[union-attr]
        params: list[Any] = [target_wkt]

        if self.predicate == "ST_DWithin":
            clauses = [f"ST_DWithin({self.geom_column}, ST_GeomFromText(?), ?)"]
            params.append(self.distance_degrees)
        else:
            clauses = [f"{self.predicate}({self.geom_column}, ST_GeomFromText(?))"]

        if self.layer_filter:
            clauses.append("layer_name = ?")
            params.append(self.layer_filter)

        return " AND ".join(clauses), params


class CitationItem(BaseModel):
    """Citação rastreável vinculada a uma camada SIG, documento PDF ou foto de campo."""

    doc_id: str
    source_file: str
    modality: str
    layer_name: str | None = None
    page_or_feature: str | None = None
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)


class GeoAgentResponse(BaseModel):
    """Contrato estruturado de saída final do pipeline GeoAgentic-RAG."""

    answer: str = Field(..., min_length=1)
    citations: list[CitationItem] = Field(default_factory=list)
    tools_invoked: list[str] = Field(default_factory=list)
    spatial_queries_executed: list[str] = Field(default_factory=list)
    inspected_media_paths: list[str] = Field(default_factory=list)
    trace_id: str | None = None
