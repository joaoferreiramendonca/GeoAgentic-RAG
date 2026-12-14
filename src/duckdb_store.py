"""Hybrid database (Vector + Text + Spatial WGS84 + Exact Identifiers) on DuckDB."""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

logger = logging.getLogger(__name__)

_ID_TOKEN_RE = re.compile(r"\b[a-zA-Z]*\d+[a-zA-Z0-9_.-]*\b")


def _sanitize_json_tree(obj: Any) -> Any:
    """Recursively replaces NaN/Infinity floats with None so JSON is strictly RFC 8259 compliant."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_tree(v) for v in obj]
    return obj


def _normalize_identifier_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = nfkd.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[_/.-]+", " ", ascii_text).strip()


def _build_exact_regex_patterns(
    query_text: str,
    explicit_terms: list[str] | None = None,
    max_patterns: int = 6,
) -> list[str]:
    """Extracts numeric/alphanumeric identifiers and generates RE2 patterns with word boundaries."""
    raw_candidates: list[str] = []
    if explicit_terms:
        raw_candidates.extend(str(t) for t in explicit_terms if str(t).strip())
    raw_candidates.extend(_ID_TOKEN_RE.findall(str(query_text or "")))

    patterns: list[str] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        norm = _normalize_identifier_text(raw)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        if norm.isdigit():
            stripped = norm.lstrip("0") or "0"
            pat = rf"(^|[^a-z0-9])0*{re.escape(stripped)}([^a-z0-9]|$)"
        else:
            pat = rf"(^|[^a-z0-9]){re.escape(norm)}([^a-z0-9]|$)"
        patterns.append(pat)
        if len(patterns) >= max_patterns:
            break
    return patterns


@dataclass(slots=True)
class GeoDocumentRecord:
    """Represents a multimodal/geospatial indexable unit in DuckDB."""

    doc_id: str
    source_file: str
    modality: str
    layer_name: str
    title: str
    content: str
    metadata: dict[str, Any]
    media_paths: list[str]
    wkt_geometry: str | None = None
    embedding: list[float] | None = None


class DuckDBGeoStore:
    """Manages spatial indexes (spatial), vector HNSW indexes (vss), and textual BM25 indexes (fts)."""

    def __init__(self, db_path: str | Path, embedding_dim: int = 384) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        self.con = duckdb.connect(str(self.db_path))
        self._initialize_extensions_and_schema()
        self.sanitize_legacy_metadata_json()

    def _initialize_extensions_and_schema(self) -> None:
        for ext in ("spatial", "vss", "fts"):
            self.con.execute(f"INSTALL {ext};")
            self.con.execute(f"LOAD {ext};")

        self.con.execute("SET hnsw_enable_experimental_persistence = true;")

        self.con.execute(
            f"""
            CREATE TABLE IF NOT EXISTS geo_documents (
                doc_id VARCHAR PRIMARY KEY,
                source_file VARCHAR NOT NULL,
                modality VARCHAR NOT NULL,
                layer_name VARCHAR NOT NULL,
                title VARCHAR NOT NULL,
                content VARCHAR NOT NULL,
                metadata_json VARCHAR NOT NULL,
                media_paths_json VARCHAR NOT NULL,
                geom GEOMETRY,
                embedding FLOAT[{self.embedding_dim}]
            );
            """
        )

    def sanitize_legacy_metadata_json(self) -> int:
        """Normaliza tokens não-RFC 8259 (NaN/Infinity) em metadata_json legado para null."""
        rows = self.con.execute(
            """
            SELECT doc_id, metadata_json
            FROM geo_documents
            WHERE metadata_json LIKE '%NaN%' OR metadata_json LIKE '%Infinity%';
            """
        ).fetchall()
        if not rows:
            return 0

        updated = 0
        for doc_id, raw_json in rows:
            try:
                parsed = json.loads(raw_json)
                sanitized_obj = _sanitize_json_tree(parsed)
                cleaned = json.dumps(sanitized_obj, ensure_ascii=False, allow_nan=False)
            except Exception:
                cleaned = re.sub(r"(?<=[:\[,])\s*-?(?:NaN|Infinity)(?=\s*[,}\]])", " null", raw_json)

            if cleaned != raw_json:
                self.con.execute(
                    "UPDATE geo_documents SET metadata_json = ? WHERE doc_id = ?;",
                    [cleaned, doc_id],
                )
                updated += 1

        if updated > 0:
            logger.info("Sanitized %d legacy DuckDB records containing NaN/Infinity.", updated)
            self.rebuild_indexes()
        return updated

    def upsert_records(self, records: list[GeoDocumentRecord]) -> int:
        if not records:
            return 0

        for rec in records:
            if rec.embedding is None or len(rec.embedding) != self.embedding_dim:
                raise ValueError(
                    f"Invalid embedding for doc_id='{rec.doc_id}': expected dim={self.embedding_dim}."
                )

            clean_meta = _sanitize_json_tree(rec.metadata)
            meta_str = json.dumps(clean_meta, ensure_ascii=False, allow_nan=False)
            media_str = json.dumps(rec.media_paths, ensure_ascii=False, allow_nan=False)

            if rec.wkt_geometry:
                self.con.execute(
                    f"""
                    INSERT OR REPLACE INTO geo_documents (
                        doc_id, source_file, modality, layer_name, title,
                        content, metadata_json, media_paths_json, geom, embedding
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ST_GeomFromText(?), ?::FLOAT[{self.embedding_dim}]);
                    """,
                    [
                        rec.doc_id,
                        rec.source_file,
                        rec.modality,
                        rec.layer_name,
                        rec.title,
                        rec.content,
                        meta_str,
                        media_str,
                        rec.wkt_geometry,
                        rec.embedding,
                    ],
                )
            else:
                self.con.execute(
                    f"""
                    INSERT OR REPLACE INTO geo_documents (
                        doc_id, source_file, modality, layer_name, title,
                        content, metadata_json, media_paths_json, geom, embedding
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?::FLOAT[{self.embedding_dim}]);
                    """,
                    [
                        rec.doc_id,
                        rec.source_file,
                        rec.modality,
                        rec.layer_name,
                        rec.title,
                        rec.content,
                        meta_str,
                        media_str,
                        rec.embedding,
                    ],
                )

        self.rebuild_indexes()
        return len(records)

    def rebuild_indexes(self) -> None:
        total = self.con.execute("SELECT COUNT(*) FROM geo_documents;").fetchone()[0]
        if total == 0:
            return

        self.con.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_geo_docs_hnsw
            ON geo_documents USING HNSW (embedding)
            WITH (metric = 'cosine');
            """
        )

        self.con.execute(
            """
            PRAGMA create_fts_index(
                'geo_documents',
                'doc_id',
                'title',
                'content',
                'layer_name',
                'source_file',
                'media_paths_json',
                stemmer = 'portuguese',
                stopwords = 'none',
                overwrite = 1
            );
            """
        )
        logger.info("DuckDB indexes (HNSW + FTS) updated for %d documents.", total)

    def get_catalog_summary(self) -> list[dict[str, Any]]:
        """Returns a concise inventory of the layers and indexed attribute schemas."""
        rows = self.con.execute(
            """
            SELECT
                modality,
                layer_name,
                source_file,
                COUNT(*) AS num_records,
                COUNT(geom) AS num_georeferenced,
                ST_XMin(ST_Envelope(ST_Collect(list(geom)))) AS xmin,
                ST_YMin(ST_Envelope(ST_Collect(list(geom)))) AS ymin,
                ST_XMax(ST_Envelope(ST_Collect(list(geom)))) AS xmax,
                ST_YMax(ST_Envelope(ST_Collect(list(geom)))) AS ymax,
                ANY_VALUE(metadata_json) AS sample_meta
            FROM geo_documents
            GROUP BY modality, layer_name, source_file
            ORDER BY modality, layer_name;
            """
        ).fetchall()

        catalog: list[dict[str, Any]] = []
        for modality, layer_name, source_file, n_rec, n_geo, xmin, ymin, xmax, ymax, sample_meta in rows:
            bbox = (
                [round(float(xmin), 5), round(float(ymin), 5), round(float(xmax), 5), round(float(ymax), 5)]
                if xmin is not None and ymin is not None and xmax is not None and ymax is not None
                else None
            )
            attr_keys: list[str] = []
            if sample_meta:
                try:
                    meta = json.loads(sample_meta)
                    if isinstance(meta.get("attributes"), dict):
                        attr_keys = list(meta["attributes"].keys())
                except Exception:
                    pass

            entry: dict[str, Any] = {
                "modality": modality,
                "layer_name": layer_name,
                "source_file": source_file,
                "num_records": int(n_rec),
                "num_georeferenced": int(n_geo),
                "bbox_wgs84": bbox,
            }
            if attr_keys:
                entry["attribute_keys"] = attr_keys
            catalog.append(entry)
        return catalog

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
        modality_filter: str | None = None,
        layer_filter: str | None = None,
        exact_terms: list[str] | None = None,
        center_lon: float | None = None,
        center_lat: float | None = None,
        radius_meters: float | None = None,
        aoi_wkt: str | None = None,
        spatial_predicate: str = "intersects",
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """
        Performs 3-way hybrid search (Cosine HNSW + BM25 + Exact Identifiers)
        with structured filters by modality, layer, and WGS84 geometry.
        """
        where_clauses: list[str] = ["1=1"]
        filter_params: list[Any] = []

        if modality_filter:
            where_clauses.append("LOWER(TRIM(d.modality)) = LOWER(TRIM(?))")
            filter_params.append(modality_filter)

        if layer_filter:
            where_clauses.append(
                "(LOWER(TRIM(d.layer_name)) = LOWER(TRIM(?)) OR LOWER(TRIM(d.source_file)) = LOWER(TRIM(?)))"
            )
            filter_params.extend([layer_filter, layer_filter])

        if center_lon is not None and center_lat is not None and radius_meters is not None:
            where_clauses.append(
                """
                d.geom IS NOT NULL AND ST_Distance(
                    ST_Transform(d.geom, 'EPSG:4326', 'EPSG:3857', true),
                    ST_Transform(ST_Point(?, ?), 'EPSG:4326', 'EPSG:3857', true)
                ) <= ?
                """
            )
            filter_params.extend([float(center_lon), float(center_lat), float(radius_meters)])

        if aoi_wkt:
            pred = spatial_predicate.lower().strip()
            spatial_fn = "ST_Within" if pred == "within" else "ST_Intersects"
            where_clauses.append(f"d.geom IS NOT NULL AND {spatial_fn}(d.geom, ST_GeomFromText(?))")
            filter_params.append(aoi_wkt)

        exact_patterns = _build_exact_regex_patterns(query_text=query_text, explicit_terms=exact_terms)
        exact_params: list[Any] = []
        if exact_patterns:
            norm_blob_expr = (
                "regexp_replace(lower("
                "COALESCE(d.title, '') || ' ' || COALESCE(d.content, '') || ' ' || "
                "COALESCE(d.metadata_json, '') || ' ' || COALESCE(d.media_paths_json, '')"
                "), '[_/.-]+', ' ', 'g')"
            )
            case_terms = " + ".join(
                [f"CASE WHEN regexp_matches({norm_blob_expr}, ?) THEN 1.0 ELSE 0.0 END" for _ in exact_patterns]
            )
            exact_score_sql = f"(({case_terms}) / {float(len(exact_patterns))}) AS exact_score"
            exact_params.extend(exact_patterns)
        else:
            exact_score_sql = "0.0 AS exact_score"

        where_sql = " AND ".join(where_clauses)
        candidate_limit = max(top_k * 4, 20)

        sql = f"""
        WITH filtered AS (
            SELECT
                d.doc_id,
                d.source_file,
                d.modality,
                d.layer_name,
                d.title,
                d.content,
                d.metadata_json,
                d.media_paths_json,
                ST_AsText(d.geom) AS geom_wkt,
                {exact_score_sql},
                array_cosine_similarity(d.embedding, ?::FLOAT[{self.embedding_dim}]) AS vec_score,
                fts_main_geo_documents.match_bm25(d.doc_id, ?) AS bm25_score
            FROM geo_documents d
            WHERE {where_sql}
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (ORDER BY vec_score DESC NULLS LAST) AS rank_vec,
                CASE
                    WHEN bm25_score IS NOT NULL
                    THEN ROW_NUMBER() OVER (ORDER BY bm25_score DESC NULLS LAST)
                    ELSE NULL
                END AS rank_bm25,
                CASE
                    WHEN exact_score > 0.0
                    THEN ROW_NUMBER() OVER (ORDER BY exact_score DESC, vec_score DESC NULLS LAST)
                    ELSE NULL
                END AS rank_exact
            FROM filtered
            QUALIFY rank_vec <= {candidate_limit} OR rank_bm25 <= {candidate_limit} OR rank_exact IS NOT NULL
        )
        SELECT
            doc_id,
            source_file,
            modality,
            layer_name,
            title,
            content,
            metadata_json,
            media_paths_json,
            geom_wkt,
            exact_score,
            vec_score,
            bm25_score,
            (
                1.0 / ({rrf_k} + rank_vec) +
                COALESCE(1.0 / ({rrf_k} + rank_bm25), 0.0) +
                COALESCE(2.5 / ({rrf_k} + rank_exact), 0.0)
            ) AS rrf_score
        FROM ranked
        ORDER BY rrf_score DESC
        LIMIT ?;
        """

        params: list[Any] = [*exact_params, query_embedding, query_text, *filter_params, int(top_k)]
        rows = self.con.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            (
                doc_id,
                source_file,
                modality,
                layer_name,
                title,
                content,
                metadata_json,
                media_paths_json,
                geom_wkt,
                exact_score,
                vec_score,
                bm25_score,
                rrf_score,
            ) = row
            results.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file,
                    "modality": modality,
                    "layer_name": layer_name,
                    "title": title,
                    "content": content,
                    "metadata": _sanitize_json_tree(json.loads(metadata_json)),
                    "media_paths": json.loads(media_paths_json),
                    "geom_wkt": geom_wkt,
                    "exact_score": round(float(exact_score), 4) if exact_score is not None else 0.0,
                    "vec_score": round(float(vec_score), 4) if vec_score is not None else 0.0,
                    "bm25_score": round(float(bm25_score), 4) if bm25_score is not None else 0.0,
                    "rrf_score": round(float(rrf_score), 5),
                }
            )
        return results

    def close(self) -> None:
        self.con.close()
