"""Agentic tools of GeoAgentic-RAG: Hybrid Search, Geoprocessing, and VLM."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from typing import Any

import geopandas as gpd
import matplotlib
from google.genai import types
from pyproj import Transformer
from shapely import wkt as shapely_wkt

from .config import GeoAgenticConfig
from .duckdb_store import DuckDBGeoStore
from .gemini_client import GeminiClient
from .ingestion import VectorIngestor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

WKT_PREFIXES = (
    "POINT",
    "LINESTRING",
    "POLYGON",
    "MULTIPOINT",
    "MULTILINESTRING",
    "MULTIPOLYGON",
    "GEOMETRYCOLLECTION",
    "SRID=",
)

_SQL_SPATIAL_FN_RE = re.compile(r"\bST_[A-Za-z_]+\b", re.IGNORECASE)


def _norm_key(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return nfkd.encode("ascii", "ignore").decode("ascii").lower().strip()


class GeoAgentToolkit:
    """Set of tools executable by the agent (Retrieval, Spatial Analysis, Vision)."""

    def __init__(
        self,
        config: GeoAgenticConfig,
        gemini_client: GeminiClient,
        store: DuckDBGeoStore,
        vector_ingestor: VectorIngestor,
    ) -> None:
        self.config = config
        self.gemini = gemini_client
        self.store = store
        self.vector_ingestor = vector_ingestor
        self._to_metric = Transformer.from_crs(config.target_crs, config.metric_crs, always_xy=True).transform
        self._to_wgs84 = Transformer.from_crs(config.metric_crs, config.target_crs, always_xy=True).transform

    # ------------------------------------------------------------------
    # TOOL 1: Busca Híbrida Espacial-Textual-Vetorial no DuckDB
    # ------------------------------------------------------------------
    def hybrid_spatial_search(
        self,
        query_text: str = "",
        top_k: int = 5,
        modality_filter: str | None = None,
        layer_filter: str | None = None,
        exact_terms: list[str] | None = None,
        center_lon: float | None = None,
        center_lat: float | None = None,
        radius_meters: float | None = None,
        aoi_wkt: str | None = None,
        spatial_predicate: str = "intersects",
    ) -> dict[str, Any]:
        """Performs 3-way hybrid search in DuckDB and returns a compact payload to the LLM."""
        effective_query = str(query_text or "").strip()
        has_spatial_or_layer = bool(
            (aoi_wkt and str(aoi_wkt).strip())
            or (center_lon is not None and center_lat is not None)
            or (layer_filter and str(layer_filter).strip())
            or exact_terms
        )
        if not effective_query:
            if not has_spatial_or_layer:
                return {
                    "status": "error",
                    "message": (
                        "Provide 'query_text' or at least one spatial/layer filter "
                        "('aoi_wkt', 'center_lon'/'center_lat', 'layer_filter', or 'exact_terms')."
                    ),
                }
            effective_query = (
                str(layer_filter).strip()
                if (layer_filter and str(layer_filter).strip())
                else "setores feições geoespaciais"
            )

        effective_top_k = max(int(top_k), 15) if (aoi_wkt and int(top_k) == 5) else int(top_k)

        query_vec = self.gemini.embed_texts_batched([effective_query], task_type="RETRIEVAL_QUERY")[0]
        raw_hits = self.store.hybrid_search(
            query_text=effective_query,
            query_embedding=query_vec,
            top_k=effective_top_k,
            modality_filter=modality_filter or None,
            layer_filter=layer_filter or None,
            exact_terms=exact_terms or None,
            center_lon=center_lon,
            center_lat=center_lat,
            radius_meters=radius_meters,
            aoi_wkt=aoi_wkt or None,
            spatial_predicate=spatial_predicate,
        )

        # Compacta hits para o LLM removendo geom_wkt extenso e preservando metadados e scores
        compact_hits: list[dict[str, Any]] = []
        for hit in raw_hits:
            meta = hit.get("metadata") or {}
            content_str = str(hit.get("content") or "")
            if len(content_str) > 1800:
                content_str = content_str[:1800] + "..."
            compact_hits.append(
                {
                    "doc_id": hit["doc_id"],
                    "source_file": hit["source_file"],
                    "modality": hit["modality"],
                    "layer_name": hit["layer_name"],
                    "title": hit["title"],
                    "content": content_str,
                    "metadata": meta,
                    "media_paths": hit.get("media_paths") or [],
                    "bbox_wgs84": meta.get("bbox_wgs84"),
                    "has_geometry": bool(hit.get("geom_wkt")),
                    "exact_score": hit.get("exact_score", 0.0),
                    "vec_score": hit.get("vec_score", 0.0),
                    "bm25_score": hit.get("bm25_score", 0.0),
                    "rrf_score": hit.get("rrf_score", 0.0),
                }
            )

        return {
            "status": "success",
            "num_hits": len(compact_hits),
            "catalog_overview": self.store.get_catalog_summary(),
            "results": compact_hits,
        }

    # ------------------------------------------------------------------
    # TOOL 2: Geoprocessamento Dinâmico Local (GeoPandas / Shapely)
    # ------------------------------------------------------------------
    def _list_spatial_layers(self) -> list[str]:
        rows = self.store.con.execute(
            "SELECT DISTINCT layer_name FROM geo_documents WHERE geom IS NOT NULL AND layer_name IS NOT NULL;"
        ).fetchall()
        return [r[0] for r in rows if r[0]]

    def _load_layer_gdf_from_duckdb(self, layer_or_source: str) -> gpd.GeoDataFrame | None:
        rows = self.store.con.execute(
            """
            SELECT doc_id, layer_name, title, metadata_json, ST_AsText(geom) AS wkt
            FROM geo_documents
            WHERE geom IS NOT NULL
              AND (
                  LOWER(TRIM(layer_name)) = LOWER(TRIM(?))
                  OR LOWER(TRIM(source_file)) = LOWER(TRIM(?))
              );
            """,
            [layer_or_source, layer_or_source],
        ).fetchall()

        if not rows:
            return None

        counts_by_layer: dict[str, int] = {}
        for _, lyr, _, _, _ in rows:
            if lyr:
                counts_by_layer[lyr] = counts_by_layer.get(lyr, 0) + 1
        if len(counts_by_layer) > 1:
            primary_layer = max(counts_by_layer, key=lambda k: counts_by_layer[k])
            rows = [r for r in rows if r[1] == primary_layer]

        records: list[dict[str, Any]] = []
        geoms: list[Any] = []
        for doc_id, lyr, title, meta_json, wkt_str in rows:
            if not wkt_str:
                continue
            geoms.append(shapely_wkt.loads(wkt_str))
            row_dict: dict[str, Any] = {"doc_id": doc_id, "layer_name": lyr, "title": title}
            if meta_json:
                try:
                    meta = json.loads(meta_json)
                    if isinstance(meta.get("attributes"), dict):
                        row_dict.update(meta["attributes"])
                except Exception:
                    pass
            records.append(row_dict)

        if not geoms:
            return None

        gdf = gpd.GeoDataFrame(records, geometry=geoms, crs="EPSG:4326")
        if self.vector_ingestor is not None:
            self.vector_ingestor.loaded_layers[rows[0][1]] = gdf
        return gdf

    def _resolve_layer_or_wkt(self, layer_or_wkt: str) -> gpd.GeoDataFrame:
        clean = str(layer_or_wkt or "").strip()
        if not clean:
            raise ValueError("Layer name or WKT geometry is empty.")

        upper_clean = clean.upper()
        if upper_clean.startswith(WKT_PREFIXES):
            geom = shapely_wkt.loads(clean)
            return gpd.GeoDataFrame([{"geometry": geom}], geometry="geometry", crs="EPSG:4326")

        candidate = clean.split(":")[-1].strip() if ":" in clean else clean
        norm_candidate = _norm_key(candidate)

        loaded = getattr(self.vector_ingestor, "loaded_layers", {}) or {}
        for k, gdf in loaded.items():
            if _norm_key(k) == norm_candidate:
                return gdf

        db_gdf = self._load_layer_gdf_from_duckdb(candidate)
        if db_gdf is not None:
            return db_gdf

        available_layers = self._list_spatial_layers()
        for lyr in available_layers:
            if _norm_key(lyr) == norm_candidate:
                db_gdf = self._load_layer_gdf_from_duckdb(lyr)
                if db_gdf is not None:
                    return db_gdf

        raise ValueError(
            f"Layer '{clean}' not found in the spatial catalog. "
            f"Available layers: {available_layers}"
        )

    def geoprocess_spatial_data(
        self,
        operation: str,
        layer_a: str,
        layer_b: str | None = None,
        distance_meters: float | None = None,
        filter_expr: str | None = None,
        group_by: str | None = None,
        aoi_wkt: str | None = None,
        spatial_predicate: str = "intersects",
        render_map: bool = False,
    ) -> dict[str, Any]:
        """Performs local GIS operations in Python (GeoPandas/Shapely) on catalog layers or WKT."""
        op = operation.lower().strip()
        try:
            gdf_a = self._resolve_layer_or_wkt(layer_a)

            if filter_expr:
                if _SQL_SPATIAL_FN_RE.search(filter_expr):
                    return {
                        "status": "error",
                        "message": (
                            "Invalid 'filter_expr': SQL spatial functions like ST_Contains/ST_Intersects "
                            "are not supported in Pandas expressions. Pass tabular column filters only "
                            "(e.g., \"Grau_Risco == 'R4'\") and use the 'aoi_wkt' parameter for geometric filtering."
                        ),
                        "available_layers": self._list_spatial_layers(),
                    }
                gdf_a = gdf_a.query(filter_expr)

            if aoi_wkt and str(aoi_wkt).strip():
                aoi_geom = shapely_wkt.loads(str(aoi_wkt).strip())
                pred = str(spatial_predicate or "intersects").lower().strip()
                mask = gdf_a.geometry.within(aoi_geom) if pred == "within" else gdf_a.geometry.intersects(aoi_geom)
                gdf_a = gdf_a[mask]

            if gdf_a.empty:
                return {"status": "error", "message": f"Layer/geometry '{layer_a}' empty after filtering."}

            gdf_a_metric = gdf_a.to_crs(self.config.metric_crs)
            result_gdf_metric = gdf_a_metric.copy()
            metrics: dict[str, Any] = {"operation": op, "input_features_a": len(gdf_a)}

            if op == "buffer":
                dist = float(distance_meters) if distance_meters is not None else 500.0
                result_gdf_metric["geometry"] = gdf_a_metric.geometry.buffer(dist)
                dissolved = result_gdf_metric.union_all()
                metrics["buffer_distance_m"] = dist
                metrics["total_buffered_area_m2"] = round(float(dissolved.area), 2)
                metrics["total_buffered_area_km2"] = round(float(dissolved.area) / 1e6, 4)

            elif op in {"buffer_intersection", "intersection", "difference", "distance"}:
                if not layer_b:
                    return {"status": "error", "message": f"Operation '{op}' requires the parameter 'layer_b'."}
                gdf_b = self._resolve_layer_or_wkt(layer_b)
                gdf_b_metric = gdf_b.to_crs(self.config.metric_crs)
                metrics["input_features_b"] = len(gdf_b)

                if op == "buffer_intersection" or (
                    op in {"intersection", "difference"} and distance_meters is not None and float(distance_meters) > 0
                ):
                    dist = float(distance_meters) if distance_meters is not None else 500.0
                    gdf_a_metric = gdf_a_metric.copy()
                    gdf_a_metric["geometry"] = gdf_a_metric.geometry.buffer(dist)
                    gdf_a_metric = gpd.GeoDataFrame(
                        {"geometry": [gdf_a_metric.union_all()]},
                        crs=self.config.metric_crs,
                    )
                    metrics["applied_buffer_m"] = dist

                if op in {"intersection", "buffer_intersection"}:
                    result_gdf_metric = gpd.overlay(
                        gdf_a_metric, gdf_b_metric, how="intersection", keep_geom_type=False
                    )
                    area_m2 = float(result_gdf_metric.geometry.area.sum()) if not result_gdf_metric.empty else 0.0
                    metrics["intersected_features"] = len(result_gdf_metric)
                    metrics["intersection_area_m2"] = round(area_m2, 2)
                    metrics["intersection_area_km2"] = round(area_m2 / 1e6, 4)

                    non_geom_b = [c for c in result_gdf_metric.columns if c != "geometry"]
                    if non_geom_b and not result_gdf_metric.empty:
                        breakdown = []
                        for _, r in result_gdf_metric.head(20).iterrows():
                            row_info = {k: str(r[k]) for k in non_geom_b[:4]}
                            row_info["area_km2"] = round(float(r.geometry.area) / 1e6, 4)
                            breakdown.append(row_info)
                        metrics["intersection_breakdown"] = breakdown

                elif op == "difference":
                    result_gdf_metric = gpd.overlay(
                        gdf_a_metric, gdf_b_metric, how="difference", keep_geom_type=False
                    )
                    area_m2 = float(result_gdf_metric.geometry.area.sum()) if not result_gdf_metric.empty else 0.0
                    metrics["remaining_features"] = len(result_gdf_metric)
                    metrics["remaining_area_m2"] = round(area_m2, 2)
                    metrics["remaining_area_km2"] = round(area_m2 / 1e6, 4)

                elif op == "distance":
                    union_b = gdf_b_metric.union_all()
                    dists = gdf_a_metric.geometry.distance(union_b)
                    metrics["min_distance_m"] = round(float(dists.min()), 2)
                    metrics["mean_distance_m"] = round(float(dists.mean()), 2)
                    metrics["max_distance_m"] = round(float(dists.max()), 2)

            elif op == "summary":
                area_m2 = float(gdf_a_metric.geometry.area.sum())
                metrics["total_area_m2"] = round(area_m2, 2)
                metrics["total_area_km2"] = round(area_m2 / 1e6, 4)
                non_geom_cols = [c for c in gdf_a.columns if c not in {"geometry", "doc_id", "layer_name", "title"}]
                target_cols = [group_by] if (group_by and group_by in non_geom_cols) else non_geom_cols
                distributions: dict[str, dict[str, int]] = {}
                for col in target_cols:
                    series = gdf_a[col].dropna().astype(str).str.strip()
                    series = series[(series != "") & (series.str.lower() != "none") & (series.str.lower() != "nan")]
                    if 1 <= series.nunique() <= 30:
                        distributions[col] = {str(k): int(v) for k, v in series.value_counts().to_dict().items()}
                if distributions:
                    metrics["attribute_distributions"] = distributions
                metrics["sample_attributes"] = gdf_a[non_geom_cols].head(3).to_dict(orient="records")
            else:
                return {
                    "status": "error",
                    "message": (
                        f"Operation '{op}' not supported. Use: buffer, buffer_intersection, "
                        "intersection, difference, distance, summary."
                    ),
                }

            result_wgs84 = result_gdf_metric.to_crs(self.config.target_crs)
            result_bbox = None
            if not result_wgs84.empty:
                b = result_wgs84.total_bounds
                result_bbox = [round(float(x), 5) for x in b]

            map_artifact_path: str | None = None
            if render_map and not result_wgs84.empty:
                map_artifact_path = str(self.config.extracted_media_dir / f"geoproc_{op}_result.png")
                fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
                if layer_b:
                    try:
                        self._resolve_layer_or_wkt(layer_b).plot(
                            ax=ax, color="#f0f0f0", edgecolor="#636363", alpha=0.5, label=f"Camada B ({layer_b})"
                        )
                    except Exception:
                        pass
                gdf_a.plot(ax=ax, color="#3182bd", edgecolor="#08519c", alpha=0.7, label=f"Layer A ({layer_a})")
                result_wgs84.plot(ax=ax, color="#31a354", edgecolor="#006d2c", alpha=0.75, label=f"Resultado ({op})")
                ax.set_title(f"Geoprocessing: {op.upper()} (WGS84)")
                ax.set_xlabel("Longitude (°)")
                ax.set_ylabel("Latitude (°)")
                plt.tight_layout()
                fig.savefig(map_artifact_path)
                plt.close(fig)

            return {
                "status": "success",
                "metrics": metrics,
                "result_bbox_wgs84": result_bbox,
                "generated_map_path": map_artifact_path,
                "available_layers": self._list_spatial_layers(),
            }
        except Exception as exc:
            logger.exception("Geoprocessing error '%s': %s", op, exc)
            return {
                "status": "error",
                "message": f"Spatial operation failed '{op}': {exc}",
                "available_layers": self._list_spatial_layers(),
            }

    # ------------------------------------------------------------------
    # TOOL 3: Inspeção Visual Multimodal (VLM Tool)
    # ------------------------------------------------------------------
    def inspect_visual_media(self, image_path: str, visual_question: str) -> dict[str, Any]:
        """Opens a figure extracted from a PDF, field photo, GeoTIFF thumbnail, or generated map and interprets it via VLM."""
        prompt = (
            "Você é o Vision Sense Agent do framework GeoAgentic-RAG. "
            "Analise tecnicamente esta fotografia de campo, figura cartográfica, gráfico ou raster. "
            "Descreva evidências físicas e padrões espaciais (ex: ocupação urbana, inclinação de encostas, "
            "drenagem, valores de legenda, cores e feições visíveis) respondendo objetivamente à pergunta:\n"
            f"{visual_question}"
        )
        analysis = self.gemini.analyze_visual_artifact(image_path=image_path, prompt=prompt)
        return {
            "status": "success",
            "image_path": image_path,
            "visual_interpretation": analysis,
        }

    # ------------------------------------------------------------------
    # Declarações de Ferramentas para Google Gemini Function Calling
    # ------------------------------------------------------------------
    def get_gemini_tools(self) -> list[types.Tool]:
        fn_search = types.FunctionDeclaration(
            name="hybrid_spatial_search",
            description=(
                "Busca híbrida de 3 vias no DuckDB (vetorial HNSW + lexical BM25 + casamento exato de "
                "identificadores/códigos) com filtros estruturados por modalidade, camada e geometria WGS84. "
                "Retorna 'catalog_overview' (camadas, arquivos, envoltórias e colunas) e os registros com 'media_paths'."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query_text": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Consulta semântica e palavras-chave. Opcional se 'aoi_wkt', 'layer_filter' "
                            "ou coordenadas radiais forem fornecidos."
                        ),
                    ),
                    "top_k": types.Schema(
                        type=types.Type.INTEGER,
                        description="Número máximo de resultados (padrão: 5; automático 15 quando 'aoi_wkt' é usado).",
                    ),
                    "modality_filter": types.Schema(
                        type=types.Type.STRING,
                        description="Opcional: 'pdf_text', 'pdf_table', 'vector_feature' ou 'raster_layer'.",
                    ),
                    "layer_filter": types.Schema(
                        type=types.Type.STRING,
                        description="Opcional: nome exato da camada ('layer_name') ou arquivo ('source_file') do catalog_overview.",
                    ),
                    "exact_terms": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Lista opcional de identificadores, códigos ou números exatos (ex: ['10', 'P1_S10']).",
                    ),
                    "center_lon": types.Schema(
                        type=types.Type.NUMBER,
                        description="Longitude WGS84 (EPSG:4326) do ponto central para filtro radial.",
                    ),
                    "center_lat": types.Schema(
                        type=types.Type.NUMBER,
                        description="Latitude WGS84 (EPSG:4326) do ponto central para filtro radial.",
                    ),
                    "radius_meters": types.Schema(
                        type=types.Type.NUMBER,
                        description="Raio de busca em metros a partir de (center_lon, center_lat).",
                    ),
                    "aoi_wkt": types.Schema(
                        type=types.Type.STRING,
                        description="Geometria WKT em WGS84 (ex: 'POLYGON((...))') para filtro topológico.",
                    ),
                    "spatial_predicate": types.Schema(
                        type=types.Type.STRING,
                        description="Predicado topológico quando 'aoi_wkt' é fornecido: 'intersects' ou 'within'.",
                    ),
                },
                required=[],
            ),
        )

        fn_geoproc = types.FunctionDeclaration(
            name="geoprocess_spatial_data",
            description=(
                "Executa geoprocessamento dinâmico local em Python (GeoPandas/Shapely) sobre camadas "
                "vetoriais existentes no 'catalog_overview' ou geometrias WKT WGS84, calculando "
                "contagens, distribuições de atributos ('summary'), áreas em m²/km² e distâncias em metros."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "operation": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Operação espacial: 'buffer', 'buffer_intersection', 'intersection', "
                            "'difference', 'distance' ou 'summary'."
                        ),
                    ),
                    "layer_a": types.Schema(
                        type=types.Type.STRING,
                        description="Nome exato da camada vetorial existente no catalog_overview ou string WKT WGS84.",
                    ),
                    "layer_b": types.Schema(
                        type=types.Type.STRING,
                        description="Segunda camada vetorial existente ou WKT WGS84.",
                    ),
                    "distance_meters": types.Schema(
                        type=types.Type.NUMBER,
                        description="Distância do buffer em metros.",
                    ),
                    "filter_expr": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Expressão de filtro tabular Pandas opcional sobre colunas de attribute_keys "
                            "(ex: \"Risco == 'R4'\"). NUNCA use funções SQL ST_* aqui; use 'aoi_wkt'."
                        ),
                    ),
                    "group_by": types.Schema(
                        type=types.Type.STRING,
                        description="Nome opcional de coluna para agrupar contagens em 'summary'.",
                    ),
                    "aoi_wkt": types.Schema(
                        type=types.Type.STRING,
                        description="Geometria WKT WGS84 opcional para recortar 'layer_a' espacialmente antes da operação.",
                    ),
                    "spatial_predicate": types.Schema(
                        type=types.Type.STRING,
                        description="Predicado espacial para 'aoi_wkt': 'intersects' (padrão) ou 'within'.",
                    ),
                    "render_map": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Se true, salva um mapa PNG do resultado em data/extracted_media/ (padrão: false).",
                    ),
                },
                required=["operation", "layer_a"],
            ),
        )

        fn_vision = types.FunctionDeclaration(
            name="inspect_visual_media",
            description=(
                "Vision Sense Agent: abre uma fotografia de campo, imagem PNG/JPG extraída de PDF, "
                "miniatura de GeoTIFF ou mapa gerado e usa o Gemini multimodal para analisar evidências visuais."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "image_path": types.Schema(
                        type=types.Type.STRING,
                        description="Caminho local do arquivo de imagem (retornado em 'media_paths' ou 'generated_map_path').",
                    ),
                    "visual_question": types.Schema(
                        type=types.Type.STRING,
                        description="Pergunta específica sobre padrões espaciais, terreno, legendas ou feições na imagem.",
                    ),
                },
                required=["image_path", "visual_question"],
            ),
        )

        return [types.Tool(function_declarations=[fn_search, fn_geoproc, fn_vision])]

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "hybrid_spatial_search":
            return self.hybrid_spatial_search(**args)
        if tool_name == "geoprocess_spatial_data":
            return self.geoprocess_spatial_data(**args)
        if tool_name == "inspect_visual_media":
            return self.inspect_visual_media(**args)
        return {"status": "error", "message": f"Ferramenta desconhecida: '{tool_name}'."}
