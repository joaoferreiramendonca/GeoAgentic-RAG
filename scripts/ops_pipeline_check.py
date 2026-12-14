from pathlib import Path
import time
import duckdb

from src.ops.config import GeoAgenticSettings
from src.ops.gemini_client import ResilientGeminiClient
from src.ops.idempotency import IngestionIdempotencyManager
from src.ops.schemas import GeoAgentResponse, SpatialQueryParams, WGS84Point
from src.ops.telemetry import record_spatial_query, record_tool_invocation, trace_agent_run

settings = GeoAgenticSettings()
gemini = ResilientGeminiClient(settings)
con = duckdb.connect(str(settings.duckdb_path))
idempotency = IngestionIdempotencyManager(con)


# 1. Na ingestão existente: evite gerar embeddings para arquivos já processados
def ingest_file_safely(file_path: Path, modality: str, core_ingest_fn) -> int:
    if idempotency.is_already_ingested(file_path):
        return 0  # Pula sem gastar cota do Gemini
    records_inserted = core_ingest_fn(file_path)  # Sua função original
    idempotency.mark_ingested(file_path, modality=modality, records_count=records_inserted)
    return records_inserted


# 2. Nas ferramentas DuckDB do LangGraph: valide parâmetros e registre telemetria
def hybrid_search_tool(lon: float, lat: float, layer: str | None = None) -> list[dict]:
    t0 = time.perf_counter()
    params = SpatialQueryParams(
        predicate="ST_Intersects",
        point=WGS84Point(longitude=lon, latitude=lat),
        layer_filter=layer,
    )
    where_sql, sql_args = params.build_where_clause()
    query = f"SELECT doc_id, content FROM geo_documents WHERE {where_sql} LIMIT ?;"
    record_spatial_query(query)
    rows = con.execute(query, [*sql_args, params.top_k]).fetchall()
    record_tool_invocation("hybrid_spatial_search", (time.perf_counter() - t0) * 1000.0)
    return [{"doc_id": r[0], "content": r[1]} for r in rows]


# 3. No ponto de entrada do agente LangGraph: grave logs estruturados em logs/traces.jsonl
@trace_agent_run(log_path=settings.traces_log_path)
def ask_geo_agent(question: str, langgraph_app) -> GeoAgentResponse:
    state = langgraph_app.invoke({"question": question})
    return GeoAgentResponse(answer=state["answer"], citations=state.get("citations", []))
