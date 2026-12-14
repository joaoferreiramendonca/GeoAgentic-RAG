"""WebGIS Interface (Leaflet + Flask + Waitress) oriented to the DuckDB catalog, with /health and export."""

from __future__ import annotations

import csv
import gc
import io
import json
import logging
import os
import re
import shutil
import socket
import statistics
import subprocess
import threading
import time
import traceback
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Literal, Optional, Tuple

import markdown as md_lib
from flask import Flask, Response, abort, jsonify, render_template_string, request, send_from_directory, session
from markupsafe import Markup
from waitress import create_server

from main import bootstrap_sample_geospatial_dataset
from src.agent import GeoAgenticRAG
from src.config import GeoAgenticConfig, resolve_google_api_key
from src.duckdb_store import DuckDBGeoStore
from src.gemini_client import GeminiClient
from src.ingestion import MultimodalIngestionPipeline
from src.ops.idempotency import IngestionIdempotencyManager
from src.ops.telemetry import trace_execution
from src.tools import GeoAgentToolkit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("GeoAgenticWebGIS")

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def _normalize_ascii(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return nfkd.encode("ascii", "ignore").decode("ascii").lower().strip()


GOOGLE_API_KEY = resolve_google_api_key()
if not GOOGLE_API_KEY:
    raise EnvironmentError(
        "Set GOOGLE_API_KEY or GEMINI_API_KEY in the environment variables or Colab Secrets before starting."
    )

# ---------------------------------------------------------------------------
# 1. Inicialização Singleton do DuckDB e Agente
# ---------------------------------------------------------------------------
RAG_LOCK = threading.Lock()
config = GeoAgenticConfig(google_api_key=GOOGLE_API_KEY)
config.ensure_directories()
config.validate()

bootstrap_sample_geospatial_dataset(config.raw_data_dir)

gemini_client = GeminiClient(config)
geo_store = DuckDBGeoStore(db_path=config.duckdb_path, embedding_dim=config.embedding_dim)
ingestion_pipeline = MultimodalIngestionPipeline(config=config, gemini_client=gemini_client, store=geo_store)

idempotency_mgr = IngestionIdempotencyManager(geo_store.con)
existing_docs = geo_store.con.execute("SELECT COUNT(*) FROM geo_documents;").fetchone()[0]
if existing_docs == 0:
    print("📥 Empty DuckDB database. Starting curation and multimodal ingestion of 'data/'...", flush=True)
    ingestion_pipeline.ingest_directory(include_field_forms=False, include_index_map=False)
    total_ingested = ingestion_pipeline.ingest_additional_pdfs(
        [Path("data")], include_field_forms=False, include_index_map=False
    )
    for asset in sorted(
        list(config.raw_data_dir.rglob("*.shp"))
        + list(config.raw_data_dir.rglob("*.gpkg"))
        + list(Path("data").rglob("*.pdf"))
    ):
        if not idempotency_mgr.is_already_ingested(asset):
            mod = "vector" if asset.suffix.lower() in {".shp", ".gpkg"} else "pdf"
            idempotency_mgr.mark_ingested(asset, modality=mod, records_count=total_ingested)
    print(f"✅ Ingestion completed: {total_ingested} records | {idempotency_mgr.summary()}", flush=True)
else:
    before_pdf_count = geo_store.con.execute(
        "SELECT COUNT(*) FROM geo_documents WHERE modality LIKE 'pdf_%';"
    ).fetchone()[0]
    total_after_pdfs = ingestion_pipeline.ingest_additional_pdfs(
        [Path("data")], include_field_forms=False, include_index_map=False
    )
    after_pdf_count = geo_store.con.execute(
        "SELECT COUNT(*) FROM geo_documents WHERE modality LIKE 'pdf_%';"
    ).fetchone()[0]
    if after_pdf_count > before_pdf_count:
        print(
            f"📄 New PDF chunks/tables indexed: +{after_pdf_count - before_pdf_count} records.",
            flush=True,
        )

    geo_store.rebuild_indexes()
    synced = 0
    for asset in sorted(
        list(config.raw_data_dir.rglob("*.shp"))
        + list(config.raw_data_dir.rglob("*.gpkg"))
        + list(Path("data").rglob("*.pdf"))
    ):
        if not idempotency_mgr.is_already_ingested(asset):
            mod = "vector" if asset.suffix.lower() in {".shp", ".gpkg"} else "pdf"
            idempotency_mgr.mark_ingested(asset, modality=mod, records_count=total_after_pdfs)
            synced += 1
    print(
        f"♻️ DuckDB database ready ({total_after_pdfs} records, {after_pdf_count} PDF chunks/tables | "
        f"SHA-256: {idempotency_mgr.summary()['unique_files']} files, {synced} new hashes).",
        flush=True,
    )

toolkit = GeoAgentToolkit(
    config=config,
    gemini_client=gemini_client,
    store=geo_store,
    vector_ingestor=ingestion_pipeline.vector_ingestor,
)
geo_agent = GeoAgenticRAG(config=config, gemini_client=gemini_client, toolkit=toolkit)


def _to_web_media_url(local_path: str) -> str:
    try:
        p = Path(local_path).resolve()
        data_root = Path("data").resolve()
        rel = p.relative_to(data_root)
        return f"media/{rel.as_posix()}"
    except Exception:
        return ""


def _extract_valid_wgs84_bounds(coords: Any, acc: list[float]) -> bool:
    if not isinstance(coords, (list, tuple)) or not coords:
        return False
    if isinstance(coords[0], (int, float)) and len(coords) >= 2:
        lon, lat = float(coords[0]), float(coords[1])
        if -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0 and not (lon == 0.0 and lat == 0.0):
            acc[0] = min(acc[0], lon)
            acc[1] = min(acc[1], lat)
            acc[2] = max(acc[2], lon)
            acc[3] = max(acc[3], lat)
            return True
        return False
    any_valid = False
    for item in coords:
        if _extract_valid_wgs84_bounds(item, acc):
            any_valid = True
    return any_valid


def _bboxes_intersect(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    margin: float = 0.02,
) -> bool:
    return not (
        a[2] < (b[0] - margin)
        or a[0] > (b[2] + margin)
        or a[3] < (b[1] - margin)
        or a[1] > (b[3] + margin)
    )


def _bbox_area(b: Tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def build_webgis_layers_from_duckdb(
    store: DuckDBGeoStore,
) -> Tuple[dict[str, Any], Optional[Tuple[float, float, float, float]], dict[str, dict[str, Any]]]:
    """Builds GeoJSON layers and separates macro reference layers by geometric area ratio."""
    rows = store.con.execute(
        """
        SELECT
            doc_id, source_file, modality, layer_name, title,
            metadata_json, media_paths_json, ST_AsGeoJSON(geom) AS geojson_str
        FROM geo_documents
        WHERE geom IS NOT NULL
          AND modality IN ('vector_feature', 'raster_layer');
        """
    ).fetchall()

    parsed_records: list[dict[str, Any]] = []
    layer_bounds_acc: dict[str, list[float]] = {}

    for doc_id, source_file, modality, layer_name, title, meta_json, media_json, geojson_str in rows:
        if not geojson_str:
            continue
        geom_obj = json.loads(geojson_str)
        feat_acc = [180.0, 90.0, -180.0, -90.0]
        if not _extract_valid_wgs84_bounds(geom_obj.get("coordinates"), feat_acc):
            continue

        lyr_acc = layer_bounds_acc.setdefault(layer_name, [180.0, 90.0, -180.0, -90.0])
        lyr_acc[0] = min(lyr_acc[0], feat_acc[0])
        lyr_acc[1] = min(lyr_acc[1], feat_acc[1])
        lyr_acc[2] = max(lyr_acc[2], feat_acc[2])
        lyr_acc[3] = max(lyr_acc[3], feat_acc[3])

        parsed_records.append(
            {
                "doc_id": doc_id,
                "source_file": source_file,
                "modality": modality,
                "layer_name": layer_name,
                "meta_json": meta_json,
                "media_json": media_json,
                "geom_obj": geom_obj,
                "feat_bbox": (feat_acc[0], feat_acc[1], feat_acc[2], feat_acc[3]),
            }
        )

    layer_areas = {
        lyr: _bbox_area((b[0], b[1], b[2], b[3]))
        for lyr, b in layer_bounds_acc.items()
        if b[0] <= b[2] and b[1] <= b[3]
    }
    positive_areas = [a for a in layer_areas.values() if a > 0.0]
    median_area = statistics.median(positive_areas) if positive_areas else 0.0
    broad_layers = {
        lyr for lyr, area in layer_areas.items() if median_area > 0.0 and area > (15.0 * median_area)
    }

    local_core_acc = [180.0, 90.0, -180.0, -90.0]
    has_local_core = False
    for lyr, b in layer_bounds_acc.items():
        if lyr in broad_layers or not (b[0] <= b[2] and b[1] <= b[3]):
            continue
        has_local_core = True
        local_core_acc[0] = min(local_core_acc[0], b[0])
        local_core_acc[1] = min(local_core_acc[1], b[1])
        local_core_acc[2] = max(local_core_acc[2], b[2])
        local_core_acc[3] = max(local_core_acc[3], b[3])

    global_bbox: Optional[Tuple[float, float, float, float]] = None
    if has_local_core and local_core_acc[0] <= local_core_acc[2] and local_core_acc[1] <= local_core_acc[3]:
        global_bbox = (local_core_acc[0], local_core_acc[1], local_core_acc[2], local_core_acc[3])

    layers: dict[str, dict[str, Any]] = {}
    features_by_id: dict[str, dict[str, Any]] = {}

    for rec in parsed_records:
        is_broad_ref = rec["layer_name"] in broad_layers
        if is_broad_ref:
            if global_bbox is None or not _bboxes_intersect(rec["feat_bbox"], global_bbox, margin=0.01):
                continue

        doc_id = rec["doc_id"]
        layer_name = rec["layer_name"]
        source_file = rec["source_file"]
        modality = rec["modality"]
        geom_obj = rec["geom_obj"]
        feat_bbox = rec["feat_bbox"]

        meta = json.loads(rec["meta_json"]) if rec["meta_json"] else {}
        media_list = json.loads(rec["media_json"]) if rec["media_json"] else []
        photo_urls = [u for u in (_to_web_media_url(m) for m in media_list) if u]
        display_layer = f"Raster: {layer_name}" if modality == "raster_layer" else layer_name

        props: dict[str, Any] = {
            "doc_id": doc_id,
            "layer_name": layer_name,
            "arquivo": source_file,
            "photo_urls": photo_urls,
        }
        if isinstance(meta.get("attributes"), dict):
            props.update(meta["attributes"])

        feature_obj = {
            "type": "Feature",
            "geometry": geom_obj,
            "properties": props,
            "_bbox": list(feat_bbox),
            "_is_broad_ref": is_broad_ref,
        }
        fc = layers.setdefault(
            display_layer,
            {
                "type": "FeatureCollection",
                "default_visible": not is_broad_ref,
                "features": [],
            },
        )
        fc["features"].append({"type": "Feature", "geometry": geom_obj, "properties": props})
        features_by_id[doc_id] = feature_obj

    logger.info(
        "WebGIS initialized | Layers: %s | Macro context layers: %s | BBox: %s",
        list(layers.keys()),
        sorted(broad_layers),
        global_bbox,
    )
    return layers, global_bbox, features_by_id


WEB_MAP_LAYERS, GLOBAL_STUDY_BBOX, FEATURES_BY_ID = build_webgis_layers_from_duckdb(geo_store)
CACHED_LAYERS_PAYLOAD = {
    "layers": WEB_MAP_LAYERS,
    "global_bbox": list(GLOBAL_STUDY_BBOX) if GLOBAL_STUDY_BBOX else None,
}

# ---------------------------------------------------------------------------
# 2. Flask App + Rotas JSON Assíncronas + /health + Exportação GeoJSON/CSV
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.urandom(24)

CHAT_SESSIONS: dict[str, list[dict[str, Any]]] = {}
SESSION_STATE: dict[str, dict[str, Any]] = {}


def get_session_id() -> str:
    req_sid = (request.values.get("sid") or "").strip()
    if req_sid:
        session["sid"] = req_sid
        return req_sid
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return session["sid"]


def get_messages() -> list[dict[str, Any]]:
    return CHAT_SESSIONS.setdefault(get_session_id(), [])


def get_state() -> dict[str, Any]:
    return SESSION_STATE.setdefault(
        get_session_id(),
        {
            "status": "idle",
            "started_at": None,
            "error": None,
            "highlighted_nodes": [],
            "active_bbox": None,
            "scope_notice": None,
            "zoom_mode": "study_area",
        },
    )


def render_markdown_html(value: str) -> str:
    return str(
        Markup(
            md_lib.markdown(
                str(value or ""),
                extensions=["extra", "sane_lists", "nl2br"],
            )
        )
    )


@app.route("/health")
def health():
    total_records = geo_store.con.execute("SELECT COUNT(*) FROM geo_documents;").fetchone()[0]
    return jsonify(
        {
            "status": "ok",
            "indexed_records": int(total_records),
            "layers": list(WEB_MAP_LAYERS.keys()),
            "global_bbox": list(GLOBAL_STUDY_BBOX) if GLOBAL_STUDY_BBOX else None,
        }
    )


@app.route("/media/<path:subpath>")
def serve_media(subpath: str):
    data_root = Path("data").resolve()
    target = (data_root / subpath).resolve()
    if data_root not in target.parents or not target.is_file():
        abort(404)
    return send_from_directory(str(target.parent), target.name)


@app.route("/api/layers")
def api_layers():
    return jsonify(CACHED_LAYERS_PAYLOAD)


def _group_turns_most_recent_first(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    i = 0
    n = len(msgs)
    while i < n:
        curr = msgs[i]
        if curr["role"] == "user":
            question_text = curr["content"]
            answer_html = None
            if i + 1 < n and msgs[i + 1]["role"] == "assistant":
                answer_html = render_markdown_html(msgs[i + 1]["content"])
                i += 2
            else:
                i += 1
            turns.append({"question": question_text, "answer_html": answer_html})
        else:
            turns.append({"question": None, "answer_html": render_markdown_html(curr["content"])})
            i += 1
    turns.reverse()
    return turns


def _serialize_session_payload(sid: str) -> dict[str, Any]:
    msgs = CHAT_SESSIONS.get(sid, [])
    st = SESSION_STATE.get(
        sid,
        {
            "status": "idle",
            "started_at": None,
            "error": None,
            "highlighted_nodes": [],
            "active_bbox": None,
            "scope_notice": None,
            "zoom_mode": "study_area",
        },
    )
    highlighted = st.get("highlighted_nodes", [])
    exportable_count = sum(1 for did in highlighted if did in FEATURES_BY_ID)
    return {
        "status": st["status"],
        "error": st.get("error"),
        "highlighted_nodes": highlighted,
        "exportable_count": exportable_count,
        "active_bbox": st.get("active_bbox"),
        "scope_notice": st.get("scope_notice"),
        "zoom_mode": st.get("zoom_mode", "study_area"),
        "turns": _group_turns_most_recent_first(msgs),
    }


@app.route("/api/status")
def api_status():
    return jsonify(_serialize_session_payload(get_session_id()))


@app.route("/api/clear", methods=["POST"])
def api_clear():
    sid = get_session_id()
    CHAT_SESSIONS[sid] = []
    SESSION_STATE[sid] = {
        "status": "idle",
        "started_at": None,
        "error": None,
        "highlighted_nodes": [],
        "active_bbox": None,
        "scope_notice": None,
        "zoom_mode": "study_area",
    }
    gc.collect()
    return jsonify(_serialize_session_payload(sid))


@app.route("/api/export/geojson")
def api_export_geojson():
    sid = get_session_id()
    highlighted = SESSION_STATE.get(sid, {}).get("highlighted_nodes", [])
    features = [
        {"type": "Feature", "geometry": FEATURES_BY_ID[did]["geometry"], "properties": FEATURES_BY_ID[did]["properties"]}
        for did in highlighted
        if did in FEATURES_BY_ID
    ]
    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    }
    return Response(
        json.dumps(fc, ensure_ascii=False, indent=2),
        mimetype="application/geo+json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="feicoes_filtradas_rag.geojson"'},
    )


@app.route("/api/export/csv")
def api_export_csv():
    sid = get_session_id()
    highlighted = SESSION_STATE.get(sid, {}).get("highlighted_nodes", [])

    rows_data: list[dict[str, Any]] = []
    all_keys: list[str] = ["doc_id", "layer_name", "arquivo", "lon_centroide", "lat_centroide", "geom_type"]
    seen_keys = set(all_keys)

    for did in highlighted:
        feat = FEATURES_BY_ID.get(did)
        if not feat:
            continue
        props = feat.get("properties", {})
        bbox = feat.get("_bbox", [None, None, None, None])
        lon_c = round((bbox[0] + bbox[2]) / 2.0, 6) if bbox[0] is not None else ""
        lat_c = round((bbox[1] + bbox[3]) / 2.0, 6) if bbox[1] is not None else ""

        row: dict[str, Any] = {
            "doc_id": did,
            "layer_name": props.get("layer_name", ""),
            "arquivo": props.get("arquivo", ""),
            "lon_centroide": lon_c,
            "lat_centroide": lat_c,
            "geom_type": feat.get("geometry", {}).get("type", ""),
        }
        for k, v in props.items():
            if k in {"doc_id", "layer_name", "arquivo", "photo_urls"}:
                continue
            if k not in seen_keys:
                seen_keys.add(k)
                all_keys.append(k)
            row[k] = "" if v is None else v
        rows_data.append(row)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=all_keys, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows_data)

    return Response(
        ("\ufeff" + buf.getvalue()).encode("utf-8"),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="feicoes_filtradas_rag.csv"'},
    )


def _parse_bbox_str(raw_bbox: str) -> Optional[Tuple[float, float, float, float]]:
    if not raw_bbox or not raw_bbox.strip():
        return None
    try:
        parts = [float(x.strip()) for x in raw_bbox.split(",")]
        return (parts[0], parts[1], parts[2], parts[3]) if len(parts) == 4 else None
    except ValueError:
        return None


def _bbox_to_wkt_polygon(bbox: Tuple[float, float, float, float]) -> str:
    xmin, ymin, xmax, ymax = bbox
    return f"POLYGON(({xmin} {ymin}, {xmax} {ymin}, {xmax} {ymax}, {xmin} {ymax}, {xmin} {ymin}))"


def _format_geo_response_md(result: dict[str, Any]) -> str:
    answer_text = str(result.get("answer") or "").strip() or "No response from the model."
    unique_sources: list[str] = result.get("unique_sources", [])
    source_pages: dict[str, list[int]] = result.get("source_pages", {})
    visuals: list[str] = result.get("inspected_media", [])
    tools_used: list[str] = result.get("tools_used", [])

    ordered_sources = [s for s in unique_sources if s.lower().endswith(".pdf")] + [
        s for s in unique_sources if not s.lower().endswith(".pdf")
    ]

    lines = [answer_text]
    if ordered_sources or visuals or tools_used:
        lines.extend(["", "---"])
    if ordered_sources:
        lines.append("**Geospatial and Documentary Sources Consulted:**  ")
        for idx, src in enumerate(ordered_sources, start=1):
            pages = sorted(source_pages.get(src, []))
            if pages:
                pages_label = ", ".join(str(p) for p in pages[:12])
                lines.append(f"[{idx}] `{src}` *(p. {pages_label})*  ")
            else:
                lines.append(f"[{idx}] `{src}`  ")
    if visuals:
        names = ", ".join(f"`{os.path.basename(v)}`" for v in visuals)
        lines.append(f"\n*Photos/Artifacts inspected (VLM):* {names}  ")
    if tools_used:
        lines.append(f"*Agentic pipeline executed:* `{' → '.join(tools_used)}`")

    return "\n".join(lines)


def _run_rag_worker(sid: str, user_input: str, raw_bbox: str = "") -> None:
    t0 = time.time()
    messages = CHAT_SESSIONS.setdefault(sid, [])
    state = SESSION_STATE.setdefault(
        sid,
        {
            "status": "processing",
            "started_at": t0,
            "error": None,
            "highlighted_nodes": [],
            "active_bbox": None,
            "scope_notice": None,
            "zoom_mode": "study_area",
        },
    )

    with RAG_LOCK:
        try:
            _trace_cm = trace_execution(question=user_input, log_path="logs/traces.jsonl")
            _trace_cm.__enter__()
        except Exception as _te:
            logger.warning("Telemetry disabled for this query: %s", _te)
            _trace_cm = None

        try:
            bbox = _parse_bbox_str(raw_bbox)
            effective_query = user_input
            if bbox is not None:
                aoi_wkt = _bbox_to_wkt_polygon(bbox)
                effective_query = (
                    f"{user_input}\n\n"
                    f"[User Spatial Restriction via WebGIS Map]: You must use the filter "
                    f"topological aoi_wkt='{aoi_wkt}' (spatial_predicate='intersects') in the hybrid search."
                )

            agent_res = geo_agent.ask(effective_query)
            answer_text = str(agent_res.get("answer", ""))
            tools_used = [step["tool"] for step in agent_res.get("tool_trace", [])]
            captured_doc_ids: list[str] = list(agent_res.get("retrieved_doc_ids", []))
            captured_sources: list[str] = list(agent_res.get("retrieved_sources", []))
            source_pages: dict[str, list[int]] = dict(agent_res.get("source_pages", {}))

            valid_spatial_hits: list[str] = []
            for did in captured_doc_ids:
                feat = FEATURES_BY_ID.get(did)
                if not feat or feat.get("_is_broad_ref"):
                    continue
                if GLOBAL_STUDY_BBOX is None or _bboxes_intersect(tuple(feat["_bbox"]), GLOBAL_STUDY_BBOX, margin=0.05):
                    valid_spatial_hits.append(did)

            state["highlighted_nodes"] = valid_spatial_hits
            state["active_bbox"] = list(bbox) if bbox else None
            state["scope_notice"] = None
            state["zoom_mode"] = "focus_hits" if (valid_spatial_hits or bbox is not None) else "study_area"

            formatted_md = _format_geo_response_md(
                {
                    "answer": answer_text,
                    "unique_sources": captured_sources,
                    "source_pages": source_pages,
                    "inspected_media": agent_res.get("inspected_media", []),
                    "tools_used": tools_used,
                }
            )
            messages.append({"role": "assistant", "content": formatted_md})
            state["error"] = None
            logger.info(
                "Query completed in %.2fs | Sources: %s | Highlighted features: %d",
                time.time() - t0,
                captured_sources,
                len(valid_spatial_hits),
            )
        except BaseException as e:
            traceback.print_exc()
            state["error"] = f"Processing error ({type(e).__name__}): {str(e)}"
        finally:
            if _trace_cm is not None:
                try:
                    _trace_cm.__exit__(None, None, None)
                except Exception:
                    pass
            gc.collect()
            state["status"] = "idle"
            state["started_at"] = None


@app.route("/api/ask", methods=["POST"])
def api_ask():
    sid = get_session_id()
    messages = get_messages()
    state = get_state()

    payload = request.get_json(silent=True) or request.form
    user_input = str(payload.get("prompt", "")).strip()
    raw_bbox = str(payload.get("bbox", "")).strip()

    if not user_input:
        return jsonify({"status": "error", "error": "Empty prompt received by server."}), 400

    # Desbloqueia automaticamente caso alguma requisição anterior tenha excedido 300s
    if state["status"] == "processing" and state.get("started_at"):
        if (time.time() - float(state["started_at"])) > 300:
            state["status"] = "idle"

    if state["status"] != "processing":
        label_msg = f"{user_input} [BBox: {raw_bbox}]" if raw_bbox else user_input
        messages.append({"role": "user", "content": label_msg})
        state["status"] = "processing"
        state["started_at"] = time.time()
        state["error"] = None
        threading.Thread(target=_run_rag_worker, args=(sid, user_input, raw_bbox), daemon=True).start()

    return jsonify(_serialize_session_payload(sid))


# ---------------------------------------------------------------------------
# 3. Template HTML/Leaflet SPA
# ---------------------------------------------------------------------------
WEBGIS_HTML_TEMPLATE = """<!doctype html>
<html lang="pt-br">
<head>
    <meta charset="utf-8">
    <title>GeoAgentic-RAG WebGIS (Gemini 2.5 Flash)</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        * { box-sizing: border-box; }
        html, body {
            font-family: system-ui, -apple-system, sans-serif;
            margin: 0; padding: 0; width: 100%; height: 100%;
            overflow: hidden; background: #0f172a; color: #1e293b;
        }
        body {
            display: flex;
        }
        #map-panel {
            width: 55%; height: 100%; min-height: 0; position: relative; border-right: 2px solid #cbd5e1;
        }
        #map { width: 100%; height: 100%; min-height: 400px; background: #e2e8f0; }
        .leaflet-container { width: 100% !important; height: 100% !important; }
        .leaflet-container img { max-width: none !important; max-height: none !important; }

        .feat-label {
            background: rgba(15, 23, 42, 0.86);
            color: #f8fafc;
            border: 1px solid rgba(255, 255, 255, 0.35);
            border-radius: 4px;
            padding: 1px 5px;
            font-size: 10px;
            font-weight: 600;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
            white-space: nowrap;
            pointer-events: none;
        }
        .feat-label::before { display: none; }

        .label-control-bar {
            position: absolute; top: 10px; left: 54px; z-index: 1000;
            background: rgba(255, 255, 255, 0.96);
            border: 2px solid rgba(0, 0, 0, 0.2);
            border-radius: 6px;
            padding: 4px 8px;
            display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
            font-size: 11px; color: #0f172a;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.14);
            max-width: calc(100% - 115px);
        }
        .label-control-bar label { font-weight: 700; white-space: nowrap; }
        .label-control-bar select {
            font-size: 11px; padding: 2px 5px; border: 1px solid #cbd5e1;
            border-radius: 4px; background: #f8fafc; color: #0f172a; max-width: 175px;
            cursor: pointer;
        }

        .map-badge {
            position: absolute; bottom: 16px; left: 16px; z-index: 1000;
            background: rgba(255,255,255,0.95); padding: 8px 12px; border-radius: 8px;
            font-size: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.18); line-height: 1.55;
        }
        .zoom-reset-btn {
            position: absolute; top: 80px; left: 10px; z-index: 1000;
            background: #fff; border: 2px solid rgba(0,0,0,0.2); border-radius: 4px;
            padding: 5px 8px; font-size: 12px; font-weight: 600; cursor: pointer; color: #0f172a;
        }
        .zoom-reset-btn:hover { background: #f1f5f9; }
        .legend-dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; }

        #chat-panel {
            width: 45%; height: 100%; min-height: 0; display: flex; flex-direction: column;
            background: #f1f5f9; padding: 16px;
        }
        .header {
            display: flex; justify-content: space-between; align-items: center;
            gap: 8px; flex-wrap: wrap; margin-bottom: 10px;
        }
        .header h2 { margin: 0; font-size: 17px; color: #0f172a; }
        .header-actions { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
        form {
            display: flex; flex-direction: column; gap: 6px; margin-bottom: 10px;
            background: #fff; padding: 10px; border-radius: 10px;
            box-shadow: 0 2px 8px rgba(15,23,42,0.06);
        }
        .row { display: flex; gap: 6px; }
        input[type="text"] {
            flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px;
        }
        button {
            padding: 10px 14px; background: #0284c7; color: #fff; border: none;
            border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
        }
        button:hover:not(:disabled) { background: #0369a1; }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        button.secondary {
            background: #fff; color: #475569; border: 1px solid #cbd5e1; padding: 6px 10px; font-size: 12px;
        }
        button.export-btn {
            background: #0f766e; color: #fff; padding: 6px 10px; font-size: 12px;
        }
        button.export-btn:hover:not(:disabled) { background: #115e59; }
        .status-bar {
            display: none; background: #e0f2fe; color: #0369a1; padding: 8px 12px;
            border-radius: 6px; margin-bottom: 10px; font-size: 13px; font-weight: 600;
        }
        .error {
            display: none; background: #fee2e2; color: #991b1b; padding: 8px 12px;
            border-radius: 6px; margin-bottom: 10px; font-size: 13px;
        }
        .chat-box {
            flex: 1; min-height: 0; background: #fff; border-radius: 10px; padding: 16px;
            overflow-y: auto; box-shadow: 0 2px 8px rgba(15,23,42,0.08);
        }
        .turn-card {
            border-bottom: 1px solid #e2e8f0; padding-bottom: 14px; margin-bottom: 16px;
        }
        .turn-card:last-child { border-bottom: none; margin-bottom: 0; padding-bottom: 0; }
        .msg { margin-bottom: 8px; padding: 10px 14px; border-radius: 8px; line-height: 1.55; font-size: 14px; }
        .user { background: #e0f2fe; border-left: 4px solid #0369a1; }
        .user p { margin: 4px 0 0 0; }
        .assistant { background: #f8fafc; border-left: 4px solid #0284c7; margin-bottom: 0; }
        .assistant p { margin: 0 0 8px 0; }
        .assistant ul, .assistant ol { margin: 4px 0 10px 0; padding-left: 20px; }
        .assistant li { margin-bottom: 4px; }
        .assistant table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 12px; }
        .assistant th, .assistant td { border: 1px solid #cbd5e1; padding: 5px 8px; text-align: left; }
        .assistant th { background: #e2e8f0; }
        .assistant hr { border: 0; border-top: 1px solid #cbd5e1; margin: 12px 0 8px 0; }
    </style>
</head>
<body>
    <div id="map-panel">
        <div id="map"></div>

        <div class="label-control-bar" title="Choose which attribute to display on map features">
            <label for="labelFieldSelect">🏷️ Label:</label>
            <select id="labelFieldSelect" onchange="refreshLayerStyles()">
                <option value="__auto_setor_bairro__" selected>Auto (Setor + Bairro)</option>
                <option value="__auto_id__">Auto (ID / Código)</option>
            </select>
            <select id="labelModeSelect" onchange="updateLabelVisibility()" title="Label display mode">
                <option value="always" selected>Sempre visível</option>
                <option value="zoom">Zoom ≥ 14</option>
                <option value="rag_only">Só destaque RAG</option>
            </select>
        </div>

        <button type="button" class="zoom-reset-btn" onclick="resetToStudyArea(true)" title="Define Study Area">
            ⌖ Area of Study
        </button>

        <div class="map-badge">
            <strong>Curated GIS Layers (WGS84)</strong><br>
            <span class="legend-dot" style="background:#2563eb;"></span> Area / Polygons &nbsp;
            <span class="legend-dot" style="background:#ea580c;"></span> Sectors &nbsp;
            <span class="legend-dot" style="background:#16a34a;"></span> Points<br>
            <span class="legend-dot" style="background:#facc15; border:1px solid #dc2626;"></span> <strong>RAG Query Highlight</strong>
        </div>
    </div>

    <div id="chat-panel">
        <div class="header">
            <h2>GeoAgentic-RAG (DuckDB + Gemini)</h2>
            <div class="header-actions">
                <button type="button" class="export-btn" id="btnExportGeojson" onclick="downloadFiltered('api/export/geojson')" disabled>
                    ⬇ GeoJSON (0)
                </button>
                <button type="button" class="export-btn" id="btnExportCsv" onclick="downloadFiltered('api/export/csv')" disabled>
                    ⬇ CSV (0)
                </button>
                <button type="button" class="secondary" onclick="clearChat()">Limpar</button>
            </div>
        </div>

        <form id="askForm">
            <input type="text" id="bboxInput" name="bbox" placeholder="Optional BBox filter (click on the map or enter: xmin,ymin,xmax,ymax)">
            <div class="row">
                <input type="text" id="promptInput" name="prompt" placeholder="Ask about vector layers, field points, photos, or reports..." required autofocus>
                <button type="submit" id="submitBtn">Enviar</button>
            </div>
        </form>

        <div class="status-bar" id="statusBar">⏳ Consulting GIS layers, reports, and visual evidence...</div>
        <div class="error" id="errorBox"></div>

        <div class="chat-box" id="chatBox">
            <p style="color:#64748b;">Loading geospatial layers...</p>
        </div>
    </div>

    <script>
        const esriStreet = L.tileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
            { attribution: "Tiles &copy; Esri", maxZoom: 19 }
        );
        const esriSat = L.tileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            { attribution: "Tiles &copy; Esri", maxZoom: 19 }
        );

        const map = L.map("map", { center: [-8.047, -34.877], zoom: 12, layers: [esriStreet] });
        const overlays = {};
        const featureIndex = new Map();
        const allBounds = L.latLngBounds([]);
        let globalBbox = null;
        let highlightedNodes = new Set();
        let pollTimer = null;
        let initialFitDone = false;

        function apiUrl(relPath) {
            return new URL(relPath, window.location.href).toString();
        }

        const mapContainer = document.getElementById("map");
        if (window.ResizeObserver && mapContainer) {
            new ResizeObserver(() => {
                map.invalidateSize({ animate: false });
                if (!initialFitDone) {
                    resetToStudyArea(false);
                }
            }).observe(mapContainer);
        }
        window.addEventListener("resize", () => map.invalidateSize({ animate: false }));

        function escapeHtml(str) {
            return String(str || "")
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/"/g, "&quot;");
        }

        function showError(msg) {
            const errorBox = document.getElementById("errorBox");
            if (!errorBox) return;
            if (msg) {
                errorBox.textContent = msg;
                errorBox.style.display = "block";
            } else {
                errorBox.style.display = "none";
            }
        }

        function normalizeKey(k) {
            return String(k || "")
                .normalize("NFD")
                .replace(/[\u0300-\u036f]/g, "")
                .toLowerCase()
                .trim();
        }

        function isValidAttrValue(v) {
            if (v === null || v === undefined) return false;
            const s = String(v).trim();
            return s !== "" && s !== "None" && s.toLowerCase() !== "null" && s.toLowerCase() !== "nan";
        }

        function findMatchingProp(props, patterns) {
            if (!props) return null;
            const ignored = new Set(["doc_id", "layer_name", "arquivo", "photo_urls"]);
            const entries = Object.entries(props).filter(
                ([k, v]) => !ignored.has(k) && isValidAttrValue(v)
            );
            for (const pat of patterns) {
                for (const [k, v] of entries) {
                    if (normalizeKey(k) === pat) {
                        return { key: k, value: String(v).trim() };
                    }
                }
            }
            for (const pat of patterns) {
                for (const [k, v] of entries) {
                    if (normalizeKey(k).includes(pat)) {
                        return { key: k, value: String(v).trim() };
                    }
                }
            }
            return null;
        }

        function truncateLabel(text, maxLen = 32) {
            const s = String(text || "").trim();
            return s.length > maxLen ? s.slice(0, maxLen - 1) + "…" : s;
        }

        function computeFeatureLabel(props, mode) {
            if (!props) return "";
            const ignored = new Set(["doc_id", "layer_name", "arquivo", "photo_urls"]);

            if (mode === "__auto_setor_bairro__") {
                const sectorHit = findMatchingProp(props, [
                    "setor", "num_setor", "cd_setor", "cod_setor", "ponto", "id_ponto",
                    "codigo", "cod", "sigla", "zona", "quadra", "id"
                ]);
                const bairroHit = findMatchingProp(props, [
                    "bairro", "nm_bairro", "localidade", "comunidade", "distrito",
                    "nucleo", "municipio", "nome", "name", "titulo", "title"
                ]);

                let sectorPart = "";
                if (sectorHit) {
                    const nk = normalizeKey(sectorHit.key);
                    const val = sectorHit.value;
                    if (nk.includes("setor") && !normalizeKey(val).includes("setor")) {
                        sectorPart = `Setor ${val}`;
                    } else {
                        sectorPart = val;
                    }
                }

                let bairroPart = "";
                if (bairroHit && (!sectorHit || bairroHit.key !== sectorHit.key)) {
                    bairroPart = bairroHit.value;
                }

                if (sectorPart && bairroPart && normalizeKey(sectorPart) !== normalizeKey(bairroPart)) {
                    return truncateLabel(`${sectorPart} · ${bairroPart}`, 36);
                }
                if (sectorPart) return truncateLabel(sectorPart, 30);
                if (bairroPart) return truncateLabel(bairroPart, 30);
                return computeFeatureLabel(props, "__auto_id__");
            }

            if (mode === "__auto_id__") {
                const hit = findMatchingProp(props, [
                    "ponto", "codigo", "cod", "id_ponto", "setor", "bairro",
                    "nome", "name", "titulo", "title", "risco", "grau_risco", "classe"
                ]);
                if (hit) return truncateLabel(hit.value, 28);
                for (const [k, v] of Object.entries(props)) {
                    if (ignored.has(k) || !isValidAttrValue(v)) continue;
                    const s = String(v).trim();
                    if (s.length <= 24) return s;
                }
                return "";
            }

            if (Object.prototype.hasOwnProperty.call(props, mode) && isValidAttrValue(props[mode])) {
                return truncateLabel(String(props[mode]).trim(), 32);
            }
            return "";
        }

        const SESSION_ID = "{{ sid }}";
        function downloadFiltered(endpoint) {
            window.location.href = apiUrl(`${endpoint}?sid=${encodeURIComponent(SESSION_ID)}`);
        }

        function classifyRiskColor(props) {
            const blob = JSON.stringify(props || {}).toUpperCase();
            if (blob.includes("R4") || blob.includes("VERY HIGH")) return "#dc2626";
            if (blob.includes("R3") || blob.includes("HIGH")) return "#ea580c";
            if (blob.includes("R2") || blob.includes("MEDIUM") || blob.includes("MODERATE")) return "#eab308";
            if (blob.includes("R1") || blob.includes("LOW")) return "#16a34a";
            return "#2563eb";
        }

        function buildPopupHtml(props, layerBounds) {
            const ignoredKeys = new Set(["doc_id", "photo_urls", "layer_name"]);
            const rows = Object.entries(props || {})
                .filter(([k, v]) => !ignoredKeys.has(k) && isValidAttrValue(v))
                .slice(0, 10)
                .map(([k, v]) => `<b>${escapeHtml(k)}:</b> ${escapeHtml(v)}`)
                .join("<br>");

            let photosHtml = "";
            const photos = props?.photo_urls || [];
            if (photos.length > 0) {
                const imgs = photos.slice(0, 3).map(u => {
                    const fname = escapeHtml(decodeURIComponent(String(u).split("/").pop() || ""));
                    return `<a href="${u}" target="_blank" style="display:inline-block;text-align:center;margin-right:6px;text-decoration:none;color:#334155;">
                        <img src="${u}" style="width:74px;height:54px;object-fit:cover;border-radius:4px;border:1px solid #cbd5e1;display:block;">
                        <span style="font-size:10px;display:block;max-width:74px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${fname}</span>
                    </a>`;
                }).join("");
                photosHtml = `<div style="margin-top:6px;"><b>Fotos (${photos.length}):</b><div style="margin-top:3px;">${imgs}</div></div>`;
            }

            const bboxStr = `${layerBounds.getWest().toFixed(5)},${layerBounds.getSouth().toFixed(5)},${layerBounds.getEast().toFixed(5)},${layerBounds.getNorth().toFixed(5)}`;
            return `<div style="font-size:12px;max-width:275px;">
                ${rows || "Geospatial Feature"}
                ${photosHtml}
                <hr style="margin:6px 0;">
                <button type="button" onclick="document.getElementById('bboxInput').value='${bboxStr}'"
                        style="padding:4px 8px;font-size:11px;background:#0284c7;color:#fff;border:none;border-radius:4px;cursor:pointer;">
                    Filter query within this BBox
                </button>
            </div>`;
        }

        function updateLabelVisibility() {
            const modeEl = document.getElementById("labelModeSelect");
            const visMode = modeEl ? modeEl.value : "always";
            const showByZoom = map.getZoom() >= 14;

            for (const [docId, item] of featureIndex.entries()) {
                if (!item.layer.getTooltip) continue;
                const tt = item.layer.getTooltip();
                if (!tt) continue;
                const el = tt.getElement();
                if (!el) continue;

                const isHit = highlightedNodes.has(docId);
                if (!item.currentLabel || (item.isBroadRef && !isHit)) {
                    el.style.display = "none";
                    continue;
                }

                let visible = false;
                if (isHit) {
                    visible = true;
                } else if (visMode === "always") {
                    visible = true;
                } else if (visMode === "zoom") {
                    visible = showByZoom;
                } else {
                    visible = false;
                }
                el.style.display = visible ? "block" : "none";
            }
        }

        function refreshLayerStyles() {
            const fieldEl = document.getElementById("labelFieldSelect");
            const labelField = fieldEl ? fieldEl.value : "__auto_setor_bairro__";

            for (const [docId, item] of featureIndex.entries()) {
                const isHit = highlightedNodes.has(docId);
                if (item.isPoint) {
                    item.layer.setStyle({
                        radius: isHit ? 9 : (item.hasPhotos ? 7 : 5.5),
                        fillColor: isHit ? "#facc15" : (item.hasPhotos ? "#0d9488" : "#16a34a"),
                        color: isHit ? "#dc2626" : "#ffffff",
                        weight: isHit ? 2.5 : 1.5,
                        fillOpacity: 0.92
                    });
                } else if (item.isBroadRef && !isHit) {
                    item.layer.setStyle({ color: "#64748b", weight: 1.5, dashArray: "3,3", fillOpacity: 0.02 });
                } else if (isHit) {
                    item.layer.setStyle({ color: "#dc2626", weight: 3.5, fillColor: "#facc15", fillOpacity: 0.55 });
                } else {
                    const c = classifyRiskColor(item.props);
                    item.layer.setStyle({ color: c, weight: 1.8, fillColor: c, fillOpacity: 0.22 });
                }

                const newLabel = computeFeatureLabel(item.props, labelField);
                item.currentLabel = newLabel;
                if (item.layer.setTooltipContent) {
                    item.layer.setTooltipContent(escapeHtml(newLabel));
                }
            }
            updateLabelVisibility();
        }

        function getDataExtentBounds() {
            if (globalBbox && globalBbox.length === 4) {
                return L.latLngBounds([[globalBbox[1], globalBbox[0]], [globalBbox[3], globalBbox[2]]]);
            }
            if (allBounds.isValid()) return allBounds;
            return null;
        }

        function resetToStudyArea(animate = true) {
            map.invalidateSize({ animate: false });
            const target = getDataExtentBounds();
            if (!target || !target.isValid()) return;
            initialFitDone = true;
            if (animate) {
                map.flyToBounds(target, { padding: [35, 35], duration: 0.7 });
            } else {
                map.fitBounds(target, { padding: [35, 35] });
            }
        }

        function applySmartZoom(activeBbox, zoomMode) {
            map.invalidateSize({ animate: false });
            if (zoomMode === "study_area") {
                resetToStudyArea(true);
                return;
            }

            const highlightedBounds = L.latLngBounds([]);
            for (const docId of highlightedNodes) {
                const item = featureIndex.get(docId);
                if (item && item.bounds && item.bounds.isValid()) {
                    highlightedBounds.extend(item.bounds);
                }
            }

            const studyExtent = getDataExtentBounds();
            if (highlightedBounds.isValid()) {
                if (studyExtent && studyExtent.isValid()) {
                    const studySpan = Math.max(
                        studyExtent.getEast() - studyExtent.getWest(),
                        studyExtent.getNorth() - studyExtent.getSouth(),
                        1e-6
                    );
                    const hitSpan = Math.max(
                        highlightedBounds.getEast() - highlightedBounds.getWest(),
                        highlightedBounds.getNorth() - highlightedBounds.getSouth()
                    );
                    if (hitSpan / studySpan > 0.82) {
                        resetToStudyArea(true);
                        return;
                    }
                }
                map.flyToBounds(highlightedBounds, { padding: [60, 60], maxZoom: 16, duration: 0.8 });
            } else if (activeBbox && activeBbox.length === 4) {
                map.flyToBounds(
                    [[activeBbox[1], activeBbox[0]], [activeBbox[3], activeBbox[2]]],
                    { padding: [45, 45], maxZoom: 16, duration: 0.8 }
                );
            } else {
                resetToStudyArea(true);
            }
        }

        function startPolling() {
            if (pollTimer) return;
            pollTimer = setInterval(async () => {
                try {
                    const res = await fetch(apiUrl(`api/status?sid=${encodeURIComponent(SESSION_ID)}`));
                    if (!res.ok) {
                        throw new Error(`HTTP ${res.status} ao consultar status`);
                    }
                    const st = await res.json();
                    renderState(st, st.status !== "processing");
                    if (st.status !== "processing") {
                        clearInterval(pollTimer);
                        pollTimer = null;
                    }
                } catch (err) {
                    clearInterval(pollTimer);
                    pollTimer = null;
                    document.getElementById("statusBar").style.display = "none";
                    document.getElementById("submitBtn").disabled = false;
                    showError(`Falha ao acompanhar resposta do servidor: ${err.message}`);
                }
            }, 1500);
        }

        function renderState(data, shouldZoom = false) {
            const statusBar = document.getElementById("statusBar");
            const chatBox = document.getElementById("chatBox");
            const submitBtn = document.getElementById("submitBtn");
            const btnGeojson = document.getElementById("btnExportGeojson");
            const btnCsv = document.getElementById("btnExportCsv");

            const isProcessing = data.status === "processing";
            statusBar.style.display = isProcessing ? "block" : "none";
            submitBtn.disabled = isProcessing;

            const count = Number(data.exportable_count || 0);
            btnGeojson.textContent = `⬇ GeoJSON (${count})`;
            btnCsv.textContent = `⬇ CSV (${count})`;
            btnGeojson.disabled = count === 0;
            btnCsv.disabled = count === 0;

            showError(data.error || "");

            const turns = data.turns || [];
            if (turns.length === 0) {
                chatBox.innerHTML = `<p style="color:#64748b;">Click on a feature on the map or ask a question about the indexed layers and reports.</p>`;
            } else {
                chatBox.innerHTML = turns.map(t => {
                    const qHtml = t.question
                        ? `<div class="msg user"><strong>You:</strong><p>${escapeHtml(t.question)}</p></div>`
                        : "";
                    const aHtml = t.answer_html
                        ? `<div class="msg assistant"><strong>GeoAgentic-RAG:</strong>${t.answer_html}</div>`
                        : `<div class="msg assistant" style="color:#64748b;"><em>Processing response...</em></div>`;
                    return `<div class="turn-card">${qHtml}${aHtml}</div>`;
                }).join("");
                chatBox.scrollTop = 0;
            }

            highlightedNodes = new Set(data.highlighted_nodes || []);
            refreshLayerStyles();
            if (shouldZoom && !isProcessing) {
                applySmartZoom(data.active_bbox, data.zoom_mode || "study_area");
            }

            if (isProcessing) {
                startPolling();
            }
        }

        function populateLabelFieldSelector(discoveredKeys) {
            const selectEl = document.getElementById("labelFieldSelect");
            if (!selectEl || discoveredKeys.size === 0) return;
            const optGroup = document.createElement("optgroup");
            optGroup.label = "Colunas das Camadas";
            for (const key of Array.from(discoveredKeys).sort((a, b) => a.localeCompare(b))) {
                const opt = document.createElement("option");
                opt.value = key;
                opt.textContent = key;
                optGroup.appendChild(opt);
            }
            selectEl.appendChild(optGroup);
        }

        async function initWebGIS() {
            try {
                const [layersRes, statusRes] = await Promise.all([
                    fetch(apiUrl("api/layers")),
                    fetch(apiUrl(`api/status?sid=${encodeURIComponent(SESSION_ID)}`))
                ]);
                if (!layersRes.ok) throw new Error(`HTTP ${layersRes.status} em api/layers`);
                if (!statusRes.ok) throw new Error(`HTTP ${statusRes.status} em api/status`);

                const layersPayload = await layersRes.json();
                const initialStatus = await statusRes.json();

                globalBbox = layersPayload.global_bbox;
                const layersData = layersPayload.layers || {};
                const discoveredKeys = new Set();
                const ignoredMetaKeys = new Set(["doc_id", "layer_name", "arquivo", "photo_urls"]);

                for (const [layerTitle, geojsonObj] of Object.entries(layersData)) {
                    const isBroadRef = geojsonObj.default_visible === false;

                    const leafletLayer = L.geoJSON(geojsonObj, {
                        pointToLayer: (f, latlng) => L.circleMarker(latlng, { radius: 6, fillOpacity: 0.92 }),
                        onEachFeature: (f, l) => {
                            const docId = f.properties?.doc_id;
                            const isPoint = Boolean(l.getLatLng);
                            const b = l.getBounds ? l.getBounds() : L.latLngBounds([l.getLatLng(), l.getLatLng()]);
                            if (b && b.isValid()) {
                                l.bindPopup(buildPopupHtml(f.properties, b));
                                if (!isBroadRef) {
                                    allBounds.extend(b);
                                }
                            }

                            if (!isBroadRef && f.properties) {
                                for (const [k, v] of Object.entries(f.properties)) {
                                    if (!ignoredMetaKeys.has(k) && isValidAttrValue(v)) {
                                        discoveredKeys.add(k);
                                    }
                                }
                            }

                            const initialLabel = computeFeatureLabel(f.properties, "__auto_setor_bairro__");
                            if (!isBroadRef) {
                                l.bindTooltip(escapeHtml(initialLabel), {
                                    permanent: true,
                                    direction: isPoint ? "top" : "center",
                                    offset: isPoint ? [0, -6] : [0, 0],
                                    className: "feat-label"
                                });
                            }

                            if (docId) {
                                featureIndex.set(docId, {
                                    layer: l,
                                    isBroadRef,
                                    isPoint,
                                    hasPhotos: (f.properties?.photo_urls || []).length > 0,
                                    props: f.properties,
                                    bounds: b,
                                    currentLabel: initialLabel
                                });
                            }
                        }
                    });

                    if (!isBroadRef) {
                        leafletLayer.addTo(map);
                    }
                    overlays[layerTitle] = leafletLayer;
                }

                populateLabelFieldSelector(discoveredKeys);
                map.on("zoomend", updateLabelVisibility);
                map.on("overlayadd", updateLabelVisibility);
                L.control.layers({ "Esri World Street Map": esriStreet, "Esri Satellite": esriSat }, overlays).addTo(map);
                resetToStudyArea(false);
                setTimeout(() => {
                    map.invalidateSize({ animate: false });
                    resetToStudyArea(false);
                    renderState(initialStatus, false);
                }, 250);
            } catch (err) {
                showError(`Erro ao inicializar WebGIS: ${err.message}`);
            }
        }

        document.getElementById("askForm").addEventListener("submit", async (e) => {
            e.preventDefault();
            const promptEl = document.getElementById("promptInput");
            const bboxEl = document.getElementById("bboxInput");
            const submitBtn = document.getElementById("submitBtn");
            const statusBar = document.getElementById("statusBar");
            const chatBox = document.getElementById("chatBox");

            const prompt = promptEl.value.trim();
            const bboxVal = bboxEl.value.trim();
            if (!prompt) return;

            // 1. Feedback visual imediato antes da chamada de rede
            showError("");
            submitBtn.disabled = true;
            statusBar.style.display = "block";
            promptEl.value = "";

            const optimisticLabel = bboxVal ? `${prompt} [BBox: ${bboxVal}]` : prompt;
            const optimisticCard = `
                <div class="turn-card">
                    <div class="msg user"><strong>You:</strong><p>${escapeHtml(optimisticLabel)}</p></div>
                    <div class="msg assistant" style="color:#64748b;"><em>Sending query to GeoAgentic-RAG...</em></div>
                </div>
            `;
            if (chatBox.querySelector(".turn-card")) {
                chatBox.insertAdjacentHTML("afterbegin", optimisticCard);
            } else {
                chatBox.innerHTML = optimisticCard;
            }
            chatBox.scrollTop = 0;

            try {
                const res = await fetch(apiUrl(`api/ask?sid=${encodeURIComponent(SESSION_ID)}`), {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ prompt, bbox: bboxVal })
                });
                if (!res.ok) {
                    const errTxt = await res.text();
                    throw new Error(`HTTP ${res.status}: ${errTxt.slice(0, 180)}`);
                }
                const data = await res.json();
                renderState(data, false);
            } catch (err) {
                statusBar.style.display = "none";
                submitBtn.disabled = false;
                promptEl.value = prompt;
                showError(`Não foi possível enviar a pergunta ao servidor (${err.message}). Reexecute %run webgis_app.py se a sessão expirou.`);
            }
        });

        async function clearChat() {
            try {
                const res = await fetch(apiUrl(`api/clear?sid=${encodeURIComponent(SESSION_ID)}`), { method: "POST" });
                if (!res.ok) throw new Error(`HTTP ${res.status}`);
                const data = await res.json();
                renderState(data, false);
                resetToStudyArea(true);
            } catch (err) {
                showError(`Erro ao limpar chat: ${err.message}`);
            }
        }

        initWebGIS();
    </script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(WEBGIS_HTML_TEMPLATE, sid=get_session_id())


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ensure_ssh_key() -> None:
    ssh_dir = Path.home() / ".ssh"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    key_path = ssh_dir / "id_ed25519"
    if not key_path.exists():
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def _run_tunnel_cmd(
    cmd: list[str],
    url_pattern: str,
    kill_pattern: str,
    timeout: int = 18,
) -> Optional[str]:
    subprocess.run(["pkill", "-9", "-f", kill_pattern], check=False)
    time.sleep(0.3)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found_url: Optional[str] = None
    url_event = threading.Event()
    logs: list[str] = []

    def _drain() -> None:
        nonlocal found_url
        if proc.stdout is None:
            return
        for raw_line in proc.stdout:
            clean = _strip_ansi(raw_line).strip()
            if clean:
                logs.append(clean)
                if len(logs) > 12:
                    logs.pop(0)
            if not url_event.is_set():
                match = re.search(url_pattern, clean)
                if match:
                    found_url = match.group(0)
                    url_event.set()

    threading.Thread(target=_drain, daemon=True).start()
    if url_event.wait(timeout=timeout) and found_url:
        return found_url

    if proc.poll() is None:
        proc.kill()
    logger.warning("Tunnel (%s) failed. Output:\n%s", kill_pattern, "\n".join(logs))
    return None


def _start_public_tunnel(port: int) -> str:
    if not shutil.which("cloudflared"):
        subprocess.run(
            [
                "wget", "-q",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                "-O", "/usr/local/bin/cloudflared",
            ],
            check=True,
        )
        os.chmod("/usr/local/bin/cloudflared", 0o755)

    cf_url = _run_tunnel_cmd(
        cmd=[
            "cloudflared", "tunnel",
            "--url", f"http://127.0.0.1:{port}",
            "--edge-ip-version", "4",
            "--protocol", "http2",
            "--no-autoupdate",
        ],
        url_pattern=r"https://[a-z0-9-]+\.trycloudflare\.com",
        kill_pattern="cloudflared",
        timeout=18,
    )
    if cf_url:
        return cf_url

    _ensure_ssh_key()
    lhr_url = _run_tunnel_cmd(
        cmd=[
            "ssh",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30",
            "-R", f"80:127.0.0.1:{port}",
            "nokey@localhost.run",
        ],
        url_pattern=r"https://[a-z0-9-]+\.lhr\.life",
        kill_pattern="localhost.run",
        timeout=18,
    )
    if lhr_url:
        return lhr_url

    raise RuntimeError("External tunnels unavailable on this VM. Use '%run webgis_app.py' in Colab.")


def _is_inside_ipython_kernel() -> bool:
    try:
        from IPython import get_ipython  # type: ignore
        return get_ipython() is not None
    except Exception:
        return False


def start_webgis(
    mode: Literal["colab_iframe", "cloudflare", "server"] = "colab_iframe",
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    iframe_height: int = 760,
) -> int:
    """Starts the WebGIS server (Waitress) in Colab iframe mode, public tunnel, or HTTP server."""
    with RAG_LOCK:
        if "ACTIVE_WSGI_SERVER" in globals() and ACTIVE_WSGI_SERVER is not None:
            try:
                ACTIVE_WSGI_SERVER.close()
            except Exception:
                pass

        bind_port = port or _get_free_port()
        bind_host = "0.0.0.0" if mode == "server" else host
        globals()["ACTIVE_WSGI_SERVER"] = create_server(
            app, host=bind_host, port=bind_port, threads=6, channel_timeout=300
        )
        threading.Thread(target=globals()["ACTIVE_WSGI_SERVER"].run, daemon=True).start()
        time.sleep(0.8)

    if mode == "colab_iframe":
        try:
            from google.colab import output  # type: ignore

            try:
                proxy_url = output.eval_js(f"google.colab.kernel.proxyPort({bind_port})")
                if proxy_url:
                    print(f"🌐 Direct link (Colab session): {proxy_url}", flush=True)
            except Exception:
                pass

            output.serve_kernel_port_as_iframe(bind_port, height=iframe_height)
        except ImportError:
            logger.warning("google.colab not available; falling back to local HTTP server mode.")
            print(f"🌐 WebGIS server active at http://{bind_host}:{bind_port}", flush=True)
    elif mode == "cloudflare":
        url = _start_public_tunnel(bind_port)
        print(f"🌐 WebGIS available at: {url}", flush=True)
    else:
        print(f"🌐 WebGIS server active at http://{bind_host}:{bind_port}", flush=True)

    return bind_port


if __name__ == "__main__":
    env_mode = os.getenv("WEBGIS_MODE", "").strip().lower()
    if env_mode == "server":
        srv_port = int(os.getenv("PORT", "8000"))
        start_webgis(mode="server", host="0.0.0.0", port=srv_port)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("🛑 Shutting down WebGIS server...")
    elif _is_inside_ipython_kernel():
        start_webgis(mode="colab_iframe", iframe_height=760)
    else:
        start_webgis(mode="cloudflare")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("🛑 Shutting down WebGIS server...")
