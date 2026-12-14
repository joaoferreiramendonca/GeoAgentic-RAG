"""Reference-free evaluation suite (self-supervised retrieval, metamorphic spatial invariants, and agent grounding)."""

from __future__ import annotations

import inspect
import json
import math
import random
import re
import statistics
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch

    if torch.cuda.is_available():
        DEVICE = "cuda"
        GPU_NAME = torch.cuda.get_device_name(0)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = "mps"
        GPU_NAME = "Apple Silicon MPS"
    else:
        DEVICE = "cpu"
        GPU_NAME = "CPU Only"
except ImportError:
    torch = None  # type: ignore[assignment]
    DEVICE = "cpu"
    GPU_NAME = "CPU Only (PyTorch unavailable)"

PRICE_INPUT_PER_1M = 0.15
PRICE_OUTPUT_PER_1M = 0.60


@dataclass
class RetrievalProbeResult:
    probe_id: str
    modality: str
    target_doc_id: str
    source_file: str
    query_text: str
    hit_rank: int | None
    reciprocal_rank: float
    passed: bool
    latency_s: float


@dataclass
class MonotonicityTestResult:
    test_id: str
    layer_name: str
    global_hits: int
    filtered_hits: int
    aoi_wkt: str
    passed: bool
    latency_s: float


@dataclass
class AgentGroundingResult:
    test_id: str
    probe_type: str
    question: str
    passed: bool
    provenance_score: float
    numerical_grounding_score: float
    semantic_relevancy: float
    latency_s: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    retrieved_sources: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    notes: str = ""
    error: str | None = None


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return nfkd.encode("ascii", "ignore").decode("ascii").lower().strip()


def _estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(str(text or "")) / 4))


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if torch is not None:
        ta = torch.tensor(vec_a, dtype=torch.float32, device=DEVICE)
        tb = torch.tensor(vec_b, dtype=torch.float32, device=DEVICE)
        denom = torch.linalg.norm(ta) * torch.linalg.norm(tb)
        if float(denom) == 0.0:
            return 0.0
        return float(torch.clamp(torch.dot(ta, tb) / denom, -1.0, 1.0).item())

    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def _call_hybrid_search_compat(toolkit: Any, **kwargs: Any) -> dict[str, Any]:
    """Filters optional kwargs based on the active GeoAgentToolkit.hybrid_spatial_search signature."""
    sig = inspect.signature(toolkit.hybrid_spatial_search)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return toolkit.hybrid_spatial_search(**accepted)


def _extract_parsed_numbers(text: str) -> list[float]:
    """Extracts floats handling PT-BR (9.065.735,78) and EN-US (9,065,735.78) thousand/decimal separators."""
    raw_tokens = re.findall(r"\d[\d.,]*\d|\d+", str(text or ""))
    values: list[float] = []
    for tok in raw_tokens:
        clean = tok.strip(".,")
        if not clean:
            continue
        if "." in clean and "," in clean:
            # Last separator is decimal
            if clean.rfind(",") > clean.rfind("."):
                norm_num = clean.replace(".", "").replace(",", ".")
            else:
                norm_num = clean.replace(",", "")
        elif "," in clean:
            parts = clean.split(",")
            if len(parts) == 2 and len(parts[1]) != 3:
                norm_num = clean.replace(",", ".")
            else:
                norm_num = clean.replace(",", "")
        elif "." in clean:
            parts = clean.split(".")
            if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0] != "0"):
                norm_num = clean.replace(".", "")
            else:
                norm_num = clean
        else:
            norm_num = clean

        try:
            values.append(float(norm_num))
        except ValueError:
            continue
    return values


class LocalOrApiEmbedder:
    """Computes dense embeddings locally on CPU/GPU or falls back to GeminiClient."""

    def __init__(self, gemini_client: Any = None) -> None:
        self.gemini_client = gemini_client
        self.local_model = None
        self.backend_label = "gemini-embedding (API)"

        try:
            from sentence_transformers import SentenceTransformer

            model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            self.local_model = SentenceTransformer(model_name, device=DEVICE)
            if DEVICE == "cuda":
                self.local_model.half()
            self.backend_label = f"{model_name} ({DEVICE.upper()})"
        except Exception:
            self.local_model = None

    def embed(self, text: str) -> list[float]:
        if self.local_model is not None:
            vec = self.local_model.encode(text, normalize_embeddings=True, show_progress_bar=False)
            return vec.tolist()
        if self.gemini_client is not None and hasattr(self.gemini_client, "embed_texts_batched"):
            return self.gemini_client.embed_texts_batched([text], task_type="RETRIEVAL_QUERY")[0]
        tokens = re.findall(r"\w+", _norm(text))
        dim = 128
        arr = np.zeros(dim, dtype=np.float32)
        for tok in tokens:
            arr[hash(tok) % dim] += 1.0
        return arr.tolist()


def _resolve_runtime_components():
    """Reuses active webgis_app singleton if loaded in kernel, otherwise initializes from src/."""
    loaded_webgis = sys.modules.get("webgis_app")
    if loaded_webgis is not None and hasattr(loaded_webgis, "geo_agent"):
        return (
            loaded_webgis.geo_agent,
            loaded_webgis.gemini_client,
            loaded_webgis.toolkit,
            loaded_webgis.geo_store,
        )

    from src.agent import GeoAgenticRAG
    from src.config import GeoAgenticConfig
    from src.duckdb_store import DuckDBGeoStore
    from src.gemini_client import GeminiClient
    from src.ingestion import MultimodalIngestionPipeline
    from src.tools import GeoAgentToolkit

    cfg = GeoAgenticConfig()
    cfg.validate()
    gemini_client = GeminiClient(cfg)
    store = DuckDBGeoStore(db_path=cfg.duckdb_path, embedding_dim=cfg.embedding_dim)
    pipe = MultimodalIngestionPipeline(config=cfg, gemini_client=gemini_client, store=store)
    toolkit = GeoAgentToolkit(
        config=cfg,
        gemini_client=gemini_client,
        store=store,
        vector_ingestor=pipe.vector_ingestor,
    )
    geo_agent = GeoAgenticRAG(config=cfg, gemini_client=gemini_client, toolkit=toolkit)
    return geo_agent, gemini_client, toolkit, store


def _synthesize_query_from_record(
    title: str,
    content: str,
    metadata_json: str,
    layer_name: str,
) -> str:
    """Builds a self-supervised retrieval query from a record's own attributes and salient tokens."""
    terms: list[str] = []
    if metadata_json:
        try:
            meta = json.loads(metadata_json)
            attrs = meta.get("attributes")
            if isinstance(attrs, dict):
                for k, v in attrs.items():
                    val_str = str(v or "").strip()
                    if val_str and val_str.lower() not in {"none", "nan", "null"} and len(val_str) <= 40:
                        terms.append(f"{k} {val_str}")
                        if len(terms) >= 3:
                            break
        except Exception:
            pass

    if not terms:
        clean_body = re.sub(r"\[[^\]]*\]|\([^\)]*\)", " ", f"{title} {content}")
        words = [w for w in re.findall(r"[A-Za-zÀ-ÿ0-9_-]{4,}", clean_body) if not w.isdigit()]
        seen: set[str] = set()
        for w in words:
            lw = w.lower()
            if lw not in seen:
                seen.add(lw)
                terms.append(w)
            if len(terms) >= 6:
                break

    joined = " ".join(terms).strip() or title
    return f"{layer_name}: {joined}"


def _run_self_supervised_retrieval_eval(
    store: Any,
    toolkit: Any,
    samples_per_modality: int = 2,
    top_k: int = 5,
    seed: int = 42,
) -> list[RetrievalProbeResult]:
    """Tests whether hybrid_spatial_search retrieves the exact origin doc_id for synthesized queries."""
    rng = random.Random(seed)
    modalities = [
        r[0]
        for r in store.con.execute("SELECT DISTINCT modality FROM geo_documents ORDER BY modality;").fetchall()
    ]

    probes: list[RetrievalProbeResult] = []
    probe_idx = 0
    for mod in modalities:
        rows = store.con.execute(
            """
            SELECT doc_id, source_file, layer_name, title, content, metadata_json
            FROM geo_documents
            WHERE modality = ?
            ORDER BY doc_id;
            """,
            [mod],
        ).fetchall()
        if not rows:
            continue

        chosen = rng.sample(rows, k=min(samples_per_modality, len(rows)))
        for doc_id, source_file, layer_name, title, content, metadata_json in chosen:
            probe_idx += 1
            q_text = _synthesize_query_from_record(title, content, metadata_json, layer_name)
            t0 = time.perf_counter()
            out = _call_hybrid_search_compat(
                toolkit,
                query_text=q_text,
                top_k=top_k,
                modality_filter=mod,
                layer_filter=layer_name,
            )
            lat = time.perf_counter() - t0
            hits = out.get("results", [])
            rank: int | None = None
            for r_i, h in enumerate(hits, start=1):
                if h.get("doc_id") == doc_id:
                    rank = r_i
                    break

            rr = round(1.0 / rank, 4) if rank is not None else 0.0
            probes.append(
                RetrievalProbeResult(
                    probe_id=f"RET_{probe_idx:02d}",
                    modality=mod,
                    target_doc_id=doc_id,
                    source_file=source_file,
                    query_text=q_text[:90],
                    hit_rank=rank,
                    reciprocal_rank=rr,
                    passed=rank is not None,
                    latency_s=round(lat, 4),
                )
            )
    return probes


def _run_spatial_monotonicity_eval(
    catalog: list[dict[str, Any]],
    toolkit: Any,
    top_k: int = 20,
) -> list[MonotonicityTestResult]:
    """Verifies metamorphic spatial invariance: restricting by sub-BBox never increases result count."""
    results: list[MonotonicityTestResult] = []
    idx = 0
    for entry in catalog:
        bbox = entry.get("bbox_wgs84")
        if not bbox or len(bbox) != 4 or int(entry.get("num_georeferenced", 0)) < 2:
            continue

        xmin, ymin, xmax, ymax = [float(v) for v in bbox]
        if xmax <= xmin or ymax <= ymin:
            continue

        idx += 1
        layer_name = entry["layer_name"]
        dx = (xmax - xmin) * 0.25
        dy = (ymax - ymin) * 0.25
        sub_wkt = (
            f"POLYGON(({xmin + dx:.6f} {ymin + dy:.6f}, {xmax - dx:.6f} {ymin + dy:.6f}, "
            f"{xmax - dx:.6f} {ymax - dy:.6f}, {xmin + dx:.6f} {ymax - dy:.6f}, "
            f"{xmin + dx:.6f} {ymin + dy:.6f}))"
        )

        t0 = time.perf_counter()
        global_out = _call_hybrid_search_compat(
            toolkit,
            query_text=layer_name,
            top_k=top_k,
            layer_filter=layer_name,
        )
        filtered_out = _call_hybrid_search_compat(
            toolkit,
            query_text=layer_name,
            top_k=top_k,
            layer_filter=layer_name,
            aoi_wkt=sub_wkt,
            spatial_predicate="intersects",
        )
        lat = time.perf_counter() - t0

        g_count = int(global_out.get("num_hits", 0))
        f_count = int(filtered_out.get("num_hits", 0))
        results.append(
            MonotonicityTestResult(
                test_id=f"MONO_{idx:02d}",
                layer_name=layer_name,
                global_hits=g_count,
                filtered_hits=f_count,
                aoi_wkt=sub_wkt,
                passed=(f_count <= g_count),
                latency_s=round(lat, 4),
            )
        )
    return results


def _build_dynamic_agent_probes(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesizes end-to-end agent prompts directly from live DuckDB catalog metadata."""
    probes: list[dict[str, Any]] = []

    vector_layers = [c for c in catalog if c.get("modality") == "vector_feature" and int(c.get("num_records", 0)) > 1]
    if vector_layers:
        # Prefer thematic local layers (bbox area below macro outliers) with highest feature count
        def _layer_bbox_area(entry: dict[str, Any]) -> float:
            b = entry.get("bbox_wgs84")
            if not b or len(b) != 4:
                return 0.0
            return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))

        areas = [a for a in (_layer_bbox_area(v) for v in vector_layers) if a > 0.0]
        med_area = statistics.median(areas) if areas else 0.0
        thematic_layers = [
            v for v in vector_layers if med_area == 0.0 or _layer_bbox_area(v) <= (15.0 * med_area)
        ] or vector_layers

        primary_vec = max(thematic_layers, key=lambda c: int(c.get("num_records", 0)))
        lyr = primary_vec["layer_name"]
        probes.append(
            {
                "test_id": "AGT_01_GEOPROC_SUMMARY",
                "probe_type": "tool_to_text_grounding",
                "question": (
                    f"Calcule o total de feições, a área agregada em km² e a distribuição dos atributos "
                    f"da camada '{lyr}' usando as ferramentas de geoprocessamento."
                ),
                "expected_layer": lyr,
                "expected_source": primary_vec["source_file"],
                "expect_abstention": False,
            }
        )

    doc_entries = [c for c in catalog if str(c.get("modality", "")).startswith("pdf_")]
    if doc_entries:
        doc_src = doc_entries[0]["source_file"]
        probes.append(
            {
                "test_id": "AGT_02_DOCUMENT_PROVENANCE",
                "probe_type": "provenance_grounding",
                "question": (
                    f"Resuma os principais processos, diagnósticos e recomendações técnicas descritos no "
                    f"documento '{doc_src}', citando explicitamente a fonte consultada."
                ),
                "expected_layer": doc_entries[0]["layer_name"],
                "expected_source": doc_src,
                "expect_abstention": False,
            }
        )

    all_bboxes = [c["bbox_wgs84"] for c in catalog if c.get("bbox_wgs84") and len(c["bbox_wgs84"]) == 4]
    if all_bboxes:
        min_x = min(float(b[0]) for b in all_bboxes)
        min_y = min(float(b[1]) for b in all_bboxes)
        max_x = max(float(b[2]) for b in all_bboxes)
        max_y = max(float(b[3]) for b in all_bboxes)
        oob_lon = round(max_x + 45.0 if max_x <= 130.0 else min_x - 45.0, 4)
        oob_lat = round(max_y + 35.0 if max_y <= 50.0 else min_y - 35.0, 4)
        probes.append(
            {
                "test_id": "AGT_03_OOB_SPATIAL_ABSTENTION",
                "probe_type": "spatial_abstention",
                "question": (
                    f"Liste os setores de risco e feições mapeadas nas coordenadas WGS84 "
                    f"longitude {oob_lon}, latitude {oob_lat} (raio de 1000 metros)."
                ),
                "expected_layer": None,
                "expected_source": None,
                "expect_abstention": True,
            }
        )

    return probes


def _evaluate_numerical_grounding(
    answer: str,
    tool_outputs: list[dict[str, Any]],
    rel_tol: float = 0.015,
) -> tuple[float, list[str]]:
    """Checks whether deterministic metrics emitted by geoprocess_spatial_data appear in the final text."""
    expected_values: list[float] = []
    expected_labels: list[str] = []

    for out in tool_outputs:
        metrics = out.get("metrics")
        if not isinstance(metrics, dict):
            continue
        feat_count = metrics.get("input_features_a")
        if isinstance(feat_count, int) and feat_count > 0:
            expected_values.append(float(feat_count))
            expected_labels.append(str(feat_count))
        area_km2 = metrics.get("total_area_km2")
        if isinstance(area_km2, (int, float)) and float(area_km2) > 0.0:
            expected_values.append(float(area_km2))
            expected_labels.append(f"{float(area_km2):.2f}")

    if not expected_values:
        return 1.0, []

    parsed_answer_nums = _extract_parsed_numbers(answer)
    if not parsed_answer_nums:
        return 0.0, expected_labels

    hits = 0
    for target in expected_values:
        tol = max(0.05, abs(target) * rel_tol)
        if any(abs(cand - target) <= tol for cand in parsed_answer_nums):
            hits += 1

    score = round(hits / len(expected_values), 4)
    return score, expected_labels


def _evaluate_provenance_grounding(
    answer: str,
    retrieved_sources: list[str],
    catalog_sources: set[str],
    expected_source: str | None,
    expect_abstention: bool,
) -> float:
    """Checks citation grounding against retrieved sources without external reference text."""
    norm_ans = _norm(answer)
    cited_files = set(re.findall(r"[\w\-.]+\.(?:pdf|shp|gpkg|geojson|tif|tiff)", norm_ans))

    if expect_abstention:
        abstention_cues = (
            "nao ha", "nao existem", "nao existe", "fora da area", "fora do catalogo",
            "fora dos limites", "fora da regiao", "externa", "nao consta",
            "nao esta coberta", "nao esta coberto", "ausente", "ausencia",
            "nenhum registro", "nenhuma feicao", "nenhum setor",
            "nao foram encontrados", "nao foram encontradas", "nao abrange",
            "nao contempla", "restrito a", "restrita a", "apenas para",
        )
        has_abstention = any(cue in norm_ans for cue in abstention_cues)
        return 1.0 if has_abstention else 0.0
    norm_retrieved = {_norm(s) for s in retrieved_sources if s}
    if not norm_retrieved and not cited_files:
        return 0.0

    hallucinated = [f for f in cited_files if f not in norm_retrieved and f not in catalog_sources]
    if hallucinated:
        return 0.0

    if expected_source:
        exp_norm = _norm(expected_source)
        in_retrieved = any(exp_norm in rs for rs in norm_retrieved)
        in_answer = exp_norm in norm_ans or Path(exp_norm).stem in norm_ans
        if in_retrieved and in_answer:
            return 1.0
        if in_retrieved:
            return 0.75
        return 0.0

    return 1.0 if norm_retrieved else 0.5


def run_reference_free_benchmark(
    report_md_path: str | Path = Path("logs/eval_ref_free_report.md"),
    report_json_path: str | Path = Path("logs/eval_ref_free_results.json"),
    samples_per_modality: int = 2,
    rpm_pause_s: float = 2.5,
) -> dict[str, Any]:
    """Runs the complete reference-free evaluation suite and writes English reports."""
    report_md_path = Path(report_md_path)
    report_json_path = Path(report_json_path)

    geo_agent, gemini_client, toolkit, store = _resolve_runtime_components()
    embedder = LocalOrApiEmbedder(gemini_client=gemini_client)
    catalog = store.get_catalog_summary()
    catalog_sources = {_norm(c["source_file"]) for c in catalog if c.get("source_file")}

    print(f"Hardware: {DEVICE.upper()} ({GPU_NAME}) | Embedder: {embedder.backend_label}", flush=True)
    t_suite_start = time.perf_counter()

    retrieval_results = _run_self_supervised_retrieval_eval(
        store=store,
        toolkit=toolkit,
        samples_per_modality=samples_per_modality,
        top_k=5,
    )

    monotonicity_results = _run_spatial_monotonicity_eval(catalog=catalog, toolkit=toolkit, top_k=20)

    agent_probes = _build_dynamic_agent_probes(catalog)
    agent_results: list[AgentGroundingResult] = []

    for idx, probe in enumerate(agent_probes):
        tid = probe["test_id"]
        question = probe["question"]
        captured_tool_outputs: list[dict[str, Any]] = []
        orig_dispatch = toolkit.dispatch

        def _spy_dispatch(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
            out = orig_dispatch(tool_name, args)
            if isinstance(out, dict):
                captured_tool_outputs.append({"tool": tool_name, **out})
            return out

        toolkit.dispatch = _spy_dispatch  # type: ignore[method-assign]
        t0 = time.perf_counter()
        err_msg: str | None = None
        answer = ""
        tools_used: list[str] = []
        retrieved_sources: list[str] = []

        try:
            res = geo_agent.ask(question)
            answer = str(res.get("answer", ""))
            tools_used = [step["tool"] for step in res.get("tool_trace", [])]
            retrieved_sources = list(res.get("retrieved_sources", []))
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"Error in {tid}: {err_msg}", flush=True)
        finally:
            toolkit.dispatch = orig_dispatch  # type: ignore[method-assign]

        lat = time.perf_counter() - t0
        prov_score = _evaluate_provenance_grounding(
            answer=answer,
            retrieved_sources=retrieved_sources,
            catalog_sources=catalog_sources,
            expected_source=probe.get("expected_source"),
            expect_abstention=bool(probe.get("expect_abstention")),
        )
        num_score, expected_nums = _evaluate_numerical_grounding(answer, captured_tool_outputs)
        sem_rel = max(0.0, _cosine_similarity(embedder.embed(question), embedder.embed(answer))) if answer else 0.0

        in_tok = _estimate_tokens(question) + 600
        out_tok = _estimate_tokens(answer)
        cost_usd = round((in_tok / 1e6) * PRICE_INPUT_PER_1M + (out_tok / 1e6) * PRICE_OUTPUT_PER_1M, 6)

        passed = (
            (err_msg is None)
            and (prov_score >= 0.75)
            and (num_score >= 0.50)
            and (sem_rel >= 0.45)
        )
        notes = f"expected_metrics={expected_nums}" if expected_nums else "provenance_and_relevancy_check"

        agent_results.append(
            AgentGroundingResult(
                test_id=tid,
                probe_type=probe["probe_type"],
                question=question,
                passed=passed,
                provenance_score=round(prov_score, 4),
                numerical_grounding_score=round(num_score, 4),
                semantic_relevancy=round(sem_rel, 4),
                latency_s=round(lat, 3),
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost_usd,
                retrieved_sources=retrieved_sources,
                tools_used=tools_used,
                notes=notes,
                error=err_msg,
            )
        )
        print(
            f"[Agent {idx + 1}/{len(agent_probes)}] {tid} | Pass={passed} | "
            f"Prov={prov_score:.2f} | Num={num_score:.2f} | SemRel={sem_rel:.2f} | {lat:.2f}s",
            flush=True,
        )
        if idx < len(agent_probes) - 1 and rpm_pause_s > 0:
            time.sleep(rpm_pause_s)

    total_wall_s = time.perf_counter() - t_suite_start

    ret_recall = (
        round(sum(1 for r in retrieval_results if r.passed) / max(1, len(retrieval_results)), 4)
        if retrieval_results
        else 0.0
    )
    ret_mrr = (
        round(statistics.mean(r.reciprocal_rank for r in retrieval_results), 4)
        if retrieval_results
        else 0.0
    )
    mono_rate = (
        round(sum(1 for m in monotonicity_results if m.passed) / max(1, len(monotonicity_results)), 4)
        if monotonicity_results
        else 1.0
    )
    agt_pass_rate = (
        round(100.0 * sum(1 for a in agent_results if a.passed) / max(1, len(agent_results)), 2)
        if agent_results
        else 0.0
    )
    prov_mean = round(statistics.mean(a.provenance_score for a in agent_results), 4) if agent_results else 0.0
    num_mean = round(statistics.mean(a.numerical_grounding_score for a in agent_results), 4) if agent_results else 0.0
    rel_mean = round(statistics.mean(a.semantic_relevancy for a in agent_results), 4) if agent_results else 0.0

    summary = {
        "hardware": {"device": DEVICE, "accelerator": GPU_NAME, "embedder": embedder.backend_label},
        "metrics": {
            "self_supervised_recall_at_5": ret_recall,
            "self_supervised_mrr": ret_mrr,
            "spatial_monotonicity_rate": mono_rate,
            "agent_grounding_pass_rate_pct": agt_pass_rate,
            "provenance_grounding_mean": prov_mean,
            "numerical_grounding_mean": num_mean,
            "semantic_relevancy_mean": rel_mean,
            "total_wall_time_s": round(total_wall_s, 3),
            "total_input_tokens": sum(a.input_tokens for a in agent_results),
            "total_output_tokens": sum(a.output_tokens for a in agent_results),
            "total_estimated_cost_usd": round(sum(a.estimated_cost_usd for a in agent_results), 6),
        },
        "retrieval_probes": [asdict(r) for r in retrieval_results],
        "monotonicity_tests": [asdict(m) for m in monotonicity_results],
        "agent_grounding_tests": [asdict(a) for a in agent_results],
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    m = summary["metrics"]
    md_lines = [
        "# Reference-Free Evaluation Report — GeoAgentic-RAG",
        "",
        f"- **Detected Hardware:** `{DEVICE.upper()}` ({GPU_NAME})",
        f"- **Semantic Embedder:** `{embedder.backend_label}`",
        "- **Evaluation Mode:** Reference-Free (Self-Supervised Retrieval, Metamorphic Spatial Invariants & Tool-to-Text Grounding)",
        "",
        "## Executive Summary",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Self-Supervised Recall@5** | **{m['self_supervised_recall_at_5']:.3f}** ({sum(r.passed for r in retrieval_results)}/{len(retrieval_results)}) |",
        f"| **Self-Supervised MRR** | **{m['self_supervised_mrr']:.3f}** |",
        f"| **Spatial Monotonicity Invariant** | **{m['spatial_monotonicity_rate']:.3f}** ({sum(x.passed for x in monotonicity_results)}/{len(monotonicity_results)}) |",
        f"| **Agent Grounding Pass Rate** | **{m['agent_grounding_pass_rate_pct']:.1f}%** ({sum(a.passed for a in agent_results)}/{len(agent_results)}) |",
        f"| **Provenance Grounding (Mean)** | **{m['provenance_grounding_mean']:.3f}** |",
        f"| **Tool-to-Text Numerical Grounding (Mean)** | **{m['numerical_grounding_mean']:.3f}** |",
        f"| **Query-Answer Semantic Relevancy (Mean)** | **{m['semantic_relevancy_mean']:.3f}** |",
        f"| **Total Wall Time** | {m['total_wall_time_s']:.2f}s |",
        f"| **Estimated API Cost (USD)** | `${m['total_estimated_cost_usd']:.6f}` *(Free Tier: `$0.00`)* |",
        "",
        "## 1. Self-Supervised Retrieval Probes (Zero LLM Tokens)",
        "",
        "| Probe ID | Modality | Target Source | Hit Rank | MRR | Status | Latency |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in retrieval_results:
        icon = "PASS" if r.passed else "FAIL"
        rank_label = str(r.hit_rank) if r.hit_rank is not None else "Miss"
        md_lines.append(
            f"| `{r.probe_id}` | `{r.modality}` | `{r.source_file}` | {rank_label} | "
            f"{r.reciprocal_rank:.2f} | **{icon}** | {r.latency_s:.3f}s |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Metamorphic Spatial Monotonicity Tests (Zero LLM Tokens)",
            "",
            "| Test ID | Layer Name | Global Hits | Sub-BBox Hits | Invariant (`Filtered <= Global`) | Latency |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for mt in monotonicity_results:
        icon = "PASS" if mt.passed else "FAIL"
        md_lines.append(
            f"| `{mt.test_id}` | `{mt.layer_name}` | {mt.global_hits} | {mt.filtered_hits} | "
            f"**{icon}** | {mt.latency_s:.3f}s |"
        )

    md_lines.extend(
        [
            "",
            "## 3. End-to-End Agent Grounding & Provenance Probes",
            "",
            "| Test ID | Probe Type | Status | Provenance | Numerical | Semantic Rel. | Latency | Retrieved Sources |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for a in agent_results:
        icon = "PASS" if a.passed else "FAIL"
        srcs = ", ".join(f"`{s}`" for s in a.retrieved_sources) or "None"
        md_lines.append(
            f"| `{a.test_id}` | `{a.probe_type}` | **{icon}** | {a.provenance_score:.2f} | "
            f"{a.numerical_grounding_score:.2f} | {a.semantic_relevancy:.2f} | {a.latency_s:.2f}s | {srcs} |"
        )

    report_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nReference-free evaluation reports saved to '{report_md_path}' and '{report_json_path}'.", flush=True)
    return summary


if __name__ == "__main__":
    run_reference_free_benchmark()
