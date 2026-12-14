"""Avaliação automatizada end-to-end (CPU/GPU) de Pass Rate, Answer Correctness, Hybrid Score, Relevancy e FinOps."""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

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
    GPU_NAME = "CPU Only (PyTorch ausente)"

PRICE_INPUT_PER_1M = 0.15
PRICE_OUTPUT_PER_1M = 0.60


class JudgeVerdict(BaseModel):
    """Saída estruturada do LLM-as-a-Judge."""

    correctness_score: float = Field(ge=0.0, le=1.0, description="Fidelidade factual ao ground_truth (0 a 1).")
    relevancy_score: float = Field(ge=0.0, le=1.0, description="Aderência direta à pergunta (0 a 1).")
    rationale: str = Field(description="Justificativa técnica curta.")


@dataclass
class QueryEvalResult:
    query_id: str
    question: str
    category: str
    passed: bool
    answer_correctness: float
    hybrid_score: float
    relevancy: float
    latency_s: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    retrieved_sources: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    rationale: str = ""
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


class LocalOrApiEmbedder:
    """Usa SentenceTransformer em GPU/CPU se instalado; caso contrário usa GeminiClient."""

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


def _evaluate_with_judge(
    gemini_client: Any,
    question: str,
    ground_truth: str,
    answer: str,
) -> tuple[float, float, str, int, int]:
    """Avalia Answer Correctness e Relevancy via GeminiClient controlado por rate-limiter."""
    if not answer.strip():
        return 0.0, 0.0, "Resposta vazia produzida pelo sistema.", 0, 0

    prompt = (
        "Você é um avaliador técnico rigoroso de sistemas RAG Geoespaciais.\n"
        "Compare a RESPOSTA DO SISTEMA com o GABARITO DE REFERÊNCIA para a PERGUNTA.\n"
        "Retorne JSON com correctness_score (0.0 a 1.0), relevancy_score (0.0 a 1.0) e rationale.\n\n"
        f"PERGUNTA: {question}\n"
        f"GABARITO DE REFERÊNCIA: {ground_truth}\n"
        f"RESPOSTA DO SISTEMA: {answer}\n"
    )
    try:
        verdict, in_tok, out_tok = gemini_client.generate_structured(
            prompt=prompt,
            response_schema=JudgeVerdict,
            temperature=0.0,
        )
        return verdict.correctness_score, verdict.relevancy_score, verdict.rationale, in_tok, out_tok
    except Exception as exc:
        return 0.0, 0.0, f"Erro no Judge ({type(exc).__name__}): {exc}", _estimate_tokens(prompt), 0


def _resolve_runtime_components():
    """Reutiliza instância ativa de webgis_app se já estiver carregada no processo, ou inicializa via src/."""
    loaded_webgis = sys.modules.get("webgis_app")
    if loaded_webgis is not None and hasattr(loaded_webgis, "geo_agent"):
        return loaded_webgis.geo_agent, loaded_webgis.gemini_client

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
    return geo_agent, gemini_client


def run_benchmark(
    dataset_path: str | Path = Path("evals/golden_dataset.json"),
    report_md_path: str | Path = Path("logs/eval_report.md"),
    report_json_path: str | Path = Path("logs/eval_results.json"),
    rpm_pause_s: float = 2.0,
) -> dict[str, Any]:
    """Executa o benchmark completo end-to-end usando o GeoAgenticRAG real."""
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Arquivo de dataset de avaliação não encontrado: '{dataset_path}'.")

    report_md_path = Path(report_md_path)
    report_json_path = Path(report_json_path)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    geo_agent, gemini_client = _resolve_runtime_components()
    embedder = LocalOrApiEmbedder(gemini_client=gemini_client)
    print(f"⚙️ Hardware ativo: {DEVICE.upper()} ({GPU_NAME}) | Embedder Relevancy: {embedder.backend_label}", flush=True)

    results: list[QueryEvalResult] = []
    t_suite_start = time.perf_counter()

    for idx, item in enumerate(dataset):
        qid = item["id"]
        question = item["question"]
        ground_truth = item["ground_truth"]
        expected_facts = [_norm(f) for f in item.get("expected_facts", [])]
        expected_sources = [s.lower() for s in item.get("expected_sources", [])]
        is_oos = bool(item.get("out_of_scope", False))

        t0 = time.perf_counter()
        err_msg: str | None = None
        answer = ""
        tools_used: list[str] = []
        captured_sources: list[str] = []
        vss_scores: list[float] = []
        bm25_scores: list[float] = []

        try:
            res = geo_agent.ask(question)
            answer = str(res.get("answer", ""))
            tools_used = [step["tool"] for step in res.get("tool_trace", [])]
            captured_sources = list(res.get("retrieved_sources", []))

            for step in res.get("tool_trace", []):
                out = step.get("output") or {}
                for hit in out.get("results", []):
                    if isinstance(hit.get("vec_score"), (int, float)):
                        vss_scores.append(float(hit["vec_score"]))
                    if isinstance(hit.get("bm25_score"), (int, float)):
                        bm25_scores.append(float(hit["bm25_score"]))
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"❌ Erro em {qid}: {err_msg}", flush=True)

        latency_s = time.perf_counter() - t0

        norm_ans = _norm(answer)
        fact_hits = sum(1 for f in expected_facts if f in norm_ans)
        fact_recall = (fact_hits / len(expected_facts)) if expected_facts else 1.0

        judge_ac, judge_rel, rationale, j_in, j_out = _evaluate_with_judge(
            gemini_client, question, ground_truth, answer
        )
        answer_correctness = round(0.6 * judge_ac + 0.4 * fact_recall, 4)

        if is_oos:
            # Em consultas fora de escopo, o agente consulta o catálogo para validar domínio e abstém-se
            hybrid_score = 1.0 if (err_msg is None and answer_correctness >= 0.65) else 0.0
        else:
            norm_captured = [s.lower() for s in captured_sources]
            src_hits = sum(1 for es in expected_sources if any(es in cs for cs in norm_captured))
            src_recall = (src_hits / len(expected_sources)) if expected_sources else (1.0 if captured_sources else 0.0)
            mean_vss = float(np.mean(vss_scores)) if vss_scores else src_recall
            mean_bm25 = float(np.mean([s / (1.0 + s) for s in bm25_scores if s > 0])) if bm25_scores else src_recall
            hybrid_score = round(0.40 * src_recall + 0.35 * mean_vss + 0.25 * mean_bm25, 4)

        cos_rel = max(0.0, _cosine_similarity(embedder.embed(question), embedder.embed(answer))) if answer else 0.0
        relevancy = round(0.5 * cos_rel + 0.5 * judge_rel, 4)

        agent_in = _estimate_tokens(question) + 650
        agent_out = _estimate_tokens(answer)
        total_in = agent_in + j_in
        total_out = agent_out + j_out
        cost_usd = round((total_in / 1e6) * PRICE_INPUT_PER_1M + (total_out / 1e6) * PRICE_OUTPUT_PER_1M, 6)

        if is_oos:
            passed = (err_msg is None) and (answer_correctness >= 0.65)
        else:
            passed = (err_msg is None) and (answer_correctness >= 0.65) and (relevancy >= 0.60)

        results.append(
            QueryEvalResult(
                query_id=qid,
                question=question,
                category=item.get("category", "general"),
                passed=passed,
                answer_correctness=answer_correctness,
                hybrid_score=hybrid_score,
                relevancy=relevancy,
                latency_s=round(latency_s, 3),
                input_tokens=total_in,
                output_tokens=total_out,
                estimated_cost_usd=cost_usd,
                retrieved_sources=captured_sources,
                tools_used=tools_used,
                rationale=rationale,
                error=err_msg,
            )
        )
        print(
            f"[{idx + 1}/{len(dataset)}] {qid} | Pass={passed} | AC={answer_correctness:.2f} | "
            f"HS={hybrid_score:.2f} | Rel={relevancy:.2f} | {latency_s:.2f}s",
            flush=True,
        )
        if idx < len(dataset) - 1 and rpm_pause_s > 0:
            time.sleep(rpm_pause_s)

    total_wall_s = time.perf_counter() - t_suite_start
    n = max(1, len(results))
    latencies = [r.latency_s for r in results]
    p95_latency = sorted(latencies)[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)]

    summary = {
        "hardware": {"device": DEVICE, "accelerator": GPU_NAME, "embedder": embedder.backend_label},
        "metrics": {
            "pass_rate_pct": round(100.0 * sum(1 for r in results if r.passed) / n, 2),
            "answer_correctness_mean": round(statistics.mean(r.answer_correctness for r in results), 4),
            "hybrid_score_mean": round(statistics.mean(r.hybrid_score for r in results), 4),
            "relevancy_mean": round(statistics.mean(r.relevancy for r in results), 4),
            "latency_mean_s": round(statistics.mean(latencies), 3),
            "latency_p95_s": round(p95_latency, 3),
            "throughput_qpm": round((len(results) / max(total_wall_s, 1e-6)) * 60.0, 2),
            "total_input_tokens": sum(r.input_tokens for r in results),
            "total_output_tokens": sum(r.output_tokens for r in results),
            "total_estimated_cost_usd": round(sum(r.estimated_cost_usd for r in results), 6),
        },
        "results": [asdict(r) for r in results],
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    m = summary["metrics"]
    md_lines =[
"# Evaluation Report — GeoAgentic-RAG",
"",
f"- Detected Hardware: {DEVICE.upper()} ({GPU_NAME})",
f"- Embeddings Backend (Relevancy): {embedder.backend_label}",
"",
"## Consolidated Summary",
"",
"| Metric | Value |",
"| :--- | :--- |",
f"| Pass Rate (PR) | {m['pass_rate_pct']:.1f}% ({sum(r.passed for r in results)}/{len(results)}) |",
f"| Answer Correctness (AC) | {m['answer_correctness_mean']:.3f} |",
f"| Hybrid Score (HS) | {m['hybrid_score_mean']:.3f} |",
f"| Relevancy | {m['relevancy_mean']:.3f} |",
f"| Average Latency / P95 | {m['latency_mean_s']:.2f}s / {m['latency_p95_s']:.2f}s |",
f"| Throughput | {m['throughput_qpm']:.2f} queries/min |",
f"| Tokens (Input / Output) | {m['total_input_tokens']} / {m['total_output_tokens']} |",
f"| Equivalent API Cost (USD) | ${m['total_estimated_cost_usd']:.6f} (Free Tier: $0.00) |",
"",
"## Per-Query Breakdown",
"",
"| ID | Category | Pass | AC | HS | Relevancy | Latency | Cost (USD) | Retrieved Sources |",
"| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
]

    for r in results:
        status_icon = "✅" if r.passed else "❌"
        srcs = ", ".join(f"`{s}`" for s in r.retrieved_sources) or "—"
        md_lines.append(
            f"| `{r.query_id}` | {r.category} | {status_icon} | {r.answer_correctness:.2f} | "
            f"{r.hybrid_score:.2f} | {r.relevancy:.2f} | {r.latency_s:.2f}s | `${r.estimated_cost_usd:.5f}` | {srcs} |"
        )

    report_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n✅ Relatórios salvos em '{report_md_path}' e '{report_json_path}'.", flush=True)
    return summary


if __name__ == "__main__":
    run_benchmark()
