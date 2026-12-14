"""GeoAgentic-RAG multi-agent orchestrator implemented with LangGraph and Gemini."""

from __future__ import annotations

import json
import logging
from typing import Any, TypedDict

from google.genai import types
from langgraph.graph import END, START, StateGraph

from .config import GeoAgenticConfig
from .gemini_client import GeminiClient
from .tools import GeoAgentToolkit

logger = logging.getLogger(__name__)


SYSTEM_PROMPT_GEOAGENTIC = """Você é o núcleo multiagente do framework **GeoAgentic-RAG**, integrando:
1. **Task Plan & Decompose Agent:** Decompõe perguntas geoespaciais complexas em etapas atômicas (recuperação semântico-espacial -> geoprocessamento topológico/métrico -> inspeção visual VLM).
2. **Spatial Retrieve Agent:** Usa `hybrid_spatial_search` no DuckDB (WGS84 / EPSG:4326) combinando vetores, BM25, identificadores exatos e filtros espaciais.
3. **Spatial Analysis Agent:** Usa `geoprocess_spatial_data` (GeoPandas/Shapely) para sumarização estatística (`summary`), buffers métricos, intersecções, subtrações topológicas (`difference`) e distâncias.
4. **Vision Sense Agent:** Usa `inspect_visual_media` quando resultados retornarem fotografias de campo, figuras de PDFs ou miniaturas de GeoTIFFs (`media_paths`) relevantes para evidências visuais.

Diretrizes obrigatórias:
- **Passo 1 (Descoberta e Roteamento):** Comece chamando `hybrid_spatial_search`. Se a pergunta mencionar identificadores numéricos ou códigos (ex.: número de setor, ponto ou código de foto), passe-os também em `exact_terms`.
- **Guarda de Escopo e Camadas (Sem Retentativas Inúteis):** Inspecione imediatamente o `catalog_overview` retornado pela primeira busca.
  - Se a região geográfica solicitada não estiver coberta pelas envoltórias (`bbox_wgs84`) e documentos do `catalog_overview`, abstenha-se imediatamente na primeira frase sem chamar novas ferramentas.
  - **Nunca** chame `geoprocess_spatial_data` com um nome de camada que não exista literalmente em `catalog_overview` (exceto strings WKT válidas). Se o usuário citar uma camada inexistente ou malformada, recuse a operação imediatamente e liste apenas as camadas válidas presentes no `catalog_overview`.
- **Refinamento por Camada:** Se a primeira busca retornar documentos de outra modalidade mas você precisar de atributos/fotos de uma camada específica listada no `catalog_overview`, faça uma busca direcionada passando `layer_filter='<layer_name>'` e `exact_terms=[...]`.
- **Estatísticas e Áreas:** Para contagens totais, áreas ou distribuições por atributo de uma camada vetorial, use `geoprocess_spatial_data(operation='summary', layer_a='<layer_name>')`.
- **Inspeção Visual Enxuta:** Quando a pergunta pedir evidências visuais ou fotografias de campo, inspecione a fotografia principal (`media_paths[0]`) do registro correspondente ao identificador solicitado; não inspecione fotos de outros setores/registros.
- Responda em Português técnico objetivo, citando fontes, coordenadas WGS84, métricas calculadas (m²/km²/m) e observações visuais.
"""


class GeoAgentState(TypedDict):
    """Shared state between the nodes of the GeoAgentic-RAG graph."""

    question: str
    contents: list[types.Content]
    iteration: int
    max_iterations: int
    pending_tool_calls: list[dict[str, Any]]
    discovered_media: list[str]
    inspected_media: list[str]
    retrieved_doc_ids: list[str]
    retrieved_sources: list[str]
    source_pages: dict[str, list[int]]
    tool_trace: list[dict[str, Any]]
    last_error: str | None
    final_answer: str


def _extract_provenance(
    output: dict[str, Any],
    doc_ids: list[str],
    sources: list[str],
    source_pages: dict[str, list[int]],
) -> None:
    """Collects doc_ids, source files, and pages from the records actually returned."""
    for hit in output.get("results", []):
        if not isinstance(hit, dict):
            continue
        did = hit.get("doc_id")
        if isinstance(did, str) and did and did not in doc_ids:
            doc_ids.append(did)
        src = hit.get("source_file")
        if isinstance(src, str) and src:
            if src not in sources:
                sources.append(src)
            meta = hit.get("metadata") or {}
            page = meta.get("page")
            if isinstance(page, int) and page > 0:
                pages_list = source_pages.setdefault(src, [])
                if page not in pages_list:
                    pages_list.append(page)


def _compact_older_tool_contents(contents: list[types.Content]) -> list[types.Content]:
    """Compacts old tool responses in the history to avoid excessive token accumulation."""
    if len(contents) <= 3:
        return contents

    compacted: list[types.Content] = []
    cutoff = len(contents) - 2
    for idx, item in enumerate(contents):
        if idx >= cutoff or not item.parts:
            compacted.append(item)
            continue

        new_parts: list[types.Part] = []
        changed = False
        for part in item.parts:
            fn_resp = getattr(part, "function_response", None)
            if fn_resp and getattr(fn_resp, "name", "") == "hybrid_spatial_search":
                res_dict = (fn_resp.response or {}).get("result") or {}
                slim_results = [
                    {
                        "doc_id": r.get("doc_id"),
                        "source_file": r.get("source_file"),
                        "layer_name": r.get("layer_name"),
                        "title": r.get("title"),
                        "media_paths": (r.get("media_paths") or [])[:1],
                    }
                    for r in (res_dict.get("results") or [])[:3]
                ]
                slim_payload = {
                    "status": res_dict.get("status", "success"),
                    "num_hits": res_dict.get("num_hits", 0),
                    "results": slim_results,
                }
                new_parts.append(
                    types.Part.from_function_response(
                        name="hybrid_spatial_search",
                        response={"result": slim_payload},
                    )
                )
                changed = True
            else:
                new_parts.append(part)

        if changed:
            compacted.append(types.Content(role=item.role, parts=new_parts))
        else:
            compacted.append(item)
    return compacted


class GeoAgenticRAG:
    """LangGraph graph with multi-hop planning, multimodal routing, and Self-Reflection."""

    def __init__(
        self,
        config: GeoAgenticConfig,
        gemini_client: GeminiClient,
        toolkit: GeoAgentToolkit,
    ) -> None:
        self.config = config
        self.gemini = gemini_client
        self.toolkit = toolkit
        self.gemini_tools = toolkit.get_gemini_tools()
        self.graph = self._build_graph()

    def _plan_and_route_node(self, state: GeoAgentState) -> dict[str, Any]:
        iteration = state["iteration"] + 1
        logger.info("[GeoAgentic-RAG] Iteration %d/%d — Planning and Routing...", iteration, state["max_iterations"])

        use_tools = self.gemini_tools if iteration <= state["max_iterations"] else None
        prompt_contents = _compact_older_tool_contents(state["contents"]) if iteration >= 3 else state["contents"]

        response = self.gemini.generate_agent_step(
            contents=prompt_contents,
            system_instruction=SYSTEM_PROMPT_GEOAGENTIC,
            tools=use_tools,
            temperature=0.1,
        )

        candidate = response.candidates[0]
        model_content = candidate.content
        updated_contents = [*prompt_contents, model_content]

        calls: list[dict[str, Any]] = []
        if response.function_calls and iteration <= state["max_iterations"]:
            for fc in response.function_calls:
                calls.append({"name": fc.name, "args": dict(fc.args or {})})

        final_text = ""
        if not calls:
            final_text = (response.text or "").strip()

        return {
            "contents": updated_contents,
            "iteration": iteration,
            "pending_tool_calls": calls,
            "final_answer": final_text,
        }

    def _execute_tools_node(self, state: GeoAgentState) -> dict[str, Any]:
        response_parts: list[types.Part] = []
        trace = list(state["tool_trace"])
        discovered = list(state["discovered_media"])
        inspected = list(state["inspected_media"])
        doc_ids = list(state["retrieved_doc_ids"])
        sources = list(state["retrieved_sources"])
        source_pages = {k: list(v) for k, v in state["source_pages"].items()}
        last_error: str | None = None

        for call in state["pending_tool_calls"]:
            name = call["name"]
            args = call["args"]
            logger.info("[Tool Execution] %s(%s)", name, json.dumps(args, ensure_ascii=False))

            output = self.toolkit.dispatch(name, args)
            if output.get("status") == "error":
                last_error = str(output.get("message", "Unknown error in the tool."))

            if name == "hybrid_spatial_search" and output.get("status") == "success":
                _extract_provenance(output, doc_ids, sources, source_pages)
                # Collects only the main media from the first 2 ranked hits to avoid an explosion of VLM calls
                for hit in (output.get("results") or [])[:2]:
                    for m_path in (hit.get("media_paths") or [])[:1]:
                        if m_path not in discovered:
                            discovered.append(m_path)
            elif name == "geoprocess_spatial_data":
                gen_map = output.get("generated_map_path")
                if gen_map and gen_map not in discovered:
                    discovered.append(gen_map)
            elif name == "inspect_visual_media":
                img_p = args.get("image_path")
                if img_p and img_p not in inspected:
                    inspected.append(img_p)

            trace.append(
                {
                    "iteration": state["iteration"],
                    "tool": name,
                    "args": args,
                    "status": output.get("status"),
                    "output": output if name == "hybrid_spatial_search" else {"status": output.get("status")},
                }
            )
            response_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={"result": output},
                )
            )

        user_tool_content = types.Content(role="user", parts=response_parts)
        return {
            "contents": [*state["contents"], user_tool_content],
            "pending_tool_calls": [],
            "discovered_media": discovered,
            "inspected_media": inspected,
            "retrieved_doc_ids": doc_ids,
            "retrieved_sources": sources,
            "source_pages": source_pages,
            "tool_trace": trace,
            "last_error": last_error,
        }

    def _self_reflection_gate(self, state: GeoAgentState) -> str:
        if state["pending_tool_calls"]:
            return "execute_tools"

        if state["iteration"] >= state["max_iterations"]:
            return "finalize"

        if state["last_error"]:
            return "reflect_retry"

        # Triggers visual verification only if no media has been inspected yet
        if not state["inspected_media"] and state["discovered_media"]:
            q_lower = state["question"].lower()
            visual_cues = (
                "mapa", "imagem", "figura", "raster", "distribuição",
                "visual", "legenda", "padrão", "foto", "fotografia", "evidência",
            )
            if any(cue in q_lower for cue in visual_cues):
                return "reflect_visual"

        return "finalize"

    def _inject_reflection_node(self, state: GeoAgentState) -> dict[str, Any]:
        if state["last_error"]:
            msg = (
                f"[Self-Reflection / Error Recovery]: A ferramenta anterior retornou: '{state['last_error']}'. "
                "Se a camada ou parâmetro solicitado pelo usuário não existir no catálogo informado, "
                "não tente novamente e responda recusando com base no catálogo válido."
            )
        else:
            primary_media = state["discovered_media"][0]
            msg = (
                f"[Self-Reflection / Vision Sense Check]: Inspecione a imagem principal recuperada "
                f"('{primary_media}') via `inspect_visual_media` antes de redigir a resposta final."
            )

        reflection_content = types.Content(role="user", parts=[types.Part.from_text(text=msg)])
        return {
            "contents": [*state["contents"], reflection_content],
            "last_error": None,
        }

    def _finalize_node(self, state: GeoAgentState) -> dict[str, Any]:
        if state["final_answer"]:
            return {}

        force_msg = types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text="Limite de passos atingido. Sintetize agora a resposta final em Português "
                    "com base estrita nas evidências já recuperadas."
                )
            ],
        )
        response = self.gemini.generate_agent_step(
            contents=[*state["contents"], force_msg],
            system_instruction=SYSTEM_PROMPT_GEOAGENTIC,
            tools=None,
            temperature=0.1,
        )
        return {"final_answer": (response.text or "").strip()}

    def _build_graph(self):
        workflow = StateGraph(GeoAgentState)

        workflow.add_node("plan_and_route", self._plan_and_route_node)
        workflow.add_node("execute_tools", self._execute_tools_node)
        workflow.add_node("inject_reflection", self._inject_reflection_node)
        workflow.add_node("finalize", self._finalize_node)

        workflow.add_edge(START, "plan_and_route")
        workflow.add_conditional_edges(
            "plan_and_route",
            self._self_reflection_gate,
            {
                "execute_tools": "execute_tools",
                "reflect_retry": "inject_reflection",
                "reflect_visual": "inject_reflection",
                "finalize": "finalize",
            },
        )
        workflow.add_edge("execute_tools", "plan_and_route")
        workflow.add_edge("inject_reflection", "plan_and_route")
        workflow.add_edge("finalize", END)

        return workflow.compile()

    def ask(self, question: str) -> dict[str, Any]:
        initial_state: GeoAgentState = {
            "question": question,
            "contents": [types.Content(role="user", parts=[types.Part.from_text(text=question)])],
            "iteration": 0,
            "max_iterations": self.config.max_agent_iterations,
            "pending_tool_calls": [],
            "discovered_media": [],
            "inspected_media": [],
            "retrieved_doc_ids": [],
            "retrieved_sources": [],
            "source_pages": {},
            "tool_trace": [],
            "last_error": None,
            "final_answer": "",
        }

        final_state = self.graph.invoke(
            initial_state,
            config={"recursion_limit": self.config.langgraph_recursion_limit},
        )

        return {
            "question": question,
            "answer": final_state["final_answer"],
            "iterations_used": final_state["iteration"],
            "tool_trace": final_state["tool_trace"],
            "discovered_media": final_state["discovered_media"],
            "inspected_media": final_state["inspected_media"],
            "retrieved_doc_ids": final_state["retrieved_doc_ids"],
            "retrieved_sources": final_state["retrieved_sources"],
            "source_pages": final_state["source_pages"],
            "gemini_api_calls_total": self.gemini.rate_limiter.total_calls,
        }
