# Reference-Free Evaluation Report — GeoAgentic-RAG

- **Detected Hardware:** `CUDA` (Tesla T4)
- **Semantic Embedder:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (CUDA)`
- **Evaluation Mode:** Reference-Free (Self-Supervised Retrieval, Metamorphic Spatial Invariants & Tool-to-Text Grounding)

## Executive Summary

| Metric | Value |
| :--- | :--- |
| **Self-Supervised Recall@5** | **0.800** (4/5) |
| **Self-Supervised MRR** | **0.640** |
| **Spatial Monotonicity Invariant** | **1.000** (6/6) |
| **Agent Grounding Pass Rate** | **100.0%** (3/3) |
| **Provenance Grounding (Mean)** | **1.000** |
| **Tool-to-Text Numerical Grounding (Mean)** | **1.000** |
| **Query-Answer Semantic Relevancy (Mean)** | **0.647** |
| **Total Wall Time** | 78.60s |
| **Estimated API Cost (USD)** | `$0.000960` *(Free Tier: `$0.00`)* |

## 1. Self-Supervised Retrieval Probes (Zero LLM Tokens)

| Probe ID | Modality | Target Source | Hit Rank | MRR | Status | Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `RET_01` | `pdf_table` | `Relatorio_Caruaru_PE_2025.pdf` | 1 | 1.00 | **PASS** | 0.353s |
| `RET_02` | `pdf_text` | `Relatorio_Caruaru_PE_2025.pdf` | 5 | 0.20 | **PASS** | 0.273s |
| `RET_03` | `pdf_text` | `Relatorio_Caruaru_PE_2025.pdf` | Miss | 0.00 | **FAIL** | 0.334s |
| `RET_04` | `vector_feature` | `Base_dados.gpkg` | 1 | 1.00 | **PASS** | 4.160s |
| `RET_05` | `vector_feature` | `Base_dados.gpkg` | 1 | 1.00 | **PASS** | 3.607s |

## 2. Metamorphic Spatial Monotonicity Tests (Zero LLM Tokens)

| Test ID | Layer Name | Global Hits | Sub-BBox Hits | Invariant (`Filtered <= Global`) | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `MONO_01` | `Relatorio_Caruaru_PE_2025` | 20 | 0 | **PASS** | 1.077s |
| `MONO_02` | `Areas_interesse` | 9 | 3 | **PASS** | 8.305s |
| `MONO_03` | `Estados_Brasil` | 20 | 18 | **PASS** | 7.054s |
| `MONO_04` | `LimitesBrasilMultiEscala_2016` | 20 | 20 | **PASS** | 7.205s |
| `MONO_05` | `Pontos_de_campo` | 20 | 5 | **PASS** | 6.719s |
| `MONO_06` | `perigo` | 20 | 14 | **PASS** | 0.481s |

## 3. End-to-End Agent Grounding & Provenance Probes

| Test ID | Probe Type | Status | Provenance | Numerical | Semantic Rel. | Latency | Retrieved Sources |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `AGT_01_GEOPROC_SUMMARY` | `tool_to_text_grounding` | **PASS** | 1.00 | 1.00 | 0.65 | 16.63s | `Base_dados.gpkg` |
| `AGT_02_DOCUMENT_PROVENANCE` | `provenance_grounding` | **PASS** | 1.00 | 1.00 | 0.64 | 9.78s | `Relatorio_Caruaru_PE_2025.pdf` |
| `AGT_03_OOB_SPATIAL_ABSTENTION` | `spatial_abstention` | **PASS** | 1.00 | 1.00 | 0.65 | 7.47s | None |