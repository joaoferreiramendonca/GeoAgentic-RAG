# Relatório de Avaliação — GeoAgentic-RAG

- **Hardware Detectado:** `CUDA` (Tesla T4)
- **Backend de Embeddings (Relevancy):** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (CUDA)`

## Resumo Consolidado

| Métrica | Valor |
| :--- | :--- |
| **Pass Rate (PR)** | **100.0%** (12/12) |
| **Answer Correctness (AC)** | **0.952** |
| **Hybrid Score (HS)** | **0.801** |
| **Relevancy** | **0.847** |
| **Latência Média / P95** | 43.04s / 72.79s |
| **Throughput** | 1.04 queries/min |
| **Tokens (Input / Output)** | 15715 / 5020 |
| **Custo Equivalente API (USD)** | `$0.005369` *(Free Tier: `$0.00`)* |

## Detalhamento por Consulta

| ID | Categoria | Pass | AC | HS | Relevancy | Latência | Custo (USD) | Fontes Recuperadas |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Q01_SETORES_RISCO_GERAL` | spatial_hybrid | ✅ | 0.91 | 0.75 | 0.84 | 59.84s | `$0.00050` | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q02_RELATORIO_PROCESSOS_GEODINAMICOS` | document_rag | ✅ | 1.00 | 0.94 | 0.91 | 41.39s | `$0.00052` | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q03_GEOPROC_AREA_ESTUDO_E_SETORES` | geoprocessing | ✅ | 1.00 | 0.53 | 0.86 | 52.57s | `$0.00037` | `Relatorio_Caruaru_PE_2025.pdf`, `Base_dados.gpkg` |
| `Q04_GEOPROC_CONTAGEM_POR_CLASSE` | geoprocessing | ✅ | 1.00 | 0.53 | 0.84 | 22.69s | `$0.00040` | `Base_dados.gpkg` |
| `Q05_BBOX_SETORES_CENTRO_CARUARU` | bbox_filter | ✅ | 1.00 | 0.48 | 0.90 | 58.51s | `$0.00041` | `Base_dados.gpkg`, `Relatorio_Caruaru_PE_2025.pdf`, `Pontos_de_campo.shp` |
| `Q06_BBOX_PONTOS_DE_CAMPO` | bbox_filter | ✅ | 1.00 | 0.89 | 0.87 | 72.79s | `$0.00068` | `Base_dados.gpkg`, `Pontos_de_campo.shp` |
| `Q07_VLM_INSPECAO_FOTOS_SETOR_10` | visual_vlm | ✅ | 1.00 | 0.93 | 0.89 | 61.54s | `$0.00045` | `Relatorio_Caruaru_PE_2025.pdf`, `Pontos_de_campo.shp` |
| `Q08_VLM_EVIDENCIAS_CAMPO_SETOR_1` | visual_vlm | ✅ | 1.00 | 0.73 | 0.83 | 50.89s | `$0.00065` | `Pontos_de_campo.shp` |
| `Q09_RECOMENDACOES_MITIGACAO_SGB` | document_rag | ✅ | 0.71 | 0.93 | 0.80 | 54.84s | `$0.00056` | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q10_OOD_FORA_ESCOPO_EUA` | guardrail | ✅ | 0.80 | 1.00 | 0.72 | 9.46s | `$0.00026` | `Base_dados.gpkg`, `Relatorio_Caruaru_PE_2025.pdf` |
| `Q11_OOD_FORA_ESCOPO_EUROPA` | guardrail | ✅ | 1.00 | 1.00 | 0.85 | 13.69s | `$0.00030` | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q12_GUARDRAIL_CAMADA_INEXISTENTE` | guardrail | ✅ | 1.00 | 0.91 | 0.86 | 18.32s | `$0.00027` | `Relatorio_Caruaru_PE_2025.pdf` |