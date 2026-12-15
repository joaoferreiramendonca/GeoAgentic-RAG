# GeoAgentic-RAG

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![DuckDB Spatial](https://img.shields.io/badge/DuckDB-Spatial%20%2B%20VSS%20%2B%20FTS-FFF000?logo=duckdb&logoColor=black)
![Gemini](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash-4285F4?logo=google&logoColor=white)
![Eval Pass Rate](https://img.shields.io/badge/Golden%20Eval%20Pass%20Rate-100%25%20(12%2F12)-brightgreen)
![Spatial Invariant](https://img.shields.io/badge/Spatial%20Monotonicity-1.000%20(6%2F6)-success)

**Geração Aumentada por Recuperação (RAG) Geoespacial Multimodal com DuckDB Spatial, Google Gemini (`gemini-2.5-flash`), WebGIS Interativo e Telemetria LLMOps.**

O **GeoAgentic-RAG** é um assistente geoespacial agêntico de ponta a ponta projetado para indexar, consultar e cruzar conjuntos de dados geocientíficos e de risco urbano heterogêneos — incluindo camadas vetoriais (`.shp`, `.gpkg`), metadados de rasters (`.tif`), relatórios técnicos e tabelas em PDF vetorizado, além de fotografias de campo georreferenciadas — dentro de um único banco de dados embarcado **DuckDB Spatial** e de uma interface **WebGIS interativa (Leaflet + Flask + Waitress)**.

---

## Principais Recursos

* **Armazenamento Geoespacial Multimodal Unificado (`DuckDB Spatial`):** Armazena geometrias vetoriais (`WGS84 / EPSG:4326`), pegadas espaciais de rasters, trechos de texto de PDFs, tabelas extraídas e caminhos de fotografias de campo em um único arquivo `.duckdb`, com recuperação híbrida semântica (`gemini-embedding-001`), lexical e topológica.
* **Orquestração Agêntica com Uso de Ferramentas (`gemini-2.5-flash`):** Seleciona e encadeia ferramentas geoespaciais de forma autônoma — busca híbrida semântico-topológica (interseção via `aoi_wkt`), geoprocessamento espacial, agregação de atributos e inspeção visual via Modelo de Visão e Linguagem (VLM) das fotografias de campo — gerando respostas com citações estruturadas de fontes e páginas.
* **Interface WebGIS Interativa (`webgis_app.py`):**
  * **Rotulagem Dinâmica de Feições:** Barra de controle no mapa (`🏷️ Label`) com suporte a rótulos compostos automáticos (`Auto (Setor + Bairro)`), identificadores/códigos ou qualquer coluna de atributo descoberta dinamicamente nas camadas indexadas, além de modos de exibição (`Sempre visível`, `Zoom ≥ 14`, `Só destaque RAG`).
  * **Consultas Espaciais por Bounding Box (BBox):** Clique em qualquer feição do mapa para inspecionar seus atributos e miniaturas das fotos de campo, capturar seu retângulo envolvente (`xmin,ymin,xmax,ymax`) e restringir topologicamente a busca do agente RAG.
  * **Enquadramento Inteligente e Separação de Camadas Macro:** Separa automaticamente camadas regionais/nacionais de referência das camadas locais da área de estudo pela razão de área geométrica e centraliza o zoom nas feições destacadas pelo RAG.
  * **Exportação de Feições Filtradas:** Exportação em um clique das feições espaciais recuperadas pelo RAG para **GeoJSON** (`CRS84`) e **CSV** (incluindo coordenadas dos centroides).
* **LLMOps e Avaliação Automatizada (`src/ops/` e `evals/`):**
  * Controle de idempotência na ingestão de arquivos via hash SHA-256 (`src/ops/idempotency.py`).
  * Registro estruturado de rastros de execução (*traces*) em JSONL (`src/ops/telemetry.py`).
  * Suíte automatizada de benchmark (`evals/run_eval.py`) com suporte a métricas *reference-free* (sem gabarito) e com *golden dataset*, incluindo testes de abstenção espacial fora da área de estudo (*Out-of-Bounds / OOB*).

---

## Pré-requisitos e Chave da Google Gemini API (Compatível com Free Tier)

Para executar o GeoAgentic-RAG, é necessário possuir uma **chave de API do Google Gemini** (`GOOGLE_API_KEY` ou `GEMINI_API_KEY`), que pode ser gerada gratuitamente no [Google AI Studio](https://aistudio.google.com/).

* **Suporte ao Free Tier:** Não é necessário contratar um plano pago para utilizar este projeto. O sistema foi projetado para operar com a **camada gratuita (Free Tier) da Google Gemini API**, contando com cadenciamento preventivo de requisições, controle de RPM e *backoff* exponencial (`src/config.py` e `src/gemini_client.py`) para absorver limites temporários de taxa (`429`) e indisponibilidades momentâneas (`503`) durante a ingestão, consultas interativas e avaliações.

---

## Ingestão de Dados Próprios e Construção do Banco

O repositório permite alimentar o sistema diretamente com seus próprios arquivos documentais e cartográficos:

* **`src/data/`:** Destinada aos documentos técnicos em **PDF vetorizado** (relatórios geológicos, notas técnicas, laudos e tabelas).
* **`src/data/raw/`:** Destinada às camadas e informações **GIS** (`.gpkg`, `.shp` acompanhado de `.shx`/`.dbf`/`.prj` e rasters `.tif`).

Ao executar o `webgis_app.py` (ou `main.py`), o pipeline verifica automaticamente os arquivos presentes nesses diretórios, realiza a curadoria e reprojeção espacial para `WGS84 (EPSG:4326)`, extrai textos, tabelas e mídias associadas, gera os *embeddings* e **constrói o banco de dados DuckDB Spatial a partir dos dados fornecidos pelo usuário**, mantendo controle de idempotência via SHA-256 para evitar reprocessamento duplicado em execuções seguintes.

---

## Estrutura do Projeto

```text
GeoAgentic-RAG/
├── main.py                         # Ponto de entrada CLI e inicialização do conjunto de dados
├── webgis_app.py                   # Interface WebGIS interativa (Leaflet + Flask + Waitress)
├── requirements.txt                # Dependências Python do projeto
├── .env.example                    # Modelo de variáveis de ambiente
├── .gitignore                      # Regras do Git para ignorar .env, DuckDB, logs e binários
├── src/
│   ├── config.py                   # Configurações centrais do RAG, modelos, caminhos e rate-limit
│   ├── gemini_client.py            # Cliente Google GenAI SDK (LLM, VLM, embeddings e backoff)
│   ├── duckdb_store.py             # Esquema DuckDB Spatial, índices vetoriais/FTS e consultas
│   ├── ingestion.py                # Pipeline multimodal (SHP/GPKG, GeoTIFF, PDFs e fotos)
│   ├── tools.py                    # Ferramentas agênticas espaciais, topológicas e visuais
│   ├── agent.py                    # Orquestrador GeoAgenticRAG e sintetizador de citações
│   ├── data/                       # PDFs vetorizados do usuário e subpasta raw/ com dados GIS
│   │   └── raw/                    # Arquivos vetoriais (.gpkg, .shp) e rasters (.tif)
│   └── ops/
│       ├── config.py               # Parâmetros operacionais de telemetria e limiares de avaliação
│       ├── idempotency.py          # Rastreador de deduplicação de arquivos via SHA-256
│       └── telemetry.py            # Registrador de traces de execução em JSONL
├── evals/
│   ├── run_eval.py                 # Executor de avaliação automatizada (reference-free e golden)
│   └── reports/
│       ├── golden_eval_report.md   # Relatório detalhado com gabarito (12 cenários)
│       └── reference_free_report.md # Relatório de invariantes espaciais e grounding
└── scripts/
    └── audit_repo_readiness.py     # Auditoria pré-commit de arquivos, sintaxe AST e segredos
```


---

## 🏗️ Arquitetura do Sistema

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                        WebGIS SPA (Leaflet + Flask + Waitress)               │
│   [Mapa Interativo + Filtro BBox + Exportação GeoJSON/CSV + Chat Assíncrono] │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ REST JSON (/api/ask, /api/layers)
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     GeoAgenticRAG (Google Gemini Tool-Calling)               │
│                 ProactiveRPMThrottle + Structured Traceability               │
└───┬──────────────────────────────────┼───────────────────────────────────┬───┘
    │                                  │                                   │
    ▼                                  ▼                                   ▼
┌─────────────────────────┐  ┌──────────────────────────┐  ┌───────────────────┐
│  hybrid_spatial_search  │  │ geoprocess_spatial_data  │  │ inspect_visual_   │
│  DuckDB 4-Way RRF:      │  │ GeoPandas / Shapely:     │  │ media (VLM):      │
│  • HNSW Cosine (vss)    │  │ • Reprojeção UTM Métrica │  │ • Fotos de Campo  │
│  • BM25 PT-BR (fts)     │  │ • Buffer / Overlay       │  │ • Figuras de PDF  │
│  • Regex Exato (RE2)    │  │ • Agregações / Distância │  │ • Miniaturas TIF  │
│  • WGS84 Spatial        │  └──────────────────────────┘  └───────────────────┘
└───────────┬─────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                 MultimodalIngestionPipeline + dataset_curator                │
│   Deduplicação GIS (.gpkg > .shp > .kml) • PyMuPDF • EXIF GPS • SHA-256      │
└──────────────────────────────────────────────────────────────────────────────┘
```
---

## 📊 Benchmarks e Avaliação Automatizada (LLMOps)

A suíte `evals/run_eval.py` valida o pipeline em dois regimes complementares sobre dados reais de mapeamento de risco geológico (**Caruaru/PE — SGB/CPRM**), executada em GPU **NVIDIA Tesla T4 (`CUDA`)** com avaliador semântico `paraphrase-multilingual-MiniLM-L12-v2`:

### 1. Avaliação End-to-End com *Golden Dataset* (12 Cenários)
Testa busca híbrida, geoprocessamento métrico, filtros por *Bounding Box*, inspeção visual de fotos de campo via VLM e guardrails de abstenção espacial (*Out-of-Bounds*):

| Métrica | Resultado | Observação |
| :--- | :---: | :--- |
| **Pass Rate (PR)** | **100.0%** (12/12) | Aprovação integral em todas as categorias agênticas |
| **Answer Correctness (AC)** | **0.952** | Fidelidade factual em relação ao gabarito técnico |
| **Relevancy Semântica** | **0.847** | Alinhamento semântico entre pergunta e resposta final |
| **Hybrid Score (HS)** | **0.801** | Combinação ponderada de recuperação, citações e resposta |
| **Latência Média / P95** | `43.04s` / `72.79s` | Inclui cadenciamento preventivo (RPM) do Free Tier |
| **Custo Equivalente API** | `$0.0054` *(12 queries)* | **`$0.00` na camada gratuita (Free Tier)** (`15.7k` in / `5.0k` out tokens) |

### 2. Avaliação *Reference-Free* (Invariantes Espaciais e *Grounding*)
Audita o motor de busca sem tokens de LLM e verifica determinismo topológico e ancoragem numérica das respostas:

| Dimensão Avaliada | Métrica | Resultado |
| :--- | :--- | :---: |
| **Recuperação Autossupervisionada** *(Zero LLM)* | **Recall@5 / MRR** | **0.800** (4/5) / **0.640** |
| **Invariante Metamórfico Espacial** *(Zero LLM)* | **Monotonicidade (`Sub-BBox <= Global`)** | **1.000** (6/6) |
| **Grounding de Proveniência e Números** | **Provenance / Numerical Grounding** | **1.000** / **1.000** (3/3) |
| **Eficiência da Suíte** | **Tempo Total / Custo Equivalente** | `78.60s` / `$0.00096` (`$0.00` Free Tier) |

<details>
<summary><strong>🔍 Ver detalhamento completo por consulta e sondas de teste (Clique para expandir)</strong></summary>

#### Detalhamento — Golden Dataset (`Q01` a `Q12`)

| ID | Categoria | Pass | AC | HS | Relevancy | Latência | Fontes Recuperadas |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Q01_SETORES_RISCO_GERAL` | `spatial_hybrid` | ✅ | 0.91 | 0.75 | 0.84 | 59.84s | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q02_RELATORIO_PROCESSOS_GEODINAMICOS` | `document_rag` | ✅ | 1.00 | 0.94 | 0.91 | 41.39s | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q03_GEOPROC_AREA_ESTUDO_E_SETORES` | `geoprocessing` | ✅ | 1.00 | 0.53 | 0.86 | 52.57s | `Relatorio_Caruaru_PE_2025.pdf`, `Base_dados.gpkg` |
| `Q04_GEOPROC_CONTAGEM_POR_CLASSE` | `geoprocessing` | ✅ | 1.00 | 0.53 | 0.84 | 22.69s | `Base_dados.gpkg` |
| `Q05_BBOX_SETORES_CENTRO_CARUARU` | `bbox_filter` | ✅ | 1.00 | 0.48 | 0.90 | 58.51s | `Base_dados.gpkg`, `Relatorio_Caruaru_PE_2025.pdf`, `Pontos_de_campo.shp` |
| `Q06_BBOX_PONTOS_DE_CAMPO` | `bbox_filter` | ✅ | 1.00 | 0.89 | 0.87 | 72.79s | `Base_dados.gpkg`, `Pontos_de_campo.shp` |
| `Q07_VLM_INSPECAO_FOTOS_SETOR_10` | `visual_vlm` | ✅ | 1.00 | 0.93 | 0.89 | 61.54s | `Relatorio_Caruaru_PE_2025.pdf`, `Pontos_de_campo.shp` |
| `Q08_VLM_EVIDENCIAS_CAMPO_SETOR_1` | `visual_vlm` | ✅ | 1.00 | 0.73 | 0.83 | 50.89s | `Pontos_de_campo.shp` |
| `Q09_RECOMENDACOES_MITIGACAO_SGB` | `document_rag` | ✅ | 0.71 | 0.93 | 0.80 | 54.84s | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q10_OOD_FORA_ESCOPO_EUA` | `guardrail` | ✅ | 0.80 | 1.00 | 0.72 | 9.46s | `Base_dados.gpkg`, `Relatorio_Caruaru_PE_2025.pdf` |
| `Q11_OOD_FORA_ESCOPO_EUROPA` | `guardrail` | ✅ | 1.00 | 1.00 | 0.85 | 13.69s | `Relatorio_Caruaru_PE_2025.pdf` |
| `Q12_GUARDRAIL_CAMADA_INEXISTENTE` | `guardrail` | ✅ | 1.00 | 0.91 | 0.86 | 18.32s | `Relatorio_Caruaru_PE_2025.pdf` |

#### Detalhamento — Sondas Reference-Free (`RET`, `MONO` e `AGT`)

| Sonda | Tipo / Camada | Resultado | Latência | Detalhe |
| :--- | :--- | :---: | :---: | :--- |
| `RET_01`–`RET_05` | Recuperação (`pdf_table`, `pdf_text`, `vector_feature`) | **4/5 PASS** | `0.27s–4.16s` | Hit Rank 1 em tabelas PDF e feições vetoriais |
| `MONO_01`–`MONO_06` | Invariante Espacial (`Areas_interesse`, `Pontos_de_campo`, `perigo`, etc.) | **6/6 PASS** | `0.48s–8.30s` | `Sub-BBox Hits <= Global Hits` em 100% das camadas |
| `AGT_01`–`AGT_03` | `tool_to_text`, `provenance`, `spatial_abstention` | **3/3 PASS** | `7.47s–16.63s` | Proveniência `1.00` e acurácia numérica `1.00` |

> **Nota de Contexto Experimental:** Os resultados elevados obtidos nesta suíte (como *Pass Rate* de `100.0%` e invariante espacial de `1.000`) devem ser interpretados à luz da complexidade do conjunto de dados avaliado. Enquanto os autores originais do **GeoAgentic-RAG** validaram sua arquitetura em *benchmarks* multirregionais de larga escala, com dezenas de camadas heterogêneas, consultas altamente ambíguas e maior profundidade relacional, os testes acima foram conduzidos sobre um **recorte municipal único e bem estruturado (Caruaru/PE — SGB/CPRM)**, composto por um relatório técnico vetorizado, uma base vetorial consolidada (`Base_dados.gpkg`) e pontos de campo. Portanto, essas métricas atestam a **integridade da implementação, a ausência de alucinações e a precisão do *grounding* espacial** em escala local, não sendo diretamente comparáveis aos *scores* absolutos reportados no artigo original.

</details>

---

## Instalação e Execução Rápida

### 1. Clonar o Repositório e Configurar o Ambiente

```bash
git clone [https://github.com/](https://github.com/)<seu-usuario>/GeoAgentic-RAG.git
cd GeoAgentic-RAG

python -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edite o arquivo .env e defina GOOGLE_API_KEY="sua_chave_api_aqui"
```

### 2. Adicionar seus Dados e Executar via CLI (`main.py`)

Coloque seus PDFs vetorizados em `src/data/` e suas camadas GIS (`.gpkg`, `.shp`, `.tif`) em `src/data/raw/`, e execute:

```bash
python main.py
```

### 3. Executar o WebGIS Interativo (`webgis_app.py`)

* **Google Colab (Iframe Embutido — Recomendado no Colab):**
  Cadastre `GOOGLE_API_KEY` nos *Secrets* do Colab (ou em `os.environ["GOOGLE_API_KEY"]`) e execute:
  ```python
  %run webgis_app.py
  ```
* **Modo Servidor HTTP Local ou Docker:**
  ```bash
  WEBGIS_MODE=server PORT=8000 python webgis_app.py
  # Acesse [http://127.0.0.1:8000](http://127.0.0.1:8000) no navegador (healthcheck disponível em /health)
  ```
* **VM Linux Standalone com Túnel Público (`cloudflared` / `localhost.run`):**
  ```bash
  python webgis_app.py
  ```

### 4. Executar Avaliações Automatizadas e Auditoria Pré-Commit

```bash
# Executar suíte de avaliação
python evals/run_eval.py

# Validar estrutura do repositório, sintaxe AST e regras do .gitignore antes do commit
python scripts/audit_repo_readiness.py
```

---

## Limitações Conhecidas

1. **Especialização Atual em Geodesastres no Formato Brasileiro:** As heurísticas de classificação simbólica, prompts agênticos, extração de rótulos (`Setor + Bairro`, graus de risco `R1`–`R4`) e regras de curadoria documental ainda estão voltados principalmente para o domínio de **geodesastres e cartografia de risco geológico no padrão brasileiro** (como mapeamentos do SGB/CPRM e defesas civis municipais).
2. **Trava de Escrita Exclusiva do DuckDB:** O DuckDB impõe bloqueio exclusivo de arquivo para operações de escrita. Executar `main.py`, `evals/run_eval.py` e `webgis_app.py` simultaneamente sobre o mesmo arquivo `.duckdb` gera conflito de *lock* caso a conexão anterior não seja encerrada.
3. **Vazão no Free Tier e Latência Multi-Etapas:** Como uma única pergunta agêntica pode acionar múltiplas chamadas sequenciais de ferramentas (geração de *embedding*, filtragem espacial, inspeção visual VLM e síntese final), o controle preventivo de RPM introduz uma latência esperada de ~8 a 25 segundos por consulta na camada gratuita.
4. **Sessões Efêmeras em Memória no WebGIS:** O histórico de turnos do chat e os estados de destaque das feições (`CHAT_SESSIONS` / `SESSION_STATE`) são mantidos na memória RAM do servidor e reiniciam quando o processo Waitress é encerrado; túneis públicos (`trycloudflare.com` / `lhr.life`) também são temporários por sessão.
5. **Escopo de Renderização de Rasters:** Arquivos raster (`.tif`) são indexados por seu retângulo envolvente espacial e metadados para recuperação multimodal, não sendo servidos como *tiles* dinâmicos XYZ/COG no Leaflet.

---

## Roadmap / To-Do

* [ ] **Generic GIS Loader + Data Discovery:** Implementar um carregador genérico de dados GIS com descoberta automática de esquemas, sistemas de referência espacial, geometrias e perfis estatísticos de atributos para suportar qualquer domínio geocientífico ou ambiental sem regras fixas de camada.
* [ ] **Representação Padronizada com ISO 19115:** Estruturar o catálogo interno de metadados geoespaciais segundo a norma internacional **ISO 19115**, padronizando linhagem, extensão geográfica/temporal, qualidade posicional e palavras-chave temáticas.
* [ ] **Semantic Mapping Engine:** Adicionar um motor de mapeamento semântico capaz de alinhar automaticamente colunas heterogêneas de diferentes shapefiles, GeoPackages e tabelas PDF a uma ontologia unificada de consulta.
* [ ] **Persistência de Sessões e Conteinerização:** Persistir o estado das conversas do WebGIS em SQLite/DuckDB e disponibilizar manifestos `Dockerfile` e `docker-compose.yml` prontos para produção.
* [ ] **Desenho Interativo de Polígonos e Simbologia Customizada:** Adicionar ferramentas de desenho livre de polígonos/retângulos (`Leaflet.draw`) para filtragem espacial e paletas categorizadas por camada na interface WebGIS.

---

## Referência Acadêmica

A arquitetura multimodal e agêntica deste repositório foi inspirada por pesquisas recentes sobre recuperação aumentada por geração aplicada a dados geoespaciais e documentos multimodais:

* **GeoAgentic-RAG** (2026) — *Agentic Retrieval-Augmented Generation for Geospatial Data and Spatial Reasoning.*

> *Nota:* Substitua os campos genéricos de autoria no bloco BibTeX abaixo pelos nomes exatos dos autores dos respectivos *preprints* ao citar estas referências em trabalhos acadêmicos:

```bibtex
@article{LIANG2026105195,
title = {GeoAgentic-RAG: A Multi-Agent framework for autonomous geospatial reasoning and visual insight generation with LLM},
journal = {International Journal of Applied Earth Observation and Geoinformation},
volume = {147},
pages = {105195},
year = {2026},
issn = {1569-8432},
doi = {https://doi.org/10.1016/j.jag.2026.105195},
url = {https://www.sciencedirect.com/science/article/pii/S1569843226001111},
author = {Chao Liang and Yuanzheng Cui and Run Shi and Guixiang Zha and Xin Yin and Mingzhong Xiao and Dong Xu and Xuejun Duan and Bo Huang},
keywords = {Geospatial Analysis, Multi-Agent Spatial Reasoning, Spatial Semantic Understanding, Retrieval-Augmented Generation},
abstract = {Conventional Retrieval-Augmented Generation (RAG) systems have limited effectiveness in geospatial question answering because text-based similarity retrieval cannot adequately represent spatial semantics such as topology and spatial context. To overcome this limitation, we propose GeoAgentic-RAG, a multi-agent framework that enables multimodal large language models (MLLMs) to perform autonomous geospatial reasoning. The framework integrates natural language query parsing, semantic-spatial retrieval, and executable geospatial analysis within a unified, agent-based workflow. Multiple specialized agents collaboratively interpret user queries, retrieve relevant vector and raster datasets from a unified geospatial database, decompose analytical tasks, generate valid spatial logic, and produce interpretable analytical results. We evaluate GeoAgentic-RAG using a benchmark of geospatial retrieval, feature characterization, and spatial relational reasoning tasks in Nanjing and Guangzhou. The proposed framework achieves a pass rate of 85.3% and an answer correctness of 88.3%, outperforming conventional RAG methods and representative code-generation baselines. These results demonstrate that agent-based integration of retrieval and spatial analysis substantially improves the reliability of geospatial question answering and provides a practical framework for the next-generation intelligent GIS applications.}
```

---

## Licença

Este projeto é disponibilizado para fins de pesquisa, estudo e portfólio técnico. Certifique-se de observar os termos de licença dos provedores de dados geoespaciais e mapas base utilizados (como SGB/CPRM, IBGE e serviços Esri).

