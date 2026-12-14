# GeoAgentic-RAG — WebGIS Multimodal & Busca Híbrida Geoespacial (DuckDB + Gemini)

> **Language / Idioma:** **Português (`README.md`)** | [English (`README.en.md`)](README.en.md)

Sistema **GeoAgentic-RAG** (*Multimodal Geospatial Retrieval-Augmented Generation*) inspirado na arquitetura agêntica de recuperação espacial-documental, adaptado e estendido para dados geológicos e geotécnicos reais do **Serviço Geológico do Brasil (SGB/CPRM)** (estudo de caso: **Caruaru – PE**) e projetado para execução 100% reprodutível tanto no **Google Colab Free Tier** quanto localmente ou via **Docker**.

---

## 🎯 Visão Geral

Diferente de pipelines RAG puramente textuais, consultas em geociências e gestão de risco exigem cruzar **relatórios técnicos (PDFs com texto e tabelas)**, **camadas vetoriais (`.gpkg`, `.shp`, `.kml`)**, **rasters (`.tif`)** e **fotografias de campo georreferenciadas**.

O agente combina raciocínio *tool-calling* (`google-genai`) com um motor analítico embarcado em **DuckDB** e ferramentas determinísticas de geoprocessamento em **GeoPandas/Shapely** e inspeção visual multimodal (**VLM**), acoplados a uma interface **WebGIS interativa (Leaflet + Flask + Waitress)**.

---

## 🔬 Diferenciais: Extensões Técnicas vs. Engenharia de Produto

### 1. Extensões Técnicas em Relação ao Artigo Base (*GeoAgentic-RAG*)
* **Banco Híbrido Embarcado de 4 Vias em Arquivo Único (`DuckDB` + `spatial` + `vss` + `fts`):** Consolida em um único `.duckdb` (sem dependência de PostGIS, Neo4j ou servidores vetoriais externos) uma busca híbrida com **Reciprocal Rank Fusion (RRF)** que combina simultaneamente:
  1. Similaridade vetorial densa via índice **HNSW** (`cosine`);
  2. Busca lexical **BM25** com *stemmer* em português;
  3. Casamento exato de identificadores e códigos de campo via regex **RE2** (`PT-01`, `P1_S10`);
  4. Predicados topológicos **WGS84** (`ST_Intersects`, `ST_Within`, `ST_Distance`).
* **Curadoria Multi-Formato & Vínculo Espacial/EXIF Automatizado (`src/dataset_curator.py`):** Ingestão direta de pacotes brutos do SGB com deduplicação temática por prioridade de formato (`.gpkg > .gdb > .geojson > .shp > .kml`), descarte automático de cartas PDF cartográficas redundantes e associação automática entre fotografias de campo e feições pontuais (`Pontos_de_campo`) via **tokens normalizados de código** ou **proximidade GPS EXIF (~55 m)** para inspeção VLM sob demanda.
* **Avaliação Metamórfica *Reference-Free* (`evals/run_eval_ref_free.py`):** Além da avaliação com *golden dataset*, introduz testes auto-supervisionados e invariantes geométricos sem gabarito — verificando **monotonicidade espacial** (`Filtered Hits <= Global Hits` sob `Sub-BBox`), **proveniência documental (`1.000`)** e **fidelidade numérica *tool-to-text* (`1.000`)**.

### 2. Engenharia de Software, WebGIS & LLMOps
* **WebGIS Bidirecional Interativo (`webgis_app.py`):** Sincronização em tempo real entre mapa Leaflet e agente RAG. Clicar em uma feição preenche o filtro `BBox` enviado como restrição topológica (`aoi_wkt`) ao agente; reciprocamente, a resposta do agente destaca no mapa os `doc_id`s recuperados, filtra automaticamente camadas de contexto macro (razão de área `> 15x` a mediana) e habilita exportação imediata das feições filtradas em **GeoJSON** e **CSV**.
* **Geoprocessamento Determinístico em CRS Métrico (`src/tools.py`):** Delega cálculos espaciais (`buffer`, `intersection`, `difference`, `distance`, `summary`) para GeoPandas/Shapely reprojetados dinamicamente para CRS métrico (`EPSG:31985` / UTM), evitando alucinações aritméticas do LLM e interceptando chamadas malformadas (`ST_*` em filtros tabulares ou `query_text` omitido em filtros `BBox`).
* **Resiliência para Free Tier & Sanitização RFC 8259:** Inclui `ProactiveRPMThrottle` para operar dentro do limite de **10–15 RPM** da Gemini API gratuita sem erros `429 RESOURCE_EXHAUSTED`, ingestão idempotente via hash **SHA-256** e sanitização recursiva de `NaN`/`Infinity` em metadados JSON.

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
