# GeoAgentic-RAG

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
│   └── run_eval.py                 # Executor de avaliação automatizada (reference-free e golden)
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
* [ ] **Predição Conformal e Calibração OOD:** Integrar limiares de *split conformal prediction* para calibrar a confiança da recuperação e garantir critérios formais de abstenção espacial e semântica.
* [ ] **Persistência de Sessões e Conteinerização:** Persistir o estado das conversas do WebGIS em SQLite/DuckDB e disponibilizar manifestos `Dockerfile` e `docker-compose.yml` prontos para produção.
* [ ] **Desenho Interativo de Polígonos e Simbologia Customizada:** Adicionar ferramentas de desenho livre de polígonos/retângulos (`Leaflet.draw`) para filtragem espacial e paletas categorizadas por camada na interface WebGIS.

---

## Referência Acadêmica e Agradecimentos

A arquitetura multimodal e agêntica deste repositório foi inspirada por pesquisas recentes sobre recuperação aumentada por geração aplicada a dados geoespaciais e documentos multimodais:

* **GeoAgentic-RAG** (2026) — *Agentic Retrieval-Augmented Generation for Geospatial Data and Spatial Reasoning.*
* **RAG-Anything** (2026) — *All-in-One Multimodal Retrieval-Augmented Generation across Text, Tables, Images, and Structured Artifacts.*

> *Nota:* Substitua os campos genéricos de autoria no bloco BibTeX abaixo pelos nomes exatos dos autores dos respectivos *preprints* ao citar estas referências em trabalhos acadêmicos:

```bibtex
@article{geoagentic_rag_2026,
  title   = {GeoAgentic-RAG: Agentic Retrieval-Augmented Generation for Geospatial Analysis},
  author  = {Autores do GeoAgentic-RAG},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {Inspirado nas arquiteturas GeoAgentic-RAG e RAG-Anything}
}
```

---

## Licença

Este projeto é disponibilizado para fins de pesquisa, estudo e portfólio técnico. Certifique-se de observar os termos de licença dos provedores de dados geoespaciais e mapas base utilizados (como SGB/CPRM, IBGE e serviços Esri).
