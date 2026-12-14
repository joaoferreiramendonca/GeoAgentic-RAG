"""Main script: generates demo GIS/PDF data (if missing), ingests it into DuckDB, and runs queries."""

from __future__ import annotations

import json
import logging
from pathlib import Path

#import fitz  # PyMuPDF
import pymupdf
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import LineString, Polygon

from src.agent import GeoAgenticRAG
from src.config import GeoAgenticConfig
from src.duckdb_store import DuckDBGeoStore
from src.gemini_client import GeminiClient
from src.ingestion import MultimodalIngestionPipeline
from src.tools import GeoAgentToolkit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("GeoAgenticMain")


def bootstrap_sample_geospatial_dataset(raw_dir: Path) -> None:
    """
    Creates a realistic multimodal dataset (GeoJSON + GeoTIFF + technical PDF with map and table)
    in the metropolitan region of Paulista/Recife-PE if data/raw is empty.
    """
    existing = [p for p in raw_dir.iterdir() if p.name != ".gitkeep"]
    if existing:
        logger.info("Data found in '%s' (%d files). Skipping synthetic bootstrap.", raw_dir, len(existing))
        return

    logger.info("Generating demo multimodal dataset in '%s'...", raw_dir)

    # 1. GeoJSON Vector Layer: Urban/Environmental Zones and Road Axis (WGS84)
    zones_gdf = gpd.GeoDataFrame(
        {
            "zona_id": ["Z-01", "Z-02", "Z-03"],
            "nome": ["Setor Urbano Central Paulista", "Zona de Preservação Ecológica Paratibe", "Corredor Industrial Norte"],
            "uso_solo": ["urbano_consolidado", "area_verde", "industrial"],
            "risco_geotecnico": ["baixo", "moderado", "alto"],
            "geometry": [
                Polygon([(-34.885, -7.948), (-34.868, -7.948), (-34.868, -7.933), (-34.885, -7.933)]),
                Polygon([(-34.882, -7.945), (-34.874, -7.945), (-34.874, -7.938), (-34.882, -7.938)]),
                Polygon([(-34.867, -7.946), (-34.855, -7.946), (-34.855, -7.934), (-34.867, -7.934)]),
            ],
        },
        crs="EPSG:4326",
    )
    zones_gdf.to_file(raw_dir / "zoneamento_paulista.geojson", driver="GeoJSON")

    roads_gdf = gpd.GeoDataFrame(
        {
            "via_id": ["ROD-01", "ROD-02"],
            "nome": ["PE-015 Eixo Principal", "Acesso Litorâneo Janga"],
            "hierarquia": ["arterial", "coletora"],
            "geometry": [
                LineString([(-34.886, -7.946), (-34.872, -7.940), (-34.856, -7.936)]),
                LineString([(-34.875, -7.949), (-34.870, -7.932)]),
            ],
        },
        crs="EPSG:4326",
    )
    roads_gdf.to_file(raw_dir / "sistema_viario_paulista.geojson", driver="GeoJSON")

    # 2. GeoTIFF Raster Layer: Synthetic Digital Elevation Model (DEM) (30m)
    west, south, east, north = -34.890, -7.952, -34.850, -7.930
    width, height = 120, 80
    xs = np.linspace(west, east, width)
    ys = np.linspace(north, south, height)
    xx, yy = np.meshgrid(xs, ys)
    # Elevation increasing from east (coastline ~4m) to west (tablelands ~65m)
    dem = 5.0 + 60.0 * ((east - xx) / (east - west)) + 6.0 * np.sin((yy - south) * 250.0)
    dem = dem.astype(np.float32)

    transform = from_bounds(west, south, east, north, width, height)
    dem_path = raw_dir / "dem_paulista_30m.tif"
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(dem, 1)

    # 3. Technical PDF Report with Structured Table, Coordinates, and Embedded Cartographic Figure
    map_fig_path = raw_dir / "_tmp_carta_tematica.png"
    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=140)
    im = ax.imshow(dem, cmap="terrain", extent=[west, east, south, north])
    zones_gdf.boundary.plot(ax=ax, color="black", linewidth=1.2)
    roads_gdf.plot(ax=ax, color="red", linewidth=1.8, label="Vias Principais")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Elevação (m)")
    ax.set_title("Carta Hipsométrica e Zoneamento - Paulista/PE")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(map_fig_path)
    plt.close(fig)

    pdf_path = raw_dir / "relatorio_geotecnico_paulista.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    text_body = (
        "NOTA TÉCNICA GEOTÉCNICA E AMBIENTAL — MUNICÍPIO DE PAULISTA (PE)\n\n"
        "1. Contexto Fisiográfico e Coordenadas de Referência:\n"
        "A área de estudo abrange o setor central e costeiro de Paulista (-7.9408, -34.8731), "
        "apresentando transição geomorfológica entre a planície fluviomarinha a leste (cotas de 4 m a 12 m) "
        "e os tabuleiros costeiros da Formação Barreiras a oeste (cotas acima de 55 m).\n\n"
        "2. Diretrizes de Aptidão Urbana (Critérios GeoAgentic):\n"
        "Para expansão residencial segura, recomenda-se priorizar áreas situadas até 500 m do eixo "
        "viário principal (PE-015), excluindo estritamente a Zona de Preservação Ecológica Paratibe (Z-02).\n\n"
        "3. Síntese dos Setores Monitorados:\n"
    )
    page.insert_text((50, 55), text_body, fontsize=10.5)

    # Draw an actual vector table in the PDF so that PyMuPDF can extract it as Markdown
    table_rows = [
        ["Setor", "Uso Dominante", "Cota Média (m)", "Restrição Ambiental"],
        ["Z-01 Central", "Urbano Consolidado", "24.5", "Baixa"],
        ["Z-02 Paratibe", "Área Verde / APP", "18.2", "Exclusão Total"],
        ["Z-03 Industrial", "Industrial / Logístico", "11.0", "Monitoramento"],
    ]
    x0, y0, col_w, row_h = 50, 255, 125, 22
    for r_i, row in enumerate(table_rows):
        for c_i, val in enumerate(row):
            rect = pymupdf.Rect(x0 + c_i * col_w, y0 + r_i * row_h, x0 + (c_i + 1) * col_w, y0 + (r_i + 1) * row_h)
            page.draw_rect(rect, color=(0.2, 0.2, 0.2), width=0.8)
            page.insert_text((rect.x0 + 5, rect.y0 + 15), val, fontsize=9.5)

    # Inserts the thematic map as an embedded image in the PDF
    #page.insert_image(pymupdf.Rect(70, 365, 510, 710), filename=str(map_fig_path))
    page.insert_image(pymupdf.Rect(70, 365, 510, 710), filename=str(map_fig_path))
    doc.save(str(pdf_path))
    doc.close()
    map_fig_path.unlink(missing_ok=True)
    logger.info("Multimodal dataset successfully created in '%s'.", raw_dir)


def run_pipeline() -> None:
    """Performs multimodal ingestion into DuckDB and demonstrates agentic queries with Gemini."""
    config = GeoAgenticConfig()
    config.ensure_directories()
    config.validate()

    bootstrap_sample_geospatial_dataset(config.raw_data_dir)

    gemini = GeminiClient(config)
    store = DuckDBGeoStore(db_path=config.duckdb_path, embedding_dim=config.embedding_dim)

    try:
        pipeline = MultimodalIngestionPipeline(config=config, gemini_client=gemini, store=store)
        total_indexed = pipeline.ingest_directory()
        print(f"\n[OK] Total multimodal records indexed in DuckDB:: {total_indexed}")

        toolkit = GeoAgentToolkit(
            config=config,
            gemini_client=gemini,
            store=store,
            vector_ingestor=pipeline.vector_ingestor,
        )
        agent = GeoAgenticRAG(config=config, gemini_client=gemini, toolkit=toolkit)

        # Consulta 1: Raciocínio relacional espacial multi-camada (similar à Seção 4.5.2 do artigo)
        q1 = (
            "Calcule uma zona de influência (buffer) de 500 metros ao redor da camada 'sistema_viario_paulista', "
            "faça a intersecção com 'zoneamento_paulista' e informe a área total em km²."
        )
        print("\n" + "=" * 80)
        print(f"CONSULTA 1: {q1}")
        print("=" * 80)
        res1 = agent.ask(q1)
        print("\n[Trilha de Ferramentas]:", json.dumps(res1["tool_trace"], indent=2, ensure_ascii=False))
        print("\n[Resposta GeoAgentic-RAG]:\n", res1["answer"])

        # Consulta 2: Busca híbrida + inspeção visual VLM (similar à Seção 4.5.1 do artigo)
        q2 = (
            "Com base no relatório técnico e no mapa/raster de Paulista (-7.9408, -34.8731), "
            "qual é o padrão visual e espacial de distribuição da elevação e quais setores possuem restrição?"
        )
        print("\n" + "=" * 80)
        print(f"CONSULTA 2: {q2}")
        print("=" * 80)
        res2 = agent.ask(q2)
        print("\n[Trilha de Ferramentas]:", json.dumps(res2["tool_trace"], indent=2, ensure_ascii=False))
        print("\n[Mídias Inspecionadas via VLM]:", res2["inspected_media"])
        print("\n[Resposta GeoAgentic-RAG]:\n", res2["answer"])
        print(f"\n[Resumo Free Tier] Total de chamadas HTTP à API Gemini na sessão: {res2['gemini_api_calls_total']}")

    finally:
        store.close()


if __name__ == "__main__":
    run_pipeline()
