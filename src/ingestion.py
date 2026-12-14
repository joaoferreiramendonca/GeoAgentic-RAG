"""Resilient multimodal and geospatial ingestion pipeline with incremental checkpoint."""
from __future__ import annotations

import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Any

#import fitz  # PyMuPDF
import pymupdf
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from shapely.geometry import Point, box

from .config import GeoAgenticConfig
from .dataset_curator import FieldPhotoAsset, curate_sgb_dataset, match_photos_to_feature
from .duckdb_store import DuckDBGeoStore, GeoDocumentRecord
from .gemini_client import GeminiClient

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_GAZETTEER_WGS84: dict[str, tuple[float, float]] = {
    "paulista": (-34.8731, -7.9408),
    "recife": (-34.8770, -8.0476),
    "olinda": (-34.8553, -8.0089),
    "jaboatão dos guararapes": (-35.0148, -8.1128),
    "caruaru": (-35.9761, -8.2833),
}


def _clean_attr_value(val: Any) -> Any:
    """Converts NaN, Inf, and textual sentinel to None (JSON RFC 8259)."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    try:
        if bool(pd.isna(val)):
            return None
    except Exception:
        pass
    sval = str(val).strip()
    if sval.lower() in {"", "nan", "none", "null", "nat", "<na>"}:
        return None
    return sval


class LocalSpatialRegexExtractor:
    """Extracts coordinates (DD and UTM) and place names locally without LLM calls."""

    _DD_PATTERN = re.compile(
        r"(?:lat(?:itude)?[:=\s]*)?(-?\d{1,2}\.\d{3,8})\s*[,;/\s]+\s*(?:lon(?:gitude)?[:=\s]*)?(-?\d{1,3}\.\d{3,8})",
        re.IGNORECASE,
    )
    _UTM_PATTERN = re.compile(
        r"(\d{6}(?:\.\d+)?)\s*(?:m\s*)?E\b[,;/\s]+(\d{7}(?:\.\d+)?)\s*(?:m\s*)?N\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        gazetteer: dict[str, tuple[float, float]] | None = None,
        default_utm_epsg: str = "EPSG:31985",
    ) -> None:
        self.gazetteer = {k.lower(): v for k, v in (gazetteer or DEFAULT_GAZETTEER_WGS84).items()}
        self._utm_to_wgs84 = Transformer.from_crs(default_utm_epsg, "EPSG:4326", always_xy=True)

    def extract_spatial_context(self, text: str) -> tuple[str | None, dict[str, Any]]:
        points: list[Point] = []
        matched_places: list[str] = []

        for lat_str, lon_str in self._DD_PATTERN.findall(text):
            lat, lon = float(lat_str), float(lon_str)
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                points.append(Point(lon, lat))

        for east_str, north_str in self._UTM_PATTERN.findall(text):
            try:
                lon, lat = self._utm_to_wgs84.transform(float(east_str), float(north_str))
                if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                    points.append(Point(lon, lat))
            except Exception:
                continue

        lower_text = text.lower()
        for place, (lon, lat) in self.gazetteer.items():
            if re.search(rf"\b{re.escape(place)}\b", lower_text):
                matched_places.append(place.title())
                if not points:
                    points.append(Point(lon, lat))

        meta: dict[str, Any] = {
            "detected_places": matched_places,
            "extracted_points_count": len(points),
            "crs": "EPSG:4326",
        }

        if not points:
            return None, meta
        if len(points) == 1:
            return points[0].wkt, meta

        xs = [p.x for p in points]
        ys = [p.y for p in points]
        if min(xs) == max(xs) and min(ys) == max(ys):
            return points[0].wkt, meta
        return box(min(xs), min(ys), max(xs), max(ys)).wkt, meta


class PDFIngestor:
    """Extracts clean text, Markdown tables, and figures/maps from PDFs via PyMuPDF."""

    def __init__(self, config: GeoAgenticConfig, spatial_extractor: LocalSpatialRegexExtractor) -> None:
        self.config = config
        self.spatial_extractor = spatial_extractor

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 1600, overlap: int = 200) -> list[str]:
        clean = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not clean:
            return []
        if len(clean) <= chunk_size:
            return [clean]

        chunks: list[str] = []
        start = 0
        while start < len(clean):
            end = min(len(clean), start + chunk_size)
            if end < len(clean):
                split_pos = clean.rfind("\n\n", start + chunk_size // 2, end)
                if split_pos != -1:
                    end = split_pos
            chunks.append(clean[start:end].strip())
            if end >= len(clean):
                break
            start = max(start + 1, end - overlap)
        return [c for c in chunks if c]

    def ingest_pdf(self, pdf_path: str | Path) -> list[GeoDocumentRecord]:
        path = Path(pdf_path)
        records: list[GeoDocumentRecord] = []
        doc = pymupdf.open(str(path))

        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1
                page_media: list[str] = []

                for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                    xref = img_info[0]
                    try:
                        base_img = doc.extract_image(xref)
                        w, h = base_img.get("width", 0), base_img.get("height", 0)
                        img_bytes = base_img.get("image", b"")
                        ext = base_img.get("ext", "png")
                        if w < 120 or h < 120 or len(img_bytes) < 6144:
                            continue
                        out_name = f"{path.stem}_p{page_num:02d}_img{img_idx:02d}.{ext}"
                        out_path = self.config.extracted_media_dir / out_name
                        out_path.write_bytes(img_bytes)
                        page_media.append(str(out_path))
                    except Exception:
                        continue

                try:
                    table_finder = page.find_tables()
                    for t_idx, table in enumerate(table_finder.tables, start=1):
                        md_table = table.to_markdown()
                        if not md_table or len(md_table.strip()) < 20:
                            continue
                        wkt, geo_meta = self.spatial_extractor.extract_spatial_context(md_table)
                        rec_id = hashlib.md5(f"{path.name}:p{page_num}:tbl{t_idx}".encode()).hexdigest()
                        records.append(
                            GeoDocumentRecord(
                                doc_id=rec_id,
                                source_file=path.name,
                                modality="pdf_table",
                                layer_name=path.stem,
                                title=f"{path.name} — Página {page_num} (Tabela {t_idx})",
                                content=md_table.strip(),
                                metadata={**geo_meta, "page": page_num, "table_index": t_idx},
                                media_paths=page_media,
                                wkt_geometry=wkt,
                            )
                        )
                except Exception:
                    pass

                raw_text = page.get_text("text") or ""
                for c_idx, chunk in enumerate(self._chunk_text(raw_text), start=1):
                    wkt, geo_meta = self.spatial_extractor.extract_spatial_context(chunk)
                    rec_id = hashlib.md5(f"{path.name}:p{page_num}:txt{c_idx}".encode()).hexdigest()
                    records.append(
                        GeoDocumentRecord(
                            doc_id=rec_id,
                            source_file=path.name,
                            modality="pdf_text",
                            layer_name=path.stem,
                            title=f"{path.name} — Página {page_num} (Trecho {c_idx})",
                            content=chunk,
                            metadata={**geo_meta, "page": page_num, "chunk_index": c_idx},
                            media_paths=page_media,
                            wkt_geometry=wkt,
                        )
                    )
        finally:
            doc.close()

        logger.info("PDF '%s' processed: %d records extracted.", path.name, len(records))
        return records


class VectorIngestor:
    """Ingests vector layers (.gpkg, .shp, .geojson, .gdb) normalizing to WGS84 (EPSG:4326)."""

    def __init__(self, config: GeoAgenticConfig) -> None:
        self.config = config
        self.loaded_layers: dict[str, gpd.GeoDataFrame] = {}

    def ingest_vector(
        self,
        vector_path: str | Path,
        field_photos: list[FieldPhotoAsset] | None = None,
    ) -> list[GeoDocumentRecord]:
        path = Path(vector_path)
        records: list[GeoDocumentRecord] = []

        try:
            layers_info = pyogrio.list_layers(str(path))
            layer_names = [row[0] for row in layers_info]
        except Exception:
            layer_names = [None]  # type: ignore[list-item]

        is_field_points_file = "ponto" in str(path).lower()

        for lyr in layer_names:
            gdf = gpd.read_file(str(path), layer=lyr) if lyr else gpd.read_file(str(path))
            if gdf.empty:
                continue

            layer_label = str(lyr) if lyr else path.stem
            if gdf.crs is None:
                gdf = gdf.set_crs(self.config.target_crs)
            elif str(gdf.crs).upper() != self.config.target_crs:
                gdf = gdf.to_crs(self.config.target_crs)

            gdf["geometry"] = gdf["geometry"].make_valid()
            gdf = gdf[~gdf["geometry"].is_empty & gdf["geometry"].notna()].copy()

            def _simplify_if_dense(geom: Any) -> Any:
                if len(geom.wkt) > self.config.max_polygon_vertices * 20:
                    return geom.simplify(self.config.polygon_simplify_tolerance, preserve_topology=True)
                return geom

            gdf["geometry"] = gdf["geometry"].apply(_simplify_if_dense)
            self.loaded_layers[layer_label] = gdf

            attr_cols = [c for c in gdf.columns if c != "geometry"]
            schema_desc = ", ".join(f"{c} ({gdf[c].dtype})" for c in attr_cols)
            is_point_layer = is_field_points_file or ("ponto" in layer_label.lower())

            for row_idx, row in gdf.iterrows():
                attrs = {c: _clean_attr_value(row[c]) for c in attr_cols}
                attrs_text = "; ".join(f"{k}: {v}" for k, v in attrs.items() if v is not None)
                geom = row["geometry"]
                bounds = geom.bounds

                linked_photos: list[str] = []
                if is_point_layer and field_photos:
                    linked_photos = match_photos_to_feature(attrs, geom, field_photos)

                photo_note = (
                    f"Includes {len(linked_photos)} field photo(s) for visual inspection."
                    if linked_photos
                    else ""
                )
                content = (
                      f"Vector layer '{layer_label}' (file: {path.name}). "
                      f"Geometric type: {geom.geom_type}. Schema: [{schema_desc}]. "
                      f"Feature attributes: {attrs_text}. "
                      f"WGS84 BBox: [{bounds[0]:.5f}, {bounds[1]:.5f}, {bounds[2]:.5f}, {bounds[3]:.5f}]."
                      f"{photo_note}"
                        )
                rec_id = hashlib.md5(f"{path.name}:{layer_label}:{row_idx}".encode()).hexdigest()
                records.append(
                    GeoDocumentRecord(
                        doc_id=rec_id,
                        source_file=path.name,
                        modality="vector_feature",
                        layer_name=layer_label,
                        title=f"Feição {row_idx} — Camada {layer_label}",
                        content=content,
                        metadata={
                            "layer_name": layer_label,
                            "geom_type": geom.geom_type,
                            "attributes": attrs,
                            "bbox_wgs84": [round(float(b), 6) for b in bounds],
                            "field_photos_count": len(linked_photos),
                            "crs": "EPSG:4326",
                        },
                        media_paths=linked_photos,
                        wkt_geometry=geom.wkt,
                    )
                )

        logger.info("Vector '%s' processed: %d features indexed.", path.name, len(records))
        return records


class RasterIngestor:
    """Extracts WGS84 BBox, metadata, and decimated PNG thumbnail from GeoTIFF rasters."""

    def __init__(self, config: GeoAgenticConfig) -> None:
        self.config = config
        self.loaded_rasters: dict[str, Path] = {}

    def ingest_raster(self, raster_path: str | Path) -> list[GeoDocumentRecord]:
        path = Path(raster_path)
        self.loaded_rasters[path.stem] = path

        with rasterio.open(str(path)) as src:
            src_crs = str(src.crs) if src.crs else "EPSG:4326"
            bounds = src.bounds
            west, south, east, north = transform_bounds(
                src_crs, self.config.target_crs, bounds.left, bounds.bottom, bounds.right, bounds.top
            )
            footprint_wkt = box(west, south, east, north).wkt

            scale = min(1.0, 640.0 / float(max(src.width, src.height)))
            out_h = max(1, int(src.height * scale))
            out_w = max(1, int(src.width * scale))

            band_stats: list[dict[str, float]] = []
            preview_bands: list[np.ndarray] = []

            for b_idx in range(1, min(src.count, 3) + 1):
                arr = src.read(b_idx, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype(np.float32)
                if src.nodata is not None:
                    arr = np.where(arr == src.nodata, np.nan, arr)

                valid = arr[~np.isnan(arr)]
                if valid.size > 0:
                    b_min, b_max = float(np.min(valid)), float(np.max(valid))
                    b_mean, b_std = float(np.mean(valid)), float(np.std(valid))
                    norm = (arr - b_min) / (b_max - b_min + 1e-8)
                else:
                    b_min = b_max = b_mean = b_std = 0.0
                    norm = np.zeros_like(arr)

                band_stats.append(
                    {
                        "band": b_idx,
                        "min": round(b_min, 4),
                        "max": round(b_max, 4),
                        "mean": round(b_mean, 4),
                        "std": round(b_std, 4),
                    }
                )
                preview_bands.append(np.nan_to_num(norm, nan=0.0))

            thumb_path = self.config.extracted_media_dir / f"{path.stem}_preview.png"
            fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
            if len(preview_bands) >= 3:
                ax.imshow(np.clip(np.stack(preview_bands[:3], axis=-1), 0.0, 1.0), extent=[west, east, south, north])
            else:
                im = ax.imshow(preview_bands[0], cmap="viridis", extent=[west, east, south, north], vmin=0.0, vmax=1.0)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax.set_title(f"Raster: {path.name} (WGS84)")
            plt.tight_layout()
            fig.savefig(thumb_path)
            plt.close(fig)

            res_x, res_y = src.res
            content = (
                        f"Raster layer / GeoTIFF '{path.name}' (layer: {path.stem}). "
                        f"Original CRS: {src_crs}, dimensions: {src.width}x{src.height} px, "
                        f"native resolution: ({res_x}, {res_y}), bands: {src.count}. "
                        f"WGS84 BBox coverage: [{west:.5f}, {south:.5f}, {east:.5f}, {north:.5f}]."
                        )

            rec_id = hashlib.md5(f"raster:{path.name}".encode()).hexdigest()

            return [
                GeoDocumentRecord(
                    doc_id=rec_id,
                    source_file=path.name,
                    modality="raster_layer",
                    layer_name=path.stem,
                    title=f"Raster GeoTIFF — {path.name}",
                    content=content,
                    metadata={
                        "original_crs": src_crs,
                        "width": src.width,
                        "height": src.height,
                        "bands": src.count,
                        "resolution": [float(res_x), float(res_y)],
                        "bbox_wgs84": [round(west, 6), round(south, 6), round(east, 6), round(north, 6)],
                        "band_stats": band_stats,
                    },
                    media_paths=[str(thumb_path)],
                    wkt_geometry=footprint_wkt,
                )
            ]


class MultimodalIngestionPipeline:
    """Orchestrates recursive curation + batch incremental ingestion into DuckDB."""

    def __init__(
        self,
        config: GeoAgenticConfig,
        gemini_client: GeminiClient,
        store: DuckDBGeoStore,
    ) -> None:
        self.config = config
        self.gemini = gemini_client
        self.store = store
        self.spatial_extractor = LocalSpatialRegexExtractor()
        self.pdf_ingestor = PDFIngestor(config, self.spatial_extractor)
        self.vector_ingestor = VectorIngestor(config)
        self.raster_ingestor = RasterIngestor(config)

    def _embed_and_persist_records(self, all_records: list[GeoDocumentRecord]) -> int:
        existing_ids = {
            row[0] for row in self.store.con.execute("SELECT doc_id FROM geo_documents;").fetchall()
        }
        if not all_records:
            return len(existing_ids)

        pending_records = [r for r in all_records if r.doc_id not in existing_ids]
        if not pending_records:
            return len(existing_ids)

        batch_size = self.config.embedding_batch_size
        total_batches = (len(pending_records) + batch_size - 1) // batch_size
        total_saved = len(existing_ids)

        for idx in range(0, len(pending_records), batch_size):
            batch_records = pending_records[idx : idx + batch_size]
            batch_num = (idx // batch_size) + 1
            print(
                f"⏳ Processing batch {batch_num}/{total_batches} ({len(batch_records)} records)...",
                flush=True,
            )
            texts = [f"{r.title}\n{r.content}" for r in batch_records]
            vectors = self.gemini.embed_texts_batched(texts, task_type="RETRIEVAL_DOCUMENT")
            for rec, vec in zip(batch_records, vectors):
                rec.embedding = vec

            self.store.upsert_records(batch_records)
            total_saved += len(batch_records)

        return total_saved

    def ingest_directory(
        self,
        directory: str | Path | None = None,
        include_field_forms: bool = False,
        include_index_map: bool = False,
    ) -> int:
        target_dir = Path(directory) if directory else self.config.raw_data_dir
        curated = curate_sgb_dataset(
            raw_dir=target_dir,
            include_field_forms=include_field_forms,
            include_index_map=include_index_map,
        )

        all_records: list[GeoDocumentRecord] = []
        for vec_path in curated.selected_vectors:
            all_records.extend(self.vector_ingestor.ingest_vector(vec_path, field_photos=curated.field_photos))
        for pdf_path in curated.selected_pdfs:
            all_records.extend(self.pdf_ingestor.ingest_pdf(pdf_path))
        for tif_path in curated.selected_rasters:
            all_records.extend(self.raster_ingestor.ingest_raster(tif_path))

        return self._embed_and_persist_records(all_records)

    def ingest_additional_pdfs(
        self,
        search_roots: list[str | Path],
        include_field_forms: bool = False,
        include_index_map: bool = False,
    ) -> int:
        """Discovers and incrementally ingests technical PDFs outside data/raw (e.g., data/Produtos)."""
        selected_pdfs: list[Path] = []
        seen_resolved: set[Path] = set()

        for root in search_roots:
            root_path = Path(root)
            if not root_path.exists():
                continue
            curated = curate_sgb_dataset(
                raw_dir=root_path,
                include_field_forms=include_field_forms,
                include_index_map=include_index_map,
            )
            for pdf_path in curated.selected_pdfs:
                resolved = pdf_path.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    selected_pdfs.append(pdf_path)

        pdf_records: list[GeoDocumentRecord] = []
        for pdf_path in selected_pdfs:
            pdf_records.extend(self.pdf_ingestor.ingest_pdf(pdf_path))

        return self._embed_and_persist_records(pdf_records)
