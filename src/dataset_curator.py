
"""Intelligent curation of SGB/GIS datasets: format deduplication, PDF filtering, and photo linking."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image
from shapely.geometry import Point

logger = logging.getLogger(__name__)

VECTOR_FORMAT_PRIORITY: dict[str, int] = {
    ".gpkg": 1,
    ".gdb": 2,
    ".geojson": 3,
    ".json": 3,
    ".shp": 4,
    ".kml": 5,
    ".kmz": 5,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
RASTER_EXTENSIONS = {".tif", ".tiff", ".geotiff"}


def _normalize_str(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_only = nfkd.encode("ascii", "ignore").decode("ascii")
    return ascii_only.lower().strip()


@dataclass(slots=True)
class FieldPhotoAsset:
    path: Path
    normalized_tokens: set[str]
    exif_point_wgs84: Point | None = None


@dataclass(slots=True)
class CuratedDatasetSelection:
    selected_vectors: list[Path] = field(default_factory=list)
    selected_pdfs: list[Path] = field(default_factory=list)
    selected_rasters: list[Path] = field(default_factory=list)
    field_photos: list[FieldPhotoAsset] = field(default_factory=list)
    skipped_files: list[tuple[Path, str]] = field(default_factory=list)


def extract_point_code_tokens(raw_text: str) -> set[str]:
    norm = _normalize_str(raw_text)
    tokens: set[str] = set()
    for prefix, num_str in re.findall(r"\b(pt|ponto|est|p)[-_\s]*0*(\d+)\b", norm):
        num_int = str(int(num_str))
        num_pad = num_int.zfill(2)
        tokens.update({f"pt{num_int}", f"pt{num_pad}", f"p{num_int}", f"p{num_pad}", f"{prefix}{num_int}", f"{prefix}{num_pad}"})
    exact_num = re.fullmatch(r"0*(\d{1,4})[a-z]?", norm)
    if exact_num:
        num_int = str(int(exact_num.group(1)))
        num_pad = num_int.zfill(2)
        tokens.update({f"pt{num_int}", f"pt{num_pad}", f"p{num_int}", f"p{num_pad}"})
    return tokens


def extract_exif_gps_point(image_path: Path) -> Point | None:
    try:
        with Image.open(image_path) as img:
            exif_data = img.getexif()
            if not exif_data:
                return None
            gps_ifd = exif_data.get_ifd(ExifTags.IFD.GPSInfo)
            if not gps_ifd:
                return None
            gps_tags = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            lat_dms, lat_ref = gps_tags.get("GPSLatitude"), gps_tags.get("GPSLatitudeRef")
            lon_dms, lon_ref = gps_tags.get("GPSLongitude"), gps_tags.get("GPSLongitudeRef")
            if not (lat_dms and lat_ref and lon_dms and lon_ref):
                return None

            def _to_deg(dms: Any) -> float:
                return float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0

            lat = _to_deg(lat_dms) * (-1.0 if str(lat_ref).upper() == "S" else 1.0)
            lon = _to_deg(lon_dms) * (-1.0 if str(lon_ref).upper() == "W" else 1.0)
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                return Point(lon, lat)
    except Exception:
        return None
    return None


def _infer_vector_theme(path: Path, raw_root: Path) -> str:
    rel_parts = [_normalize_str(p) for p in path.relative_to(raw_root).parts[:-1]]
    for part in rel_parts:
        if "area" in part and "estudo" in part:
            return "area_estudo"
        if "ponto" in part and "campo" in part:
            return "pontos_de_campo"
        if "setor" in part:
            return "setores"
    for part in reversed(rel_parts):
        if part not in {"kml", "shp", "gpkg", "gdb", "geojson", "sig", "vetores"}:
            return part
    return _normalize_str(path.stem)


def curate_sgb_dataset(
    raw_dir: Path,
    include_field_forms: bool = False,
    include_index_map: bool = False,
) -> CuratedDatasetSelection:
    selection = CuratedDatasetSelection()
    if not raw_dir.exists():
        return selection

    all_files = sorted(p for p in raw_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    vector_candidates_by_theme: dict[str, list[Path]] = {}

    for fpath in all_files:
        suffix = fpath.suffix.lower()
        norm_rel_path = _normalize_str(str(fpath.relative_to(raw_dir)))

        if suffix in VECTOR_FORMAT_PRIORITY:
            theme = _infer_vector_theme(fpath, raw_dir)
            vector_candidates_by_theme.setdefault(theme, []).append(fpath)
            continue

        if suffix in IMAGE_EXTENSIONS:
            if "ponto" in norm_rel_path or "foto" in norm_rel_path:
                combined_label = f"{fpath.parent.name} {fpath.stem}"
                tokens = extract_point_code_tokens(combined_label)
                exif_pt = extract_exif_gps_point(fpath)
                selection.field_photos.append(
                    FieldPhotoAsset(path=fpath, normalized_tokens=tokens, exif_point_wgs84=exif_pt)
                )
            else:
                selection.skipped_files.append((fpath,"Image outside Pontos_de_campo/fotos"))
            continue

        if suffix == ".pdf":
            if "anexo 2" in norm_rel_path or "cartas por setor" in norm_rel_path or "cartas/" in norm_rel_path:
                if include_index_map and "mapa indice" in norm_rel_path:
                    selection.selected_pdfs.append(fpath)
                else:
                    selection.skipped_files.append((fpath, "Cartographic PDF redundant with GIS layers (Annex 2)"))
            elif "anexo 1" in norm_rel_path or "formulario" in norm_rel_path:
                if include_field_forms:
                    selection.selected_pdfs.append(fpath)
                else:
                    selection.skipped_files.append((fpath, "Field form omitted by default"))
            else:
                selection.selected_pdfs.append(fpath)
            continue

        if suffix in RASTER_EXTENSIONS:
            selection.selected_rasters.append(fpath)

    for theme, candidates in sorted(vector_candidates_by_theme.items()):
        candidates_sorted = sorted(
            candidates,
            key=lambda p: (VECTOR_FORMAT_PRIORITY.get(p.suffix.lower(), 99), str(p)),
        )
        best_rank = VECTOR_FORMAT_PRIORITY.get(candidates_sorted[0].suffix.lower(), 99)
        for cand in candidates_sorted:
            rank = VECTOR_FORMAT_PRIORITY.get(cand.suffix.lower(), 99)
            if rank == best_rank:
                selection.selected_vectors.append(cand)
            else:
                selection.skipped_files.append(
                    (cand, f"Redundant vector format for '{theme}'")
                )

    return selection


def match_photos_to_feature(
    attributes: dict[str, Any],
    geometry_wgs84: Any,
    field_photos: list[FieldPhotoAsset],
    max_exif_distance_deg: float = 0.0005,
) -> list[str]:
    if not field_photos:
        return []
    feature_tokens: set[str] = set()
    for col_name, val in attributes.items():
        if val is None:
            continue
        col_norm = _normalize_str(col_name)
        val_str = str(val).strip()
        if any(k in col_norm for k in ("ponto", "cod", "id", "est", "nome", "name", "sigla", "pt")):
            feature_tokens.update(extract_point_code_tokens(val_str))
        elif re.search(r"\b(pt|ponto|est)[-_\s]*\d+\b", _normalize_str(val_str)):
            feature_tokens.update(extract_point_code_tokens(val_str))

    matched_paths: list[str] = []
    for photo in field_photos:
        if feature_tokens and (feature_tokens & photo.normalized_tokens):
            matched_paths.append(str(photo.path))
            continue
        if photo.exif_point_wgs84 is not None and geometry_wgs84 is not None:
            if geometry_wgs84.distance(photo.exif_point_wgs84) <= max_exif_distance_deg:
                matched_paths.append(str(photo.path))

    return sorted(set(matched_paths))
