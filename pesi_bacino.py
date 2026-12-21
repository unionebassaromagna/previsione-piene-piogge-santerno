"""
pesi_bacino.py
Calcola e salva i pesi areali dei pluviometri sul bacino (e sugli eventuali
sotto-bacini) del Fiume Santerno tramite metodo IDW (Inverse Distance Weighting)
su griglia regolare interna al bacino.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import geopandas as gpd

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_CACHE_PATH = BASE_DIR / "pesi_santerno.json"
METRIC_CRS = "EPSG:25832"  # ETRS89 / UTM zone 32N (distanze e aree in metri)
DEFAULT_IDW_K_NEAREST = 4


def load_rain_gauges(gauges_path: Path) -> gpd.GeoDataFrame:
    """
    Carica l'anagrafica dei pluviometri da CSV o GeoJSON/JSON.
    Accetta colonne flessibili per id, nome, latitudine e longitudine.
    """
    import geopandas as gpd

    if not gauges_path.exists():
        raise FileNotFoundError(f"File anagrafica pluviometri non trovato: {gauges_path}")

    if gauges_path.suffix.lower() in {".geojson", ".json"}:
        gdf = gpd.read_file(gauges_path)
        if gdf.empty:
            raise ValueError(f"File anagrafica pluviometri vuoto: {gauges_path}")
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        gdf_wgs = gdf.to_crs("EPSG:4326")
        if "lon" not in gdf.columns:
            gdf["lon"] = gdf_wgs.geometry.x
        if "lat" not in gdf.columns:
            gdf["lat"] = gdf_wgs.geometry.y
        id_col = next(
            (c for c in gdf.columns if c.lower().strip() in {"station_id", "id_stazione", "codice", "id", "stazione", "nome"}),
            None,
        )
        gdf["station_id"] = (
            gdf[id_col].astype(str).str.strip()
            if id_col
            else [f"PLUV_{i + 1}" for i in range(len(gdf))]
        )
        return gdf.to_crs(METRIC_CRS)

    df = pd.read_csv(gauges_path)
    col_map = {c.lower().strip(): c for c in df.columns}
    lat_col = next((col_map[k] for k in ("lat", "latitudine", "y", "coord_y") if k in col_map), None)
    lon_col = next((col_map[k] for k in ("lon", "longitudine", "x", "coord_x") if k in col_map), None)
    id_col = next(
        (col_map[k] for k in ("station_id", "id_stazione", "codice", "id", "stazione", "nome") if k in col_map),
        None,
    )

    if not lat_col or not lon_col:
        raise ValueError(
            "Impossibile individuare le colonne di latitudine/longitudine nel file anagrafica pluviometri."
        )

    df = df.dropna(subset=[lat_col, lon_col]).copy()
    df["lat"] = pd.to_numeric(df[lat_col], errors="coerce")
    df["lon"] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("Nessun pluviometro valido con coordinate numeriche.")

    df["station_id"] = (
        df[id_col].astype(str).str.strip()
        if id_col
        else [f"PLUV_{i + 1}" for i in range(len(df))]
    )

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )
    return gdf.to_crs(METRIC_CRS)


def _generate_grid_points_inside(geom, spacing_m: float = 500.0) -> np.ndarray:
    """
    Genera punti (x, y) su griglia regolare di passo `spacing_m` (in metri)
    che ricadono all'interno della geometria `geom`.
    """
    minx, miny, maxx, maxy = geom.bounds
    xs = np.arange(minx + spacing_m * 0.5, maxx, spacing_m)
    ys = np.arange(miny + spacing_m * 0.5, maxy, spacing_m)
    if len(xs) == 0 or len(ys) == 0:
        c = geom.centroid
        return np.array([[c.x, c.y]], dtype=float)

    xx, yy = np.meshgrid(xs, ys)
    cand_x = xx.ravel()
    cand_y = yy.ravel()

    # Filtro rapido tramite bounding box o contains
    from shapely.geometry import Point

    pts = [Point(float(x), float(y)) for x, y in zip(cand_x, cand_y)]
    inside_mask = np.array([geom.covers(p) for p in pts], dtype=bool)

    if not inside_mask.any():
        c = geom.centroid
        return np.array([[c.x, c.y]], dtype=float)

    return np.column_stack([cand_x[inside_mask], cand_y[inside_mask]])


def _idw_weights_for_geometry(
    geom,
    gauge_xy: np.ndarray,
    gauge_ids: List[str],
    power: float = 2.0,
    spacing_m: float = 500.0,
    min_dist_m: float = 100.0,
    k_nearest: Optional[int] = DEFAULT_IDW_K_NEAREST,
    min_weight: float = 1e-4,
) -> Tuple[Dict[str, float], int]:
    """
    Calcola il peso medio IDW di ciascun pluviometro su `geom`:
    1. Crea i punti della griglia dentro `geom`.
    2. Per ogni punto mantiene eventualmente i `k_nearest` pluviometri più vicini,
       calcola w_i = 1 / max(d_i, min_dist_m)^power e normalizza (somma = 1).
    3. Fa la media dei pesi su tutti i punti interni a `geom`, filtra `< min_weight` e rinormalizza.
    """
    grid_xy = _generate_grid_points_inside(geom, spacing_m=spacing_m)
    n_pts = len(grid_xy)

    # Matrice distanze: forma (n_grid_points, n_gauges)
    dx = grid_xy[:, 0:1] - gauge_xy[:, 0:1].T
    dy = grid_xy[:, 1:2] - gauge_xy[:, 1:2].T
    dist = np.hypot(dx, dy)
    dist_safe = np.maximum(dist, float(min_dist_m))

    inv_p = 1.0 / (dist_safe ** float(power))
    if k_nearest is not None and 0 < int(k_nearest) < len(gauge_ids):
        k = int(k_nearest)
        idx_part = np.argpartition(dist, k, axis=1)[:, :k]
        mask_k = np.zeros_like(dist, dtype=bool)
        mask_k[np.arange(n_pts)[:, None], idx_part] = True
        inv_p = np.where(mask_k, inv_p, 0.0)

    row_sums = inv_p.sum(axis=1, keepdims=True)
    norm_w = inv_p / np.where(row_sums > 0.0, row_sums, 1.0)

    mean_w = norm_w.mean(axis=0)
    tot = float(mean_w.sum())
    if tot <= 0.0:
        return {}, n_pts

    mean_w = mean_w / tot
    filtered = [
        (gid, float(w))
        for gid, w in sorted(zip(gauge_ids, mean_w), key=lambda kv: kv[1], reverse=True)
        if float(w) >= float(min_weight)
    ]
    filt_tot = sum(w for _, w in filtered)
    if filt_tot <= 0.0:
        return {}, n_pts
    weights_dict = {gid: round(w / filt_tot, 6) for gid, w in filtered}
    return weights_dict, n_pts


def compute_idw_weights(
    basin_shp_path: Union[Path, Iterable[Path]],
    gauges_gdf: gpd.GeoDataFrame,
    power: float = 2.0,
    spacing_m: float = 500.0,
    min_dist_m: float = 100.0,
    max_buffer_m: float = 35_000.0,
    k_nearest: Optional[int] = DEFAULT_IDW_K_NEAREST,
) -> dict:
    """
    Calcola i pesi IDW dei pluviometri sull'intero bacino del Fiume Santerno
    e sui singoli sotto-bacini eventualmente presenti negli shapefile.
    """
    import geopandas as gpd

    shp_paths = [basin_shp_path] if isinstance(basin_shp_path, Path) else list(basin_shp_path)
    if not shp_paths:
        raise ValueError("Nessuno shapefile bacino specificato.")

    frames = []
    for shp in shp_paths:
        if not shp.exists():
            raise FileNotFoundError(f"Shapefile bacino non trovato: {shp}")
        gdf_part = gpd.read_file(shp)
        if gdf_part.empty:
            raise ValueError(f"Shapefile bacino vuoto: {shp}")
        if gdf_part.crs is None:
            gdf_part = gdf_part.set_crs("EPSG:4326")
        gdf_part = gdf_part.to_crs(METRIC_CRS)
        gdf_part["_source_stem"] = shp.stem
        frames.append(gdf_part)

    basin_metric = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=METRIC_CRS)
    basin_metric = basin_metric[basin_metric.geometry.notna() & (~basin_metric.geometry.is_empty)].copy()
    basin_metric["geometry"] = basin_metric.geometry.buffer(0)

    total_basin_geom = basin_metric.geometry.union_all()
    gauges_m = gauges_gdf.to_crs(METRIC_CRS)

    # Filtra pluviometri entro `max_buffer_m` dal bacino per evitare stazioni troppo lontane
    search_area = total_basin_geom.buffer(float(max_buffer_m))
    gauges_near = gauges_m[gauges_m.geometry.intersects(search_area)].copy().reset_index(drop=True)
    if gauges_near.empty:
        gauges_near = gauges_m.copy().reset_index(drop=True)
    if gauges_near.empty:
        raise ValueError("Nessun pluviometro disponibile per il calcolo IDW.")

    gauge_xy = np.column_stack([gauges_near.geometry.x.to_numpy(), gauges_near.geometry.y.to_numpy()])
    gauge_ids = gauges_near["station_id"].astype(str).tolist()

    basin_weights, n_grid_pts = _idw_weights_for_geometry(
        geom=total_basin_geom,
        gauge_xy=gauge_xy,
        gauge_ids=gauge_ids,
        power=power,
        spacing_m=spacing_m,
        min_dist_m=min_dist_m,
        k_nearest=k_nearest,
    )

    subbasins: Dict[str, dict] = {}
    name_col = next(
        (c for c in basin_metric.columns if c.lower().strip() in {"nome", "name", "bacino", "subbasin", "denom"}),
        None,
    )
    for idx_b, b_row in basin_metric.iterrows():
        raw_stem = str(b_row.get("_source_stem") or f"Subbacino_{idx_b + 1}")
        default_name = "Santerno" if "santerno" in raw_stem.lower() and len(basin_metric) == 1 else raw_stem
        sb_name = str(b_row[name_col]).strip() if name_col and b_row[name_col] else default_name
        sb_weights, sb_pts = _idw_weights_for_geometry(
            geom=b_row.geometry,
            gauge_xy=gauge_xy,
            gauge_ids=gauge_ids,
            power=power,
            spacing_m=spacing_m,
            min_dist_m=min_dist_m,
            k_nearest=k_nearest,
        )
        if sb_weights:
            subbasins[sb_name] = {
                "area_km2": round(float(b_row.geometry.area) / 1_000_000.0, 2),
                "grid_points": sb_pts,
                "weights": sb_weights,
            }

    # Suddivisione geometrica fisica del bacino montano-collinare lungo l'asse SW->NE del Santerno:
    # - Alto_Firenzuola: testata appenninica chiusa a Firenzuola Idro (~138 km²)
    # - Medio_CastelDelRio: bacino intermedio Firenzuola Idro -> Borgo Tossignano (~195 km²)
    # - Monte_BorgoTossignano: intero bacino contribuente a Borgo Tossignano (~332 km²)
    from shapely.geometry import Polygon

    total_wgs = gpd.GeoSeries([total_basin_geom], crs=METRIC_CRS).to_crs("EPSG:4326").iloc[0].buffer(0)

    def _band_polygon_wgs(c_lo: float, c_hi: float) -> Polygon:
        x0, x1 = 10.8, 12.2
        return Polygon([
            (x0, c_lo - 0.75 * x0),
            (x1, c_lo - 0.75 * x1),
            (x1, c_hi - 0.75 * x1),
            (x0, c_hi - 0.75 * x0),
        ])

    sector_defs = [
        ("Alto_Firenzuola", 0.0, 52.685),
        ("Medio_CastelDelRio", 52.685, 52.970),
        ("Monte_BorgoTossignano", 0.0, 52.970),
    ]
    for sec_name, c_lo, c_hi in sector_defs:
        sec_wgs = total_wgs.intersection(_band_polygon_wgs(c_lo, c_hi))
        if sec_wgs.is_empty:
            continue
        sec_m = gpd.GeoSeries([sec_wgs], crs="EPSG:4326").to_crs(METRIC_CRS).iloc[0]
        sec_w, sec_pts = _idw_weights_for_geometry(
            geom=sec_m,
            gauge_xy=gauge_xy,
            gauge_ids=gauge_ids,
            power=power,
            spacing_m=spacing_m,
            min_dist_m=min_dist_m,
            k_nearest=k_nearest,
        )
        if sec_w:
            subbasins[sec_name] = {
                "area_km2": round(float(sec_m.area) / 1_000_000.0, 2),
                "grid_points": sec_pts,
                "weights": sec_w,
            }

    active_ids = set(basin_weights.keys())
    for sb_info in subbasins.values():
        active_ids.update(sb_info.get("weights", {}).keys())

    gauges_wgs = gauges_near.to_crs("EPSG:4326")
    return {
        "basin": "Fiume Santerno",
        "method": "IDW",
        "power": float(power),
        "k_nearest": None if k_nearest is None else int(k_nearest),
        "spacing_m": float(spacing_m),
        "min_dist_m": float(min_dist_m),
        "crs": METRIC_CRS,
        "basin_area_km2": round(float(total_basin_geom.area) / 1_000_000.0, 2),
        "grid_points": n_grid_pts,
        "weights": basin_weights,
        "subbasins": subbasins,
        "gauges": [
            {
                "station_id": str(r["station_id"]),
                "lat": round(float(pt.y), 6),
                "lon": round(float(pt.x), 6),
            }
            for (_, r), pt in zip(gauges_near.iterrows(), gauges_wgs.geometry)
            if str(r["station_id"]) in active_ids
        ],
    }


def active_weights(base_weights: Dict[str, float], available_stations: Iterable[str]) -> Dict[str, float]:
    """
    Rinormalizza i pesi sui soli pluviometri effettivamente disponibili in un dato istante.
    """
    avail = set(available_stations)
    filtered = {k: float(v) for k, v in base_weights.items() if k in avail and float(v) > 0.0}
    tot = sum(filtered.values())
    if tot <= 0.0:
        return {}
    return {k: v / tot for k, v in filtered.items()}


def save_weights_cache(payload: dict, out_path: Path = WEIGHTS_CACHE_PATH) -> None:
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_weights_cache(path: Path = WEIGHTS_CACHE_PATH) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _find_default_basin_shps(base_dir: Path) -> List[Path]:
    shp_files = sorted(base_dir.glob("*.shp"))
    matched = [p for p in shp_files if any(k in p.stem.lower() for k in ("santerno",))]
    if matched:
        return matched
    return [shp_files[0]] if shp_files else []


def main() -> None:
    shp_paths = _find_default_basin_shps(BASE_DIR)
    gauges_candidates = [
        BASE_DIR / "pluviometri_arpae.csv",
        BASE_DIR / "stazioni_pluviometriche.csv",
        BASE_DIR / "pluviometri.geojson",
    ]
    gauges_path = next((p for p in gauges_candidates if p.exists()), None)

    if not shp_paths or gauges_path is None:
        print("Setup IDW pronto: inserisci nella cartella del progetto:")
        print("  1. Lo shapefile del bacino del Santerno (*.shp + .dbf/.shx/.prj)")
        print("  2. Il file anagrafica pluviometri (es. pluviometri_arpae.csv con colonne id/nome, lat, lon)")
        print("\nPuoi anche richiamare compute_idw_weights(shp_path, gauges_gdf, power=2.0, spacing_m=500.0) direttamente.")
        return

    gauges_gdf = load_rain_gauges(gauges_path)
    payload = compute_idw_weights(
        shp_paths,
        gauges_gdf,
        power=2.0,
        spacing_m=500.0,
        k_nearest=DEFAULT_IDW_K_NEAREST,
    )
    save_weights_cache(payload, WEIGHTS_CACHE_PATH)
    print(f"Calcolo IDW completato ({payload['grid_points']} punti griglia). Salvato in: {WEIGHTS_CACHE_PATH.name}")
    for k, w in list(payload["weights"].items())[:15]:
        print(f"  - {k}: {w:.4f}")


if __name__ == "__main__":
    main()
