"""
meteo_arpae_rt.py
Gestisce la lettura dei JSON dei 3 modelli meteorologici (previsioni a +48h),
il calcolo della pioggia areale oraria e cumulata sul bacino del Fiume Santerno
tramite i pesi IDW di `pesi_santerno.json` (`active_weights`), e la
costruzione della serie unificata osservato + previsto su indice continuo UTC.
"""

from __future__ import annotations

import gzip
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from pesi_bacino import WEIGHTS_CACHE_PATH, active_weights, load_weights_cache

BASE_DIR = Path(__file__).resolve().parent
ARPAE_STORICO_BASE_URL = "https://dati-simc.arpae.it/opendata/osservati/meteo/storico"
ALLERTAMETEO_BASE_URL = "https://allertameteo.regione.emilia-romagna.it/o/api/allerta/get-sensor-values-no-time"
ALLERTAMETEO_VAR_HYDRO = "254,0,0/1,-,-,-/B13215"
ALLERTAMETEO_VAR_PRECIP = "1,0,3600/1,-,-,-/B13011"
OPENMETEO_AROME_URL = "https://api.open-meteo.com/v1/meteofrance"
DEFAULT_AROME_JSON_PATH = BASE_DIR / "modelli_meteo" / "arome.json"
OPENMETEO_MODELS: Dict[str, dict] = {
    "arome": {
        "label": "AROME (Météo-France / Open-Meteo)",
        "url": "https://api.open-meteo.com/v1/meteofrance",
        "extra_params": {},
        "out_path": BASE_DIR / "modelli_meteo" / "arome.json",
    },
    "italia_meteo_arpae": {
        "label": "ICON 2I (Open-Meteo)",
        "url": "https://api.open-meteo.com/v1/forecast",
        "extra_params": {"models": "italia_meteo_arpae_icon_2i"},
        "out_path": BASE_DIR / "modelli_meteo" / "italia_meteo_arpae.json",
    },
    "dwd_icon": {
        "label": "ICON D2 (Open-Meteo)",
        "url": "https://api.open-meteo.com/v1/dwd-icon",
        "extra_params": {},
        "out_path": BASE_DIR / "modelli_meteo" / "dwd_icon.json",
    },
}
SANTERNO_HYDRO_STATIONS = (
    "Firenzuola Idro",
    "Borgo Tossignano",
    "Codrignano",
    "Imola",
    "Mordano",
    "S.Agata",
    "S.Bernardino",
)

# File JSON di sistema già presenti nel progetto (da escludere nella ricerca modelli)
SYSTEM_JSON_NAMES = {
    "analisi_risultati.json",
    "metriche_univariato.json",
    "metriche_pioggia_livello.json",
    "propagazione_picchi.json",
    "pesi_santerno.json",
}

PRECIP_KEYS = (
    "precip",
    "precipitation",
    "precipitazione",
    "pioggia",
    "rain",
    "tp",
    "mm",
    "valore",
    "value",
    "b13011",
)
TIME_KEYS = ("timestamp_utc", "timestamp", "time", "datetime", "date", "ora", "orario", "valid_time")
STATION_KEYS = ("station_id", "stazione", "station", "nome", "name", "id", "codice")


def _norm_name(name: str) -> str:
    txt = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    txt = re.sub(r"\.\s*", ". ", txt.lower().strip().replace("_", " "))
    return " ".join(txt.split())


def normalize_to_utc_naive(
    values: Iterable[Any],
    assume_tz: str = "UTC",
) -> pd.DatetimeIndex:
    """
    Converte una sequenza di timestamp in DatetimeIndex UTC (tz-naive),
    coerente con `timestamp_utc` usato in `dati_puliti_santerno.csv` e `modello_predittivo.py`.
    Se un timestamp contiene già il fuso (es. 'Z' o '+01:00'), lo converte in UTC;
    altrimenti assume `assume_tz` (default 'UTC').
    """
    idx = pd.to_datetime(list(values), errors="coerce", utc=False)
    if getattr(idx, "tz", None) is not None:
        return idx.tz_convert("UTC").tz_localize(None)

    # Verifica se gli elementi misti contengono stringhe con timezone
    parsed = []
    for v in values:
        ts = pd.to_datetime(v, errors="coerce")
        if pd.isna(ts):
            parsed.append(pd.NaT)
        elif ts.tzinfo is not None:
            parsed.append(ts.tz_convert("UTC").tz_localize(None))
        else:
            if assume_tz.upper() != "UTC":
                ts = ts.tz_localize(assume_tz).tz_convert("UTC").tz_localize(None)
            parsed.append(ts)
    return pd.DatetimeIndex(parsed, name="timestamp_utc")


def discover_model_json_files(base_dir: Path = BASE_DIR) -> List[Path]:
    """
    Cerca nella cartella del progetto (e in eventuali sottocartelle dedicate come
    `modelli_meteo`, `meteo`, `forecast`, `previsioni`) i file JSON dei modelli meteo,
    escludendo i JSON di sistema e `.venv`.
    """
    candidates: List[Path] = []
    search_dirs = [
        base_dir,
        base_dir / "modelli_meteo",
        base_dir / "meteo",
        base_dir / "forecast",
        base_dir / "previsioni",
    ]
    seen = set()
    for folder in search_dirs:
        if not folder.exists() or not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.json")):
            if p.name in SYSTEM_JSON_NAMES:
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(p)
    return candidates


def _build_station_alias_map(known_stations: Optional[Iterable[str]]) -> Dict[str, str]:
    if not known_stations:
        return {}
    return {_norm_name(s): str(s) for s in known_stations}


def _resolve_station_name(raw_name: str, alias_map: Dict[str, str]) -> str:
    norm = _norm_name(raw_name)
    return alias_map.get(norm, str(raw_name).strip())


def _extract_series_from_dict(obj: Mapping[str, Any], assume_tz: str) -> Optional[pd.Series]:
    """Estrae una serie (index=timestamp_utc, values=mm) da un dizionario stazione."""
    # Caso {timestamp_str: valore_numerico, ...}
    if obj and all(not isinstance(v, (dict, list)) for v in obj.values()):
        idx = normalize_to_utc_naive(obj.keys(), assume_tz=assume_tz)
        vals = pd.to_numeric(list(obj.values()), errors="coerce")
        s = pd.Series(vals, index=idx, dtype=float)
        return s[~s.index.isna()]

    # Caso Open-Meteo / liste parallele: {"time": [...], "precipitation": [...]}
    t_key = next((k for k in obj if _norm_name(k) in TIME_KEYS), None)
    p_key = next((k for k in obj if _norm_name(k) in PRECIP_KEYS), None)
    if t_key and p_key and isinstance(obj[t_key], list) and isinstance(obj[p_key], list):
        n = min(len(obj[t_key]), len(obj[p_key]))
        idx = normalize_to_utc_naive(obj[t_key][:n], assume_tz=assume_tz)
        vals = pd.to_numeric(obj[p_key][:n], errors="coerce")
        s = pd.Series(vals, index=idx, dtype=float)
        return s[~s.index.isna()]

    # Caso nested {"hourly": {...}}
    if "hourly" in obj and isinstance(obj["hourly"], Mapping):
        return _extract_series_from_dict(obj["hourly"], assume_tz=assume_tz)

    # Caso {"data": [...]} o {"values": [...]}
    for list_key in ("data", "values", "series", "forecast", "previsioni"):
        if list_key in obj and isinstance(obj[list_key], list):
            rows = obj[list_key]
            times, vals = [], []
            for item in rows:
                if not isinstance(item, Mapping):
                    continue
                tk = next((k for k in item if _norm_name(k) in TIME_KEYS), None)
                pk = next((k for k in item if _norm_name(k) in PRECIP_KEYS), None)
                if tk and pk:
                    times.append(item[tk])
                    vals.append(item[pk])
            if times:
                idx = normalize_to_utc_naive(times, assume_tz=assume_tz)
                s = pd.Series(pd.to_numeric(vals, errors="coerce"), index=idx, dtype=float)
                return s[~s.index.isna()]

    return None


def parse_model_forecast_json(
    json_path: Path,
    known_stations: Optional[Iterable[str]] = None,
    assume_tz: str = "UTC",
    max_hours: int = 48,
) -> pd.DataFrame:
    """
    Legge un file JSON di previsione meteo (fino a `max_hours` ore) e restituisce
    un DataFrame orario con index `timestamp_utc` e colonne = nomi stazioni.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"File JSON modello meteo non trovato: {json_path}")

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    alias_map = _build_station_alias_map(known_stations)
    station_series: Dict[str, pd.Series] = {}

    if isinstance(raw, Mapping):
        # Eventuale wrapper di livello superiore
        container = raw
        for wrap_key in ("stations", "stazioni", "pluviometri", "forecasts", "data"):
            if wrap_key in raw and isinstance(raw[wrap_key], (Mapping, list)):
                container = raw[wrap_key]
                break

        if isinstance(container, Mapping):
            # Caso singola stazione Open-Meteo top-level
            if "hourly" in container or (
                any(_norm_name(k) in TIME_KEYS for k in container)
                and any(_norm_name(k) in PRECIP_KEYS for k in container)
            ):
                st_name = str(
                    raw.get("station_id")
                    or raw.get("stazione")
                    or raw.get("name")
                    or json_path.stem
                )
                s = _extract_series_from_dict(container, assume_tz=assume_tz)
                if s is not None and not s.empty:
                    station_series[_resolve_station_name(st_name, alias_map)] = s
            else:
                for st_key, st_val in container.items():
                    if isinstance(st_val, Mapping):
                        s = _extract_series_from_dict(st_val, assume_tz=assume_tz)
                        if s is not None and not s.empty:
                            station_series[_resolve_station_name(st_key, alias_map)] = s
                    elif isinstance(st_val, list):
                        s = _extract_series_from_dict({"data": st_val}, assume_tz=assume_tz)
                        if s is not None and not s.empty:
                            station_series[_resolve_station_name(st_key, alias_map)] = s
        elif isinstance(container, list):
            raw = container

    if isinstance(raw, list):
        # Lista di record: [{station_id, timestamp, precip}, ...] oppure [{station_id, hourly/data...}]
        flat_rows: List[Tuple[str, Any, Any]] = []
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            sk = next((k for k in item if _norm_name(k) in STATION_KEYS), None)
            if not sk:
                continue
            st_name = _resolve_station_name(str(item[sk]), alias_map)
            tk = next((k for k in item if _norm_name(k) in TIME_KEYS), None)
            pk = next((k for k in item if _norm_name(k) in PRECIP_KEYS), None)
            if tk and pk:
                flat_rows.append((st_name, item[tk], item[pk]))
            else:
                s = _extract_series_from_dict(item, assume_tz=assume_tz)
                if s is not None and not s.empty:
                    station_series[st_name] = s

        if flat_rows:
            tmp_df = pd.DataFrame(flat_rows, columns=["station", "time", "precip"])
            tmp_df["timestamp_utc"] = normalize_to_utc_naive(tmp_df["time"], assume_tz=assume_tz)
            tmp_df["precip"] = pd.to_numeric(tmp_df["precip"], errors="coerce")
            tmp_df = tmp_df.dropna(subset=["timestamp_utc"])
            piv = tmp_df.pivot_table(
                index="timestamp_utc", columns="station", values="precip", aggfunc="mean"
            )
            for col in piv.columns:
                station_series[str(col)] = piv[col]

    if not station_series:
        raise ValueError(f"Nessuna serie pluviometrica valida trovata in: {json_path}")

    df = pd.DataFrame(station_series).sort_index()
    df.index.name = "timestamp_utc"
    # Raggruppa eventuali duplicati temporali e riallinea a passo orario
    df = df.groupby(level=0).mean()
    df = df.clip(lower=0.0)
    if max_hours > 0 and len(df) > max_hours:
        df = df.iloc[:max_hours]
    return df


SUBBASIN_RAIN_COLS: Tuple[str, ...] = (
    "pioggia_firenzuola_mm",
    "pioggia_alto_mm",
    "pioggia_medio_mm",
    "pioggia_monte_bt_mm",
)

ALL_RAIN_COLS: Tuple[str, ...] = (
    "pioggia_totale_mm",
    "pioggia_santerno_mm",
    *SUBBASIN_RAIN_COLS,
)


def build_subbasin_weight_maps(weights_payload: dict) -> Dict[str, Dict[str, float]]:
    """
    Restituisce le mappe di pesi IDW geometrici per i sotto-bacini fisici di monte
    del Fiume Santerno salvati in `pesi_santerno.json` (`Alto_Firenzuola`,
    `Medio_CastelDelRio`, `Monte_BorgoTossignano`), con fallback automatico per
    coordinate qualora non presenti nel payload.
    """
    total_w = weights_payload.get("weights", {})
    subbasins = weights_payload.get("subbasins", {})

    sb_alto = subbasins.get("Alto_Firenzuola", {}).get("weights")
    sb_medio = subbasins.get("Medio_CastelDelRio", {}).get("weights")
    sb_upbt = subbasins.get("Monte_BorgoTossignano", {}).get("weights")

    if sb_alto and sb_medio and sb_upbt:
        return {
            "pioggia_firenzuola_mm": sb_alto,
            "pioggia_alto_mm": sb_alto,
            "pioggia_medio_mm": sb_medio,
            "pioggia_monte_bt_mm": sb_upbt,
        }

    coords = {
        str(g["station_id"]): (float(g["lat"]), float(g["lon"]))
        for g in weights_payload.get("gauges", [])
        if g.get("lat") is not None and g.get("lon") is not None
    }
    alto_w = {k: float(v) for k, v in total_w.items() if k in coords and (coords[k][0] + 0.75 * coords[k][1]) <= 52.685}
    medio_w = {k: float(v) for k, v in total_w.items() if k in coords and 52.685 < (coords[k][0] + 0.75 * coords[k][1]) <= 52.970}
    monte_bt_w = {k: float(v) for k, v in total_w.items() if k in coords and (coords[k][0] + 0.75 * coords[k][1]) <= 52.970}

    return {
        "pioggia_firenzuola_mm": alto_w or total_w,
        "pioggia_alto_mm": alto_w or total_w,
        "pioggia_medio_mm": medio_w or total_w,
        "pioggia_monte_bt_mm": monte_bt_w or total_w,
    }


def compute_areal_rainfall(
    station_precip_df: pd.DataFrame,
    weights_payload: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Calcola la pioggia areale oraria e cumulata per il bacino del Fiume Santerno
    e per i suoi sotto-bacini di monte:
    - `pioggia_totale_mm`, `cumulata_totale_mm`
    - `pioggia_santerno_mm`, `cumulata_santerno_mm`
    - `pioggia_firenzuola_mm`, `pioggia_alto_mm`, `pioggia_medio_mm`, `pioggia_monte_bt_mm`
    rinormalizzando i pesi ad ogni istante tramite `active_weights()`.
    """
    if weights_payload is None:
        weights_payload = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights_payload is None:
        raise FileNotFoundError(
            f"File pesi IDW non trovato ({WEIGHTS_CACHE_PATH}). Esegui prima pesi_bacino.py."
        )

    total_w = weights_payload.get("weights", {})
    subbasins = weights_payload.get("subbasins", {})
    santerno_w = subbasins.get("Santerno", {}).get("weights", total_w)
    sector_w_maps = build_subbasin_weight_maps(weights_payload)

    # Mappa colonne tollerante verso i nomi presenti in pesi_santerno.json
    col_lookup = {_norm_name(c): c for c in station_precip_df.columns}

    def _eval_row(row: pd.Series, base_w: Dict[str, float]) -> Tuple[float, int]:
        avail_vals: Dict[str, float] = {}
        for st_name in base_w:
            col = st_name if st_name in row.index else col_lookup.get(_norm_name(st_name))
            if col is not None:
                val = row[col]
                if pd.notna(val):
                    avail_vals[st_name] = max(0.0, float(val))
        if not avail_vals:
            return np.nan, 0
        renorm = active_weights(base_w, avail_vals.keys())
        if not renorm:
            return np.nan, 0
        areal = sum(avail_vals[k] * w for k, w in renorm.items())
        return round(float(areal), 4), len(renorm)

    records = []
    for ts, row in station_precip_df.iterrows():
        p_tot, n_tot = _eval_row(row, total_w)
        p_san, n_san = _eval_row(row, santerno_w)
        rec = {
            "timestamp_utc": ts,
            "pioggia_totale_mm": p_tot,
            "pioggia_santerno_mm": p_san,
            "n_stazioni_attive": n_tot,
            "n_stazioni_santerno": n_san,
        }
        for col_sb, w_sb in sector_w_maps.items():
            p_sb, _ = _eval_row(row, w_sb)
            rec[col_sb] = p_tot if pd.isna(p_sb) else p_sb
        records.append(rec)

    out = pd.DataFrame(records).set_index("timestamp_utc").sort_index()
    out["cumulata_totale_mm"] = out["pioggia_totale_mm"].fillna(0.0).cumsum().round(4)
    out["cumulata_santerno_mm"] = out["pioggia_santerno_mm"].fillna(0.0).cumsum().round(4)
    return out


def load_and_compute_models(
    model_paths: Optional[Mapping[str, Path]] = None,
    weights_payload: Optional[dict] = None,
    assume_tz: str = "UTC",
    max_hours: int = 48,
) -> Dict[str, pd.DataFrame]:
    """
    Carica i JSON dei modelli meteo (es. 3 modelli) e calcola la pioggia areale
    oraria e cumulata per ciascun modello + la media multi-modello ('ensemble_mean').
    """
    if weights_payload is None:
        weights_payload = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights_payload is None:
        raise FileNotFoundError(
            f"File pesi IDW non trovato ({WEIGHTS_CACHE_PATH}). Esegui prima pesi_bacino.py."
        )

    known_stations = list(weights_payload.get("weights", {}).keys())
    if model_paths is None:
        discovered = discover_model_json_files(BASE_DIR)
        model_paths = {p.stem: p for p in discovered}

    results: Dict[str, pd.DataFrame] = {}
    for model_name, path in model_paths.items():
        st_df = parse_model_forecast_json(
            Path(path),
            known_stations=known_stations,
            assume_tz=assume_tz,
            max_hours=max_hours,
        )
        results[model_name] = compute_areal_rainfall(st_df, weights_payload=weights_payload)

    if results:
        cols = [c for c in ALL_RAIN_COLS if all(c in df.columns for df in results.values())]
        stacked = pd.concat({m: df[cols] for m, df in results.items()}, axis=1)
        ens = pd.DataFrame(index=stacked.index)
        for c in cols:
            ens[c] = stacked.xs(c, level=1, axis=1).mean(axis=1).round(4)
        ens["cumulata_totale_mm"] = ens["pioggia_totale_mm"].fillna(0.0).cumsum().round(4)
        ens["cumulata_santerno_mm"] = ens["pioggia_santerno_mm"].fillna(0.0).cumsum().round(4)
        results["ensemble_mean"] = ens

    return results


def fetch_arpae_observed_precip(
    stations: Iterable[str],
    year_month: Optional[str] = None,
    last_hours: int = 48,
    local_gz_path: Optional[Path] = None,
    raw_gz_bytes: Optional[bytes] = None,
) -> pd.DataFrame:
    """
    Scarica (o legge da `.json.gz` locale / bytes in memoria) le ultime osservazioni
    orarie di precipitazione (codice WMO BUFR B13011, timerange [1, 0, 3600]) da ARPAE SIMC
    per le stazioni richieste. Restituisce un DataFrame con index `timestamp_utc`.
    """
    target_norm = {_norm_name(s): str(s) for s in stations}
    if not target_norm:
        return pd.DataFrame()

    if raw_gz_bytes is not None:
        raw_bytes = raw_gz_bytes
    elif local_gz_path is not None and local_gz_path.exists():
        raw_bytes = local_gz_path.read_bytes()
    else:
        if year_month is None:
            year_month = pd.Timestamp.utcnow().strftime("%Y-%m")
        url = f"{ARPAE_STORICO_BASE_URL}/{year_month}.json.gz"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        raw_bytes = resp.content

    rows: List[Tuple[pd.Timestamp, str, float]] = []
    text = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        data = rec.get("data", [])
        if not data:
            continue
        meta = data[0].get("vars", {})
        st_raw = meta.get("B01019", {}).get("v")
        if not st_raw:
            continue
        st_canonical = target_norm.get(_norm_name(st_raw))
        if not st_canonical:
            continue

        # Cerca precipitazione oraria (timerange [1, 0, 3600])
        val_1h = None
        for entry in data[1:]:
            tr = entry.get("timerange")
            v_dict = entry.get("vars", {})
            if tr == [1, 0, 3600] and "B13011" in v_dict:
                val_1h = v_dict["B13011"].get("v")
                break
        if val_1h is None:
            continue

        ts = pd.to_datetime(rec.get("date"), utc=True).tz_localize(None)
        rows.append((ts, st_canonical, max(0.0, float(val_1h))))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["timestamp_utc", "station", "precip"])
    piv = df.pivot_table(index="timestamp_utc", columns="station", values="precip", aggfunc="mean").sort_index()
    if last_hours > 0 and len(piv) > last_hours:
        piv = piv.iloc[-last_hours:]
    return piv


def fetch_arpae_observed_levels(
    stations: Iterable[str] = SANTERNO_HYDRO_STATIONS,
    year_month: Optional[str] = None,
    last_hours: int = 48,
    local_gz_path: Optional[Path] = None,
    raw_gz_bytes: Optional[bytes] = None,
    stale_hours: float = 3.0,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Scarica (o legge da `.json.gz` locale / bytes in memoria) gli ultimi livelli
    idrometrici osservati (codice WMO BUFR B13215, in metri) da ARPAE SIMC per
    le stazioni del Fiume Santerno.
    Restituisce `(levels_df, latest_info)` dove `latest_info[stazione]` contiene
    ultimo livello, orario UTC, età in ore e stato (`ok`, `dato_vecchio`, `mancante`).
    """
    st_list = [str(s) for s in stations]
    target_norm = {_norm_name(s): s for s in st_list}
    if "firenzuola idro" in target_norm:
        target_norm.setdefault("firenzuola", target_norm["firenzuola idro"])
    if not target_norm:
        return pd.DataFrame(), {}

    if raw_gz_bytes is not None:
        gz_bytes = raw_gz_bytes
    elif local_gz_path is not None and local_gz_path.exists():
        gz_bytes = local_gz_path.read_bytes()
    else:
        if year_month is None:
            year_month = pd.Timestamp.utcnow().strftime("%Y-%m")
        url = f"{ARPAE_STORICO_BASE_URL}/{year_month}.json.gz"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        gz_bytes = resp.content

    rows: List[Tuple[pd.Timestamp, str, float]] = []
    text = gzip.decompress(gz_bytes).decode("utf-8", errors="replace")
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        data = rec.get("data", [])
        if not data:
            continue
        meta = data[0].get("vars", {})
        st_raw = meta.get("B01019", {}).get("v")
        if not st_raw:
            continue
        st_canonical = target_norm.get(_norm_name(st_raw))
        if not st_canonical:
            continue

        lvl_val = None
        for entry in data[1:]:
            v_dict = entry.get("vars", {})
            if "B13215" in v_dict:
                lvl_val = v_dict["B13215"].get("v")
                if lvl_val is not None:
                    break
        if lvl_val is None:
            continue

        ts = pd.to_datetime(rec.get("date"), utc=True).tz_localize(None)
        rows.append((ts, st_canonical, float(lvl_val)))

    now_utc = pd.Timestamp.utcnow().tz_localize(None)
    if not rows:
        empty_info = {
            st: {"level_m": None, "time_utc": None, "age_hours": None, "is_recent": False, "status": "mancante"}
            for st in st_list
        }
        return pd.DataFrame(columns=st_list), empty_info

    df = pd.DataFrame(rows, columns=["timestamp_utc", "station", "level_m"])
    piv = df.pivot_table(index="timestamp_utc", columns="station", values="level_m", aggfunc="mean").sort_index()
    if last_hours > 0 and not piv.empty:
        cutoff = piv.index.max() - pd.Timedelta(hours=last_hours)
        piv = piv.loc[piv.index >= cutoff]

    latest_info: Dict[str, dict] = {}
    for st in st_list:
        if st in piv.columns and piv[st].notna().any():
            s_valid = piv[st].dropna()
            last_ts = s_valid.index[-1]
            last_val = round(float(s_valid.iloc[-1]), 2)
            age_h = round(max(0.0, (now_utc - last_ts).total_seconds() / 3600.0), 2)
            is_recent = age_h <= float(stale_hours)
            latest_info[st] = {
                "level_m": last_val,
                "time_utc": last_ts,
                "age_hours": age_h,
                "is_recent": bool(is_recent),
                "status": "ok" if is_recent else "dato_vecchio",
            }
        else:
            latest_info[st] = {
                "level_m": None,
                "time_utc": None,
                "age_hours": None,
                "is_recent": False,
                "status": "mancante",
            }

    return piv, latest_info


def build_unified_rainfall_series(
    observed_areal_df: Optional[pd.DataFrame],
    forecast_areal_df: pd.DataFrame,
    observed_hours: int = 48,
    forecast_hours: int = 48,
    fill_missing_with_zero: bool = False,
) -> pd.DataFrame:
    """
    Unisce gli ultimi valori osservati di pioggia areale (se disponibili) con
    la previsione a +48h su un indice temporale orario continuo in UTC.
    In caso di sovrapposizione temporale, dà priorità al dato osservato.
    """
    fc = forecast_areal_df.copy().sort_index()
    if forecast_hours > 0 and len(fc) > forecast_hours:
        fc = fc.iloc[:forecast_hours]
    fc["source"] = "previsto"

    if observed_areal_df is None or observed_areal_df.empty:
        unified = fc.copy()
    else:
        obs = observed_areal_df.copy().sort_index()
        if observed_hours > 0 and len(obs) > observed_hours:
            obs = obs.iloc[-observed_hours:]
        obs["source"] = "osservato"
        # Rimuovi da `fc` eventuali ore già coperte dall'osservato
        fc_after = fc[fc.index > obs.index.max()]
        unified = pd.concat([obs, fc_after], axis=0).sort_index()

    if not unified.empty:
        full_idx = pd.date_range(
            start=unified.index.min(),
            end=unified.index.max(),
            freq="1h",
            name="timestamp_utc",
        )
        unified = unified.reindex(full_idx)
        rain_cols = [c for c in ALL_RAIN_COLS if c in unified.columns]
        if fill_missing_with_zero:
            for c in rain_cols:
                unified[c] = unified[c].fillna(0.0)
        unified["source"] = unified["source"].fillna("mancante")

        for base_c, cum_c in (
            ("pioggia_totale_mm", "cumulata_totale_mm"),
            ("pioggia_santerno_mm", "cumulata_santerno_mm"),
        ):
            if base_c in unified.columns:
                unified[cum_c] = unified[base_c].fillna(0.0).cumsum().round(4)

    return unified


def _query_allertameteo_snapshot(variabile: str, ts_utc_naive: pd.Timestamp, timeout: int = 15) -> List[dict]:
    """Interroga l'endpoint Allerta Meteo Emilia-Romagna per uno specifico timestamp UTC."""
    ts_utc = ts_utc_naive.tz_localize("UTC") if ts_utc_naive.tzinfo is None else ts_utc_naive.tz_convert("UTC")
    ts_ms = int(ts_utc.timestamp() * 1000)
    resp = requests.get(
        ALLERTAMETEO_BASE_URL,
        params={"variabile": variabile, "time": str(ts_ms)},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


GAUGE_SUMMARY_HORIZONS = (3, 6, 12, 24, 36, 48)


def fetch_allertameteo_precip(
    stations: Iterable[str],
    last_hours: int = 48,
    timeout: int = 15,
    max_workers: int = 8,
) -> pd.DataFrame:
    """
    Fonte primaria real-time per i pluviometri (B13011, cumulata oraria mm)
    dall'endpoint ufficiale Allerta Meteo Emilia-Romagna (con download parallelo).
    """
    target_norm = {_norm_name(s): str(s) for s in stations}
    if not target_norm:
        return pd.DataFrame()

    now_h = pd.Timestamp.now("UTC").tz_localize(None).floor("1h")
    # Trova l'ultima ora pubblicata (controllando al massimo 3 ore indietro)
    latest_h = None
    first_items: List[dict] = []
    for offset in range(4):
        cand = now_h - pd.Timedelta(hours=offset)
        items = _query_allertameteo_snapshot(ALLERTAMETEO_VAR_PRECIP, cand, timeout=timeout)
        if any(isinstance(x, dict) and x.get("value") is not None for x in items[1:]):
            latest_h = cand
            first_items = items
            break

    if latest_h is None:
        return pd.DataFrame()

    n_hrs = max(1, int(last_hours))
    other_hours = [latest_h - pd.Timedelta(hours=h) for h in range(1, n_hrs)]

    snapshots: List[Tuple[pd.Timestamp, List[dict]]] = [(latest_h, first_items)]
    if other_hours:
        def _fetch_one(ts_h: pd.Timestamp) -> Tuple[pd.Timestamp, List[dict]]:
            try:
                return ts_h, _query_allertameteo_snapshot(ALLERTAMETEO_VAR_PRECIP, ts_h, timeout=timeout)
            except Exception:
                return ts_h, []

        with ThreadPoolExecutor(max_workers=min(max_workers, len(other_hours))) as ex:
            snapshots.extend(list(ex.map(_fetch_one, other_hours)))

    rows: List[Tuple[pd.Timestamp, str, float]] = []
    for ts_h, items in snapshots:
        for item in items[1:]:
            if not isinstance(item, dict):
                continue
            val = item.get("value")
            name = item.get("nomestaz")
            if val is None or not name:
                continue
            st_canonical = target_norm.get(_norm_name(name))
            if st_canonical:
                rows.append((ts_h, st_canonical, max(0.0, float(val))))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["timestamp_utc", "station", "precip"])
    piv = df.pivot_table(index="timestamp_utc", columns="station", values="precip", aggfunc="mean").sort_index()
    return piv


def build_rain_gauges_summary_table(
    obs_stations_df: Optional[pd.DataFrame] = None,
    weights_payload: Optional[dict] = None,
    model_paths: Optional[Mapping[str, Path]] = None,
    horizons: Sequence[int] = GAUGE_SUMMARY_HORIZONS,
) -> pd.DataFrame:
    """
    Costruisce una tabella riepilogativa completa di tutti i pluviometri di `pesi_santerno.json`,
    ordinati per peso IDW decrescente, con:
    - Peso IDW (%) sul bacino del Fiume Santerno
    - Pioggia cumulata osservata nelle ultime 3, 6, 12, 24, 36 e 48 ore (se disponibile)
    - Pioggia cumulata prevista da AROME, ICON D2 e ICON 2I per le prossime 3, 6, 12, 24, 36 e 48 ore.
    """
    if weights_payload is None:
        weights_payload = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights_payload is None:
        raise FileNotFoundError(
            f"File pesi IDW non trovato ({WEIGHTS_CACHE_PATH}). Esegui prima pesi_bacino.py."
        )

    w_tot: Dict[str, float] = weights_payload.get("weights", {})

    known_stations = list(w_tot.keys())
    if model_paths is None:
        discovered = discover_model_json_files(BASE_DIR)
        model_paths = {p.stem: p for p in discovered}

    model_label_map = {
        "arome": "AROME",
        "dwd_icon": "ICON D2",
        "italia_meteo_arpae": "ICON 2I",
    }

    now_utc = pd.Timestamp.now("UTC").tz_localize(None).floor("1h")
    parsed_models: Dict[str, pd.DataFrame] = {}
    for mk, mpath in model_paths.items():
        if mk not in model_label_map:
            continue
        try:
            df_m = parse_model_forecast_json(Path(mpath), known_stations=known_stations, max_hours=48)
            # Se il JSON contiene ore già passate rispetto a ora attuale, parti dall'ora attuale se restano >= 24h
            fut = df_m.loc[df_m.index >= now_utc]
            parsed_models[mk] = fut if len(fut) >= 24 else df_m
        except Exception:
            parsed_models[mk] = pd.DataFrame()

    # Lookup normalizzato colonne osservate e previste
    obs_lookup = (
        {_norm_name(c): c for c in obs_stations_df.columns}
        if (obs_stations_df is not None and not obs_stations_df.empty)
        else {}
    )
    obs_sorted = obs_stations_df.sort_index() if obs_lookup else pd.DataFrame()
    mod_lookups = {
        mk: {_norm_name(c): c for c in df_m.columns}
        for mk, df_m in parsed_models.items()
        if not df_m.empty
    }

    sorted_stations = sorted(known_stations, key=lambda s: float(w_tot.get(s, 0.0)), reverse=True)
    rows_out: List[dict] = []

    for st in sorted_stations:
        st_norm = _norm_name(st)
        rec: Dict[str, Any] = {
            "Pluviometro": st,
            "Peso IDW (%)": round(float(w_tot.get(st, 0.0)) * 100.0, 2),
        }

        # Osservato ultime 3, 6, 12, 24, 36, 48h
        obs_col = obs_lookup.get(st_norm)
        if obs_col is not None and not obs_sorted.empty:
            s_obs = obs_sorted[obs_col]
            t_last_obs = obs_sorted.index.max()
            for h in horizons:
                win_s = s_obs.loc[obs_sorted.index > (t_last_obs - pd.Timedelta(hours=h))].dropna()
                rec[f"Osservato -{h}h (mm)"] = round(float(win_s.sum()), 1) if not win_s.empty else None
        else:
            for h in horizons:
                rec[f"Osservato -{h}h (mm)"] = None

        # Previsto prossime 3, 6, 12, 24, 36, 48h per ciascuno dei 3 modelli
        for mk in ("arome", "dwd_icon", "italia_meteo_arpae"):
            lbl = model_label_map[mk]
            df_m = parsed_models.get(mk, pd.DataFrame())
            m_col = mod_lookups.get(mk, {}).get(st_norm)
            if m_col is not None and not df_m.empty:
                s_m = df_m[m_col].fillna(0.0)
                for h in horizons:
                    rec[f"{lbl} +{h}h (mm)"] = round(float(s_m.iloc[:h].sum()), 1)
            else:
                for h in horizons:
                    rec[f"{lbl} +{h}h (mm)"] = None

        rows_out.append(rec)

    return pd.DataFrame(rows_out)


def fetch_allertameteo_levels(
    stations: Iterable[str] = SANTERNO_HYDRO_STATIONS,
    lookback_steps: int = 16,
    step_minutes: int = 15,
    stale_hours: float = 3.0,
    timeout: int = 15,
    history_hours: int = 24,
    max_workers: int = 8,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Fonte primaria real-time per gli idrometri (B13215, livello in metri)
    dall'endpoint ufficiale Allerta Meteo Emilia-Romagna.
    Se `history_hours > 0`, scarica in parallelo la cronologia recente con risoluzione
    adattiva (15 min sulle ultime 3h, 30 min da -3h a -12h, 60 min oltre -12h) così da
    rilevare i picchi reali appena transitati e tracciare la curva osservata.
    Se `history_hours <= 0`, esegue la ricerca sequenziale dell'ultimo valore valido.
    """
    st_list = [str(s) for s in stations]
    target_norm = {_norm_name(s): s for s in st_list}
    now_utc = pd.Timestamp.utcnow().tz_localize(None)
    anchor = now_utc.floor(f"{step_minutes}min")

    rows: List[Tuple[pd.Timestamp, str, float]] = []
    latest_info: Dict[str, dict] = {
        st: {
            "level_m": None,
            "time_utc": None,
            "age_hours": None,
            "is_recent": False,
            "status": "mancante",
        }
        for st in st_list
    }

    if int(history_hours) > 0:
        hist_h = max(1, int(history_hours))
        ts_set = set()

        # Ultime 3 ore (o hist_h se minore) a passo step_minutes (es. 15 min)
        fine_h = min(3, hist_h)
        fine_steps = max(1, int(round(fine_h * 60 / max(1, int(step_minutes)))))
        for i in range(fine_steps):
            ts_set.add(anchor - pd.Timedelta(minutes=i * int(step_minutes)))

        # Da -3h a -min(12, hist_h)h a passo 30 minuti (allineati a :00 / :30)
        if hist_h > 3:
            mid_end_h = min(12, hist_h)
            t_cur = (anchor - pd.Timedelta(hours=3)).floor("30min")
            t_lim = (anchor - pd.Timedelta(hours=mid_end_h)).floor("30min")
            while t_cur >= t_lim:
                ts_set.add(t_cur)
                t_cur -= pd.Timedelta(minutes=30)

        # Da -12h a -hist_h a passo 60 minuti (allineati a :00)
        if hist_h > 12:
            t_cur = (anchor - pd.Timedelta(hours=12)).floor("1h")
            t_lim = (anchor - pd.Timedelta(hours=hist_h)).floor("1h")
            while t_cur >= t_lim:
                ts_set.add(t_cur)
                t_cur -= pd.Timedelta(hours=1)

        timestamps = sorted(ts_set, reverse=True)

        def _fetch_step(ts_s: pd.Timestamp) -> Tuple[pd.Timestamp, Optional[List[dict]], Optional[Exception]]:
            try:
                return ts_s, _query_allertameteo_snapshot(ALLERTAMETEO_VAR_HYDRO, ts_s, timeout=timeout), None
            except Exception as exc:
                return ts_s, None, exc

        n_workers = max(1, min(int(max_workers), len(timestamps)))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            fetched_results = list(ex.map(_fetch_step, timestamps))

        success_count = 0
        first_exc: Optional[Exception] = None
        snapshots: List[Tuple[pd.Timestamp, List[dict]]] = []
        for ts_s, items, exc in fetched_results:
            if exc is not None or items is None:
                if first_exc is None and exc is not None:
                    first_exc = exc
                continue
            success_count += 1
            snapshots.append((ts_s, items))

        if success_count == 0 and first_exc is not None:
            raise first_exc

        # Ordina dal più recente al più vecchio per determinare latest_info in modo deterministico
        snapshots.sort(key=lambda pair: pair[0], reverse=True)
        for ts_step, items in snapshots:
            for item in items[1:]:
                if not isinstance(item, dict):
                    continue
                val = item.get("value")
                name = item.get("nomestaz")
                if val is None or not name:
                    continue
                st_canonical = target_norm.get(_norm_name(name))
                if not st_canonical:
                    continue
                try:
                    val_raw = float(val)
                except (TypeError, ValueError):
                    continue
                if np.isnan(val_raw) or val_raw < -5.0 or val_raw > 25.0:
                    continue
                val_f = round(val_raw, 2)
                rows.append((ts_step, st_canonical, val_f))
                if latest_info[st_canonical]["level_m"] is None:
                    age_h = round(max(0.0, (now_utc - ts_step).total_seconds() / 3600.0), 2)
                    is_recent = age_h <= float(stale_hours)
                    latest_info[st_canonical] = {
                        "level_m": val_f,
                        "time_utc": ts_step,
                        "age_hours": age_h,
                        "is_recent": bool(is_recent),
                        "status": "ok" if is_recent else "dato_vecchio",
                        "soglia1": item.get("soglia1"),
                        "soglia2": item.get("soglia2"),
                        "soglia3": item.get("soglia3"),
                    }
    else:
        for step in range(max(1, int(lookback_steps))):
            ts_step = anchor - pd.Timedelta(minutes=step * step_minutes)
            items = _query_allertameteo_snapshot(ALLERTAMETEO_VAR_HYDRO, ts_step, timeout=timeout)
            for item in items[1:]:
                if not isinstance(item, dict):
                    continue
                val = item.get("value")
                name = item.get("nomestaz")
                if val is None or not name:
                    continue
                st_canonical = target_norm.get(_norm_name(name))
                if not st_canonical:
                    continue
                val_f = round(float(val), 2)
                rows.append((ts_step, st_canonical, val_f))
                if latest_info[st_canonical]["level_m"] is None:
                    age_h = round(max(0.0, (now_utc - ts_step).total_seconds() / 3600.0), 2)
                    is_recent = age_h <= float(stale_hours)
                    latest_info[st_canonical] = {
                        "level_m": val_f,
                        "time_utc": ts_step,
                        "age_hours": age_h,
                        "is_recent": bool(is_recent),
                        "status": "ok" if is_recent else "dato_vecchio",
                        "soglia1": item.get("soglia1"),
                        "soglia2": item.get("soglia2"),
                        "soglia3": item.get("soglia3"),
                    }

            # Interrompi appena tutte le stazioni target hanno almeno una lettura recente
            if all(latest_info[st]["level_m"] is not None for st in st_list):
                break

    if not rows:
        return pd.DataFrame(columns=st_list), latest_info

    df = pd.DataFrame(rows, columns=["timestamp_utc", "station", "level_m"])
    piv = df.pivot_table(index="timestamp_utc", columns="station", values="level_m", aggfunc="mean").sort_index()
    return piv, latest_info


def _request_openmeteo_with_retry(
    url: str,
    params: dict,
    timeout: int = 30,
    max_retries: int = 3,
) -> requests.Response:
    """Esegue una GET verso Open-Meteo gestendo eventuali HTTP 429 con retry e backoff."""
    last_resp: Optional[requests.Response] = None
    for attempt in range(max_retries):
        resp = requests.get(url, params=params, timeout=timeout)
        last_resp = resp
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp
        retry_after = resp.headers.get("Retry-After")
        try:
            wait_s = min(12.0, float(retry_after)) if retry_after else (2.5 * (attempt + 1))
        except ValueError:
            wait_s = 2.5 * (attempt + 1)
        if attempt < max_retries - 1:
            time.sleep(wait_s)
    if last_resp is not None:
        last_resp.raise_for_status()
    raise RuntimeError("Richiesta Open-Meteo fallita dopo i tentativi di retry.")


def _select_core_gauges(weights_payload: dict, max_stations: int = 20) -> List[dict]:
    """
    Seleziona le `max_stations` stazioni con maggior peso IDW sul bacino del Fiume Santerno
    (le prime 20 coprono ~80% del peso totale, riducendo drasticamente il consumo API Open-Meteo
    e prevenendo errori 429 su IP condivisi come Streamlit Cloud).
    """
    gauges = weights_payload.get("gauges", [])
    w_tot = weights_payload.get("weights", {})
    subbasins = weights_payload.get("subbasins", {})
    w_alto = subbasins.get("Alto_Firenzuola", {}).get("weights", {})
    w_medio = subbasins.get("Medio_CastelDelRio", {}).get("weights", {})
    seen = set()
    unique_g = []
    for g in gauges:
        sid = str(g["station_id"])
        if sid in seen:
            continue
        seen.add(sid)
        unique_g.append(g)

    def _score(g: dict) -> float:
        sid = str(g["station_id"])
        return max(
            float(w_tot.get(sid, 0.0)),
            0.55 * float(w_alto.get(sid, 0.0)),
            0.55 * float(w_medio.get(sid, 0.0)),
        )

    unique_g.sort(key=_score, reverse=True)
    if max_stations > 0:
        return unique_g[:max_stations]
    return unique_g


def fetch_openmeteo_model_forecast(
    model_key: str,
    weights_payload: Optional[dict] = None,
    out_path: Optional[Path] = None,
    forecast_days: int = 2,
    batch_size: int = 20,
    max_stations: int = 20,
) -> Path:
    """
    Scarica da Open-Meteo la precipitazione oraria prevista (`hourly=precipitation`,
    `forecast_days=2`, `timezone=UTC`) per uno dei 3 modelli configurati
    (`arome`, `italia_meteo_arpae`, `dwd_icon`) sulle principali stazioni IDW di `pesi_santerno.json`.
    """
    if model_key not in OPENMETEO_MODELS:
        raise ValueError(f"Modello Open-Meteo sconosciuto: {model_key}. Validi: {list(OPENMETEO_MODELS)}")

    cfg = OPENMETEO_MODELS[model_key]
    target_path = Path(out_path) if out_path is not None else Path(cfg["out_path"])

    if weights_payload is None:
        weights_payload = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights_payload is None:
        raise FileNotFoundError(
            f"File pesi IDW non trovato ({WEIGHTS_CACHE_PATH}). Esegui prima pesi_bacino.py."
        )

    gauges = _select_core_gauges(weights_payload, max_stations=max_stations)
    if not gauges:
        raise ValueError("Nessuna stazione con coordinate lat/lon trovata in pesi_santerno.json.")

    stations_out: Dict[str, dict] = {}
    for start in range(0, len(gauges), batch_size):
        chunk = gauges[start : start + batch_size]
        lats = ",".join(str(g["lat"]) for g in chunk)
        lons = ",".join(str(g["lon"]) for g in chunk)
        params = {
            "latitude": lats,
            "longitude": lons,
            "hourly": "precipitation",
            "forecast_days": int(forecast_days),
            "timezone": "UTC",
            **cfg.get("extra_params", {}),
        }
        resp = _request_openmeteo_with_retry(cfg["url"], params=params, timeout=30)
        data = resp.json()
        items = data if isinstance(data, list) else [data]
        for g, item in zip(chunk, items):
            hourly = item.get("hourly", {})
            if hourly.get("time") and hourly.get("precipitation"):
                stations_out[str(g["station_id"])] = {
                    "lat": g["lat"],
                    "lon": g["lon"],
                    "hourly": {
                        "time": hourly["time"],
                        "precipitation": hourly["precipitation"],
                    },
                }

    if not stations_out:
        raise ValueError(f"Risposta Open-Meteo ({model_key}) priva di dati orari di precipitazione.")

    payload = {
        "model": cfg["label"],
        "generated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stations": stations_out,
    }
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target_path


def fetch_openmeteo_arome_forecast(
    weights_payload: Optional[dict] = None,
    out_path: Path = DEFAULT_AROME_JSON_PATH,
    forecast_days: int = 2,
    batch_size: int = 20,
) -> Path:
    """Wrapper retrocompatibile per scaricare il solo modello AROME."""
    return fetch_openmeteo_model_forecast(
        "arome",
        weights_payload=weights_payload,
        out_path=out_path,
        forecast_days=forecast_days,
        batch_size=batch_size,
    )


def fetch_all_openmeteo_models(
    weights_payload: Optional[dict] = None,
    forecast_days: int = 2,
    batch_size: int = 20,
    max_stations: int = 20,
) -> Dict[str, Path]:
    """
    Scarica automaticamente tutti e 3 i modelli Open-Meteo (`arome`, `italia_meteo_arpae`,
    `dwd_icon`) in UNA SOLA richiesta HTTP multi-modello sulle `max_stations` stazioni IDW
    principali del bacino (riducendo del ~90% il carico API ed evitando errori 429).
    """
    if weights_payload is None:
        weights_payload = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights_payload is None:
        raise FileNotFoundError(
            f"File pesi IDW non trovato ({WEIGHTS_CACHE_PATH}). Esegui prima pesi_bacino.py."
        )

    gauges = _select_core_gauges(weights_payload, max_stations=max_stations)
    if not gauges:
        raise ValueError("Nessuna stazione con coordinate lat/lon trovata in pesi_santerno.json.")

    # Mappa campo Open-Meteo -> chiave interna del progetto
    multi_models_map = {
        "arome": "meteofrance_seamless",
        "italia_meteo_arpae": "italia_meteo_arpae_icon_2i",
        "dwd_icon": "icon_seamless",
    }
    per_model_stations: Dict[str, Dict[str, dict]] = {k: {} for k in multi_models_map}

    for start in range(0, len(gauges), batch_size):
        chunk = gauges[start : start + batch_size]
        lats = ",".join(str(g["lat"]) for g in chunk)
        lons = ",".join(str(g["lon"]) for g in chunk)
        params = {
            "latitude": lats,
            "longitude": lons,
            "hourly": "precipitation",
            "models": ",".join(multi_models_map.values()),
            "forecast_days": int(forecast_days),
            "timezone": "UTC",
        }
        resp = _request_openmeteo_with_retry(
            "https://api.open-meteo.com/v1/forecast",
            params=params,
            timeout=30,
        )
        data = resp.json()
        items = data if isinstance(data, list) else [data]
        for g, item in zip(chunk, items):
            hourly = item.get("hourly", {})
            times = hourly.get("time")
            if not times:
                continue
            sid = str(g["station_id"])
            for m_key, om_name in multi_models_map.items():
                p_vals = hourly.get(f"precipitation_{om_name}")
                if p_vals:
                    per_model_stations[m_key][sid] = {
                        "lat": g["lat"],
                        "lon": g["lon"],
                        "hourly": {
                            "time": times,
                            "precipitation": p_vals,
                        },
                    }

    now_str = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    saved: Dict[str, Path] = {}
    for m_key, st_dict in per_model_stations.items():
        if not st_dict:
            continue
        cfg = OPENMETEO_MODELS[m_key]
        out_p = Path(cfg["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": cfg["label"],
            "generated_utc": now_str,
            "stations": st_dict,
        }
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        saved[m_key] = out_p

    if not saved:
        raise ValueError("Risposta Open-Meteo multi-modello priva di dati orari validi.")
    return saved


def main() -> None:
    weights = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights is None:
        print("pesi_santerno.json non trovato. Esegui prima `python pesi_bacino.py`.")
        return

    model_files = discover_model_json_files(BASE_DIR)
    if not model_files:
        print("Nessun file JSON di modelli meteorologici trovato nella cartella del progetto.")
        print("Percorsi controllati:", BASE_DIR, "e sottocartelle (modelli_meteo/, meteo/, forecast/, previsioni/).")
        print("Modulo meteo_arpae_rt.py pronto: aggiungi i JSON dei 3 modelli e riesegui.")
        return

    models_out = load_and_compute_models(
        {p.stem: p for p in model_files},
        weights_payload=weights,
    )
    for m_name, df_m in models_out.items():
        tot_rain = df_m["cumulata_totale_mm"].iloc[-1] if not df_m.empty else 0.0
        print(f"Modello '{m_name}': {len(df_m)} ore, cumulata totale = {tot_rain:.2f} mm")


if __name__ == "__main__":
    main()
