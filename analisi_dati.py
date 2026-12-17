"""
analisi_dati.py
Pulizia, validazione e analisi idrologico-idraulica delle serie storiche Arpae-SIMC
per il bacino del Fiume Santerno (caricamento dinamico dei file storici presenti nella cartella).

Calcola:
- Parsing multi-sezione dei file storici Arpae-SIMC (sia CSV con date YYYY-MM-DD HH:MM:SS
  o dd/mm/yyyy HH:MM:SS e decimali a virgola/punto, sia XLSX Arpae-SIMC senza dipendenze extra)
- Normalizzazione canonica dei nomi stazione Arpae-SIMC (es. 'Firenzuola idro' -> 'Firenzuola Idro',
  'S. Agata' -> 'S.Agata', 'S. Bernardino' -> 'S.Bernardino')
- Ricampionamento/interpolazione a passo regolare 15 minuti
- Gestione corretta dei valori negativi in magra per Borgo Tossignano (e Codrignano)
- Rimozione di picchi isolati anomali (spike) e gestione lacune
- Tempi di propagazione (lag time) tramite cross-correlazione e differenza picco-picco
- Correlazioni tra stazioni di monte (Firenzuola Idro, Borgo Tossignano, Codrignano)
  e stazioni target (Imola, Mordano, S.Agata, S.Bernardino)
"""

from __future__ import annotations

import csv
import glob
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

ITALIAN_MONTHS: Dict[int, str] = {
    1: "Gennaio",
    2: "Febbraio",
    3: "Marzo",
    4: "Aprile",
    5: "Maggio",
    6: "Giugno",
    7: "Luglio",
    8: "Agosto",
    9: "Settembre",
    10: "Ottobre",
    11: "Novembre",
    12: "Dicembre",
}

EXCLUDED_CSV_PREFIXES: Tuple[str, ...] = (
    "dati_puliti",
    "previsione_",
    "propagazione_",
    "pluviometri_",
    "storico_",
)

TARGET_STATIONS: List[str] = ["Imola", "Mordano", "S.Agata", "S.Bernardino"]
UPSTREAM_MAIN: List[str] = ["Firenzuola Idro", "Borgo Tossignano", "Codrignano"]
UPSTREAM_ALL: List[str] = [
    "Firenzuola Idro",
    "Borgo Tossignano",
    "Codrignano",
    "Imola",
    "Mordano",
    "S.Agata",
]
ALL_STATIONS: List[str] = [
    "Firenzuola Idro",
    "Borgo Tossignano",
    "Codrignano",
    "Imola",
    "Mordano",
    "S.Agata",
    "S.Bernardino",
]

# Mappa di normalizzazione canonica per varianti di grafia nei CSV/XLSX Arpae-SIMC
STATION_CANONICAL_MAP: Dict[str, str] = {
    "firenzuolaidro": "Firenzuola Idro",
    "borgotossignano": "Borgo Tossignano",
    "codrignano": "Codrignano",
    "imola": "Imola",
    "mordano": "Mordano",
    "s.agata": "S.Agata",
    "santagata": "S.Agata",
    "s.bernardino": "S.Bernardino",
    "sanbernardino": "S.Bernardino",
}

# Stazioni in cui lo zero idrometrico consente valori negativi fisiologici in magra
ALLOW_NEGATIVE_STATIONS = {"Borgo Tossignano", "Codrignano"}


def normalize_station_name(raw_name: str) -> str:
    """Normalizza i nomi delle stazioni Arpae-SIMC alla grafia canonica del bacino del Santerno."""
    cleaned = " ".join(str(raw_name).strip().split())
    key = cleaned.lower().replace(" ", "").replace("'", "")
    return STATION_CANONICAL_MAP.get(key, cleaned)


def _is_arpae_csv(filepath: Path) -> bool:
    """Verifica rapidamente se un CSV è in formato multi-sezione Arpae-SIMC."""
    name_low = filepath.name.lower()
    if any(name_low.startswith(pref) for pref in EXCLUDED_CSV_PREFIXES):
        return False
    try:
        head = filepath.read_bytes()[:2048].decode("latin-1", errors="ignore").lower()
    except OSError:
        return False
    return ("arpae-simc" in head) or ("inizio validit" in head)


def _is_arpae_xlsx(filepath: Path) -> bool:
    """Verifica rapidamente se un XLSX è in formato esportazione Arpae-SIMC."""
    name_low = filepath.name.lower()
    if name_low.startswith("~$") or any(name_low.startswith(pref) for pref in EXCLUDED_CSV_PREFIXES):
        return False
    try:
        with zipfile.ZipFile(filepath) as zf:
            names = set(zf.namelist())
            if "xl/worksheets/sheet1.xml" not in names:
                return False
            sample = ""
            if "xl/sharedStrings.xml" in names:
                sample = zf.read("xl/sharedStrings.xml")[:4096].decode("utf-8", errors="ignore").lower()
            else:
                sample = zf.read("xl/worksheets/sheet1.xml")[:4096].decode("utf-8", errors="ignore").lower()
            return ("arpae-simc" in sample) or ("inizio validit" in sample)
    except Exception:
        return False


def discover_arpae_csv_files(base_dir: Path = BASE_DIR) -> List[Path]:
    """
    Individua dinamicamente tutti i file storici Arpae-SIMC nella cartella
    (*.csv e *.xlsx), escludendo i file di output generati dall'app.
    Se esistono sia foo.csv che foo.xlsx con lo stesso nome base, privilegia il .csv.
    """
    csv_found = [
        Path(p)
        for p in sorted(glob.glob(str(base_dir / "*.csv")))
        if Path(p).is_file() and _is_arpae_csv(Path(p))
    ]
    csv_stems = {p.stem.lower() for p in csv_found}

    xlsx_found = [
        Path(p)
        for p in sorted(glob.glob(str(base_dir / "*.xlsx")))
        if Path(p).is_file()
        and Path(p).stem.lower() not in csv_stems
        and _is_arpae_xlsx(Path(p))
    ]
    return sorted(csv_found + xlsx_found, key=lambda p: p.name.lower())


def get_csv_signature(base_dir: Path = BASE_DIR) -> str:
    """Restituisce una firma univoca dei file storici presenti (nome, dimensione, mtime)."""
    files = discover_arpae_csv_files(base_dir)
    sig_items = []
    for p in files:
        st = p.stat()
        sig_items.append([p.name, int(st.st_size), int(st.st_mtime)])
    return json.dumps(sig_items, ensure_ascii=False)


def _infer_event_label(filepath: Path, df_event: pd.DataFrame, existing_labels: set) -> str:
    """Ricava un'etichetta leggibile in italiano (es. 'Dicembre 2025') dalla data del picco."""
    ref_ts = None
    for st in ("Mordano", "S.Agata", "Imola", "S.Bernardino", "Borgo Tossignano"):
        if st in df_event.columns and df_event[st].notna().any():
            ref_ts = df_event[st].idxmax()
            break
    if ref_ts is None and not df_event.empty:
        ref_ts = df_event.index[len(df_event) // 2]

    if ref_ts is not None:
        base_label = f"{ITALIAN_MONTHS.get(ref_ts.month, str(ref_ts.month))} {ref_ts.year}"
        if base_label not in existing_labels:
            return base_label
        day_label = f"{ref_ts.day:02d} {base_label}"
        if day_label not in existing_labels:
            return day_label

    fallback = filepath.stem.replace("_", " ").title()
    return fallback


# Retrocompatibilità: popolato su richiesta (nessuna lettura disco a tempo di import)
EVENT_FILES: Dict[str, str] = {}


def _read_csv_rows(filepath: Path) -> List[List[str]]:
    """Legge le righe CSV gestendo encoding (utf-8/cp1252/cp850/latin-1) e separatore (, o ;)."""
    raw_bytes = filepath.read_bytes()
    text = None
    for enc in ("utf-8-sig", "cp1252", "cp850", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("latin-1", errors="replace")

    lines = text.splitlines()
    # Determina il delimitatore osservando la riga di intestazione colonne
    delimiter = ","
    for ln in lines[:30]:
        low = ln.lower()
        if "inizio validit" in low:
            delimiter = ";" if ln.count(";") >= ln.count(",") and ";" in ln else ","
            break
    return list(csv.reader(lines, delimiter=delimiter))


def _read_xlsx_rows(filepath: Path) -> List[List[str]]:
    """
    Legge il primo foglio ('Tabella dei dati') di un file XLSX Arpae-SIMC
    usando solo libreria standard (zipfile + xml.etree.ElementTree).
    """
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(filepath) as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("a:si", ns):
                shared_strings.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))

        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows: List[List[str]] = []
        for row_el in sheet_root.findall(".//a:sheetData/a:row", ns):
            cells: Dict[int, str] = {}
            for c_el in row_el.findall("a:c", ns):
                ref = c_el.attrib.get("r", "")
                col_letters = "".join(ch for ch in ref if ch.isalpha())
                col_idx = 0
                for ch in col_letters:
                    col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                col_idx = max(0, col_idx - 1) if col_letters else len(cells)

                cell_type = c_el.attrib.get("t")
                v_el = c_el.find("a:v", ns)
                is_el = c_el.find("a:is", ns)
                if cell_type == "s" and v_el is not None and v_el.text is not None:
                    val = shared_strings[int(v_el.text)]
                elif cell_type == "inlineStr" and is_el is not None:
                    val = "".join(x.text or "" for x in is_el.findall(".//a:t", ns))
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                else:
                    val = ""
                cells[col_idx] = val

            if cells:
                max_c = max(cells.keys())
                rows.append([cells.get(idx, "") for idx in range(max_c + 1)])
            else:
                rows.append([])
        return rows


def _parse_arpae_timestamp(ts_raw: str) -> pd.Timestamp:
    """Interpreta timestamp Arpae-SIMC: YYYY-MM-DD HH:MM:SS, dd/mm/yyyy HH:MM:SS o seriale Excel."""
    s = ts_raw.strip()
    if not s:
        return pd.NaT

    # Formato ISO: YYYY-MM-DD HH:MM:SS (o YYYY-MM-DD HH:MM)
    if len(s) >= 16 and s[4] == "-" and s[7] == "-":
        ts = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        if pd.isna(ts):
            ts = pd.to_datetime(s, format="%Y-%m-%d %H:%M", errors="coerce")
        return ts

    # Formato italiano: dd/mm/yyyy HH:MM:SS (o dd/mm/yyyy HH:MM)
    if len(s) >= 16 and s[2] == "/" and s[5] == "/":
        ts = pd.to_datetime(s, format="%d/%m/%Y %H:%M:%S", errors="coerce")
        if pd.isna(ts):
            ts = pd.to_datetime(s, format="%d/%m/%Y %H:%M", errors="coerce")
        return ts

    # Seriale numerico Excel (es. 46014.9583333334)
    try:
        serial = float(s)
        if 20000.0 <= serial <= 80000.0:
            return (pd.Timestamp("1899-12-30") + pd.to_timedelta(serial, unit="D")).round("min")
    except ValueError:
        pass

    return pd.to_datetime(s, errors="coerce")


def _extract_stations_from_rows(rows: List[List[str]]) -> Dict[str, pd.Series]:
    """Estrae le serie temporali per stazione da una griglia di righe multi-sezione Arpae-SIMC."""
    stations_data: Dict[str, List[Tuple[pd.Timestamp, float]]] = {}
    current_station: Optional[str] = None
    in_data = False

    for i, row in enumerate(rows):
        cleaned = [str(c).strip() for c in row]
        non_empty = [c for c in cleaned if c != ""]
        if not non_empty:
            continue

        # Intestazione colonne di una sezione stazione
        if len(cleaned) >= 3 and cleaned[0].lower().startswith("inizio validit"):
            found_station = None
            for back in range(1, 6):
                if i - back < 0:
                    break
                prev_non_empty = [str(c).strip() for c in rows[i - back] if str(c).strip() != ""]
                if len(prev_non_empty) == 1 and "arpae" not in prev_non_empty[0].lower():
                    found_station = prev_non_empty[0]
                    break
            if found_station:
                current_station = normalize_station_name(found_station)
                stations_data.setdefault(current_station, [])
                in_data = True
            continue

        # Nuova intestazione stazione (es. ",Firenzuola idro,")
        if len(non_empty) == 1 and "arpae" not in non_empty[0].lower():
            for ahead in range(1, 5):
                if (
                    i + ahead < len(rows)
                    and rows[i + ahead]
                    and str(rows[i + ahead][0]).strip().lower().startswith("inizio validit")
                ):
                    in_data = False
                    break
            continue

        if in_data and current_station and len(cleaned) >= 2:
            ts = _parse_arpae_timestamp(cleaned[0])
            if pd.isna(ts):
                continue
            val_str = cleaned[2] if len(cleaned) >= 3 else ""
            if val_str == "":
                val = np.nan
            else:
                try:
                    val = float(val_str.replace(",", "."))
                except ValueError:
                    val = np.nan
            stations_data[current_station].append((ts, val))

    result: Dict[str, pd.Series] = {}
    for st, records in stations_data.items():
        if not records:
            continue
        df_st = pd.DataFrame(records, columns=["timestamp", "level"])
        df_st = df_st.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"])
        df_st = df_st.sort_values("timestamp").set_index("timestamp")
        result[st] = df_st["level"].rename(st)

    return result


def parse_arpae_csv(filepath: Path) -> Dict[str, pd.Series]:
    """
    Separa le serie storiche per stazione da un file multi-sezione Arpae-SIMC (.csv o .xlsx).
    Converte i decimali con virgola/punto in float e restituisce {stazione: Series}.
    """
    if filepath.suffix.lower() == ".xlsx":
        rows = _read_xlsx_rows(filepath)
    else:
        rows = _read_csv_rows(filepath)
    return _extract_stations_from_rows(rows)


def _detect_native_step_minutes(index: pd.DatetimeIndex) -> int:
    """Rileva il passo temporale nativo (es. 15 min oppure 30 min)."""
    if len(index) < 2:
        return 15
    diffs_min = pd.Series(index).diff().dropna().dt.total_seconds() / 60.0
    diffs_pos = diffs_min[diffs_min > 0]
    if diffs_pos.empty:
        return 15
    med = float(diffs_pos.median())
    if med >= 25.0:
        return 30
    return 15


def _remove_spikes(
    s: pd.Series,
    spike_mad_factor: float = 4.5,
    spike_min_jump_m: float = 0.55,
) -> Tuple[pd.Series, int]:
    """Rileva e rimuove picchi isolati (spike) e segmenti di malfunzionamento sensore."""
    s = s.copy()
    total_spikes = 0

    # 1. Rilevamento picchi isolati (2 passaggi per robustezza anche vicino a NaN)
    for _ in range(2):
        rolling_med = s.rolling(window=7, center=True, min_periods=3).median()
        abs_dev = (s - rolling_med).abs()
        rolling_mad = abs_dev.rolling(window=11, center=True, min_periods=3).median()
        threshold = np.maximum(spike_mad_factor * 1.4826 * rolling_mad.fillna(0.05), spike_min_jump_m)

        prev_val = s.ffill(limit=3).shift(1)
        next_val = s.bfill(limit=3).shift(-1)
        diff_prev = s - prev_val
        diff_next = next_val - s
        reverses = (diff_prev * diff_next) < 0
        isolated_spike = (
            (abs_dev > threshold)
            & (
                (
                    reverses
                    & (diff_prev.abs() > spike_min_jump_m * 0.65)
                    & (diff_next.abs() > spike_min_jump_m * 0.65)
                )
                | (abs_dev > 1.2)
            )
        )
        n_sp = int(isolated_spike.sum())
        if n_sp == 0:
            break
        s[isolated_spike] = np.nan
        total_spikes += n_sp

    # 2. Rilevamento segmenti di malfunzionamento sensore (oscillazione anomala su finestra 6 step)
    valid_series = s.dropna()
    if len(valid_series) >= 6:
        d = valid_series.diff().abs()
        win_path = d.rolling(window=6, center=True, min_periods=4).sum()
        win_net = (
            (valid_series - valid_series.shift(5))
            .abs()
            .rolling(window=6, center=True, min_periods=1)
            .max()
        )
        excess_osc = win_path - win_net.fillna(0.0)
        glitch_idx = valid_series.index[excess_osc > 2.2]
        if len(glitch_idx) > 0:
            s.loc[glitch_idx] = np.nan
            total_spikes += int(len(glitch_idx))

    return s, total_spikes


def clean_station_series(
    series: pd.Series,
    station_name: Optional[str] = None,
    max_interp_steps: int = 8,
    spike_mad_factor: float = 4.5,
    spike_min_jump_m: float = 0.55,
) -> Tuple[pd.Series, Dict[str, int]]:
    """
    Pulisce una singola serie idrometrica e la porta su griglia regolare a 15 minuti:
    1. Rileva il passo nativo (15 min o 30 min) e pulisce sulla griglia nativa
    2. Conserva i valori negativi fisiologici in magra per Borgo Tossignano (e Codrignano),
       scartando solo valori fisicamente impossibili (< -5 m o > 25 m); per le altre stazioni < 0 m -> NaN
    3. Rileva e rimuove picchi isolati anomali (spike)
    4. Ricampiona e interpola linearmente su griglia regolare a 15 minuti (fino a 2 ore di lacuna)
    """
    s_in = series.copy()
    if s_in.empty:
        return s_in, {
            "raw_count": 0,
            "raw_missing": 0,
            "negatives_removed": 0,
            "spikes_removed": 0,
            "interpolated": 0,
            "remaining_missing": 0,
        }

    st_name = station_name or (str(s_in.name) if s_in.name is not None else "")
    allow_negative = st_name in ALLOW_NEGATIVE_STATIONS

    native_step = _detect_native_step_minutes(s_in.index)
    native_freq = f"{native_step}min"
    native_idx = pd.date_range(s_in.index.min(), s_in.index.max(), freq=native_freq)
    s_native = s_in.reindex(native_idx)
    raw_missing = int(s_native.isna().sum())

    # 1. Valori fisicamente assurdi (mantiene valori negativi fisiologici su Borgo Tossignano / Codrignano)
    if allow_negative:
        invalid_mask = (s_native < -5.0) | (s_native > 25.0)
    else:
        invalid_mask = (s_native < 0.0) | (s_native > 25.0)
    negatives_removed = int(invalid_mask.sum())
    s_native[invalid_mask] = np.nan

    # 2. Rimozione spike sulla griglia nativa (evita falsi positivi/negativi su serie a 30 min)
    s_native, total_spikes = _remove_spikes(
        s_native,
        spike_mad_factor=spike_mad_factor,
        spike_min_jump_m=spike_min_jump_m,
    )

    # 3. Ricampionamento / allineamento su griglia regolare a 15 minuti + interpolazione lineare
    full_idx_15 = pd.date_range(s_in.index.min(), s_in.index.max(), freq="15min")
    s_15 = s_native.reindex(full_idx_15)
    missing_before_interp = int(s_15.isna().sum())
    s_clean = s_15.interpolate(method="time", limit=max_interp_steps, limit_area="inside")
    remaining_missing = int(s_clean.isna().sum())
    interpolated = missing_before_interp - remaining_missing

    stats = {
        "raw_count": len(full_idx_15),
        "native_step_min": native_step,
        "raw_missing": raw_missing,
        "negatives_removed": negatives_removed,
        "spikes_removed": total_spikes,
        "interpolated": interpolated,
        "remaining_missing": remaining_missing,
    }
    return s_clean, stats


def _mask_cross_station_sensor_glitches(
    df_event: pd.DataFrame,
    file_report: Dict[str, dict],
) -> None:
    """
    Rileva e maschera (impostandoli a NaN) eventuali blocchi prolungati di sensore
    bloccato/starato confrontando stazioni contigue fortemente correlate.
    Sul tratto finale S.Agata -> S.Bernardino (lag ~2h30, zero idrometrici affini,
    scarto fisico normale entro ±2,5 m), uno scarto sostenuto > 3,5 m per >= 4 campioni
    indica un malfunzionamento prolungato del sensore.
    """
    if "S.Agata" not in df_event.columns or "S.Bernardino" not in df_event.columns:
        return
    up_lag = df_event["S.Agata"].shift(10).bfill()
    diff = (df_event["S.Bernardino"] - up_lag).abs()
    bad = diff > 3.5
    if int(bad.sum()) >= 4:
        bad_expanded = bad.rolling(window=7, center=True, min_periods=1).max().astype(bool)
        n_masked = int(bad_expanded.sum())
        df_event.loc[bad_expanded, "S.Bernardino"] = np.nan
        if "S.Bernardino" in file_report:
            file_report["S.Bernardino"]["spikes_removed"] = int(
                file_report["S.Bernardino"].get("spikes_removed", 0)
            ) + n_masked
            file_report["S.Bernardino"]["remaining_missing"] = int(df_event["S.Bernardino"].isna().sum())


def load_all_events(base_dir: Path = BASE_DIR) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, dict]]]:
    """
    Scansiona dinamicamente tutti i file storici Arpae-SIMC presenti nella cartella,
    li pulisce (con ricampionamento a 15 min) e li restituisce ordinati cronologicamente.
    """
    data_files = discover_arpae_csv_files(base_dir)
    if not data_files:
        raise FileNotFoundError(f"Nessun file storico Arpae-SIMC (.csv/.xlsx) trovato in {base_dir}")

    parsed_items: List[Tuple[pd.Timestamp, Path, pd.DataFrame, Dict[str, dict]]] = []

    for path in data_files:
        raw_dict = parse_arpae_csv(path)
        if not raw_dict:
            continue
        cleaned_series: Dict[str, pd.Series] = {}
        file_report: Dict[str, dict] = {}

        for st, ser in raw_dict.items():
            s_clean, stats = clean_station_series(ser, station_name=st)
            cleaned_series[st] = s_clean
            file_report[st] = stats

        df_event = pd.DataFrame(cleaned_series).sort_index()
        _mask_cross_station_sensor_glitches(df_event, file_report)
        cols = [c for c in ALL_STATIONS if c in df_event.columns] + [
            c for c in df_event.columns if c not in ALL_STATIONS
        ]
        df_event = df_event[cols]
        sort_ts = df_event.index.min() if not df_event.empty else pd.Timestamp.min
        parsed_items.append((sort_ts, path, df_event, file_report))

    parsed_items.sort(key=lambda item: item[0])

    events_dfs: Dict[str, pd.DataFrame] = {}
    cleaning_report: Dict[str, Dict[str, dict]] = {}
    used_labels: set = set()

    for _, path, df_event, file_report in parsed_items:
        ev_label = _infer_event_label(path, df_event, used_labels)
        used_labels.add(ev_label)
        events_dfs[ev_label] = df_event
        cleaning_report[ev_label] = file_report

    return events_dfs, cleaning_report


def compute_cross_correlation_lag(
    upstream: pd.Series,
    target: pd.Series,
    max_lag_hours: float = 12.0,
    step_minutes: int = 15,
    use_diff: bool = False,
) -> Tuple[float, float, Dict[float, float]]:
    """
    Calcola la cross-correlazione tra upstream(t - lag) e target(t).
    Un lag positivo significa che la stazione di monte anticipa la stazione target di `lag` ore.
    """
    max_steps = int(round(max_lag_hours * 60 / step_minutes))
    u = upstream.diff() if use_diff else upstream
    y = target.diff() if use_diff else target

    corr_by_lag: Dict[float, float] = {}
    best_lag_h = np.nan
    best_corr = -np.inf

    for lag_steps in range(-8, max_steps + 1):  # da -2h a +max_lag_hours
        shifted_u = u.shift(lag_steps)
        valid = pd.concat([shifted_u, y], axis=1).dropna()
        if len(valid) < 20 or valid.iloc[:, 0].std() < 1e-6 or valid.iloc[:, 1].std() < 1e-6:
            continue
        r = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
        lag_h = lag_steps * step_minutes / 60.0
        corr_by_lag[lag_h] = round(r, 4)
        if r > best_corr:
            best_corr = r
            best_lag_h = lag_h

    if best_corr == -np.inf:
        best_corr = np.nan
    return best_lag_h, best_corr, corr_by_lag


def analyze_events(events_dfs: Dict[str, pd.DataFrame]) -> dict:
    """
    Esegue l'analisi completa di picchi, tempi di propagazione (lag time) e correlazioni
    tra stazioni di monte e target (Imola, Mordano, S.Agata, S.Bernardino).
    """
    peaks_summary: Dict[str, Dict[str, dict]] = {}
    for ev_name, df in events_dfs.items():
        peaks_summary[ev_name] = {}
        for col in df.columns:
            s = df[col].dropna()
            if s.empty:
                continue
            peak_val = float(s.max())
            peak_ts = s.idxmax()
            peaks_summary[ev_name][col] = {
                "min_m": round(float(s.min()), 2),
                "max_m": round(peak_val, 2),
                "peak_time_utc": peak_ts.strftime("%Y-%m-%d %H:%M"),
                "valid_obs": int(len(s)),
                "total_obs": int(len(df)),
                "completeness_pct": round(100.0 * len(s) / max(len(df), 1), 1),
            }

    lag_analysis: Dict[str, Dict[str, dict]] = {}
    for target in TARGET_STATIONS:
        lag_analysis[target] = {}
        target_pos = ALL_STATIONS.index(target)
        for up in UPSTREAM_ALL:
            if ALL_STATIONS.index(up) >= target_pos:
                continue
            per_event_lags_xcorr = []
            per_event_corrs = []
            per_event_lags_peak = []
            per_event_details = {}

            pooled_u_list = []
            pooled_y_list = []

            for ev_name, df in events_dfs.items():
                if up not in df.columns or target not in df.columns:
                    continue
                u = df[up]
                y = df[target]

                lag_h, corr_val, _ = compute_cross_correlation_lag(u, y, max_lag_hours=14.0, use_diff=False)
                lag_diff_h, corr_diff_val, _ = compute_cross_correlation_lag(u, y, max_lag_hours=14.0, use_diff=True)

                peak_lag_h = np.nan
                if u.notna().mean() > 0.7 and y.notna().mean() > 0.7:
                    peak_u_ts = u.idxmax()
                    peak_y_ts = y.idxmax()
                    peak_lag_h = (peak_y_ts - peak_u_ts).total_seconds() / 3600.0

                per_event_details[ev_name] = {
                    "lag_xcorr_h": None if np.isnan(lag_h) else round(lag_h, 2),
                    "corr_at_best_lag": None if np.isnan(corr_val) else round(corr_val, 4),
                    "lag_diff_h": None if np.isnan(lag_diff_h) else round(lag_diff_h, 2),
                    "corr_diff": None if np.isnan(corr_diff_val) else round(corr_diff_val, 4),
                    "lag_peak_to_peak_h": None if np.isnan(peak_lag_h) else round(peak_lag_h, 2),
                }

                if not np.isnan(lag_h) and u.notna().mean() > 0.6 and y.notna().mean() > 0.6:
                    per_event_lags_xcorr.append(lag_h)
                    per_event_corrs.append(corr_val)
                if not np.isnan(peak_lag_h):
                    per_event_lags_peak.append(peak_lag_h)

                sep = pd.Series([np.nan] * 60)
                pooled_u_list.extend([u.reset_index(drop=True), sep])
                pooled_y_list.extend([y.reset_index(drop=True), sep])

            pooled_u = pd.concat(pooled_u_list, ignore_index=True)
            pooled_y = pd.concat(pooled_y_list, ignore_index=True)
            pooled_lag_h, pooled_corr, corr_curve = compute_cross_correlation_lag(
                pooled_u, pooled_y, max_lag_hours=14.0, use_diff=False
            )
            pooled_lag_diff_h, pooled_corr_diff, _ = compute_cross_correlation_lag(
                pooled_u, pooled_y, max_lag_hours=14.0, use_diff=True
            )
            corr_lag0 = corr_curve.get(0.0, np.nan)

            lag_analysis[target][up] = {
                "pooled_lag_xcorr_h": None if np.isnan(pooled_lag_h) else round(pooled_lag_h, 2),
                "pooled_corr_max": None if np.isnan(pooled_corr) else round(pooled_corr, 4),
                "pooled_corr_lag0": None if np.isnan(corr_lag0) else round(float(corr_lag0), 4),
                "pooled_lag_diff_h": None if np.isnan(pooled_lag_diff_h) else round(pooled_lag_diff_h, 2),
                "pooled_corr_diff": None if np.isnan(pooled_corr_diff) else round(pooled_corr_diff, 4),
                "mean_event_lag_xcorr_h": round(float(np.mean(per_event_lags_xcorr)), 2)
                if per_event_lags_xcorr
                else None,
                "mean_peak_to_peak_h": round(float(np.mean(per_event_lags_peak)), 2)
                if per_event_lags_peak
                else None,
                "per_event": per_event_details,
                "corr_curve": {str(k): v for k, v in corr_curve.items()},
            }

    return {
        "peaks_summary": peaks_summary,
        "lag_analysis": lag_analysis,
    }


def save_outputs(
    events_dfs: Dict[str, pd.DataFrame],
    cleaning_report: Dict[str, Dict[str, dict]],
    analysis: dict,
    out_dir: Path = BASE_DIR,
) -> None:
    """Salva i dati puliti in un CSV unificato e il report JSON dell'analisi."""
    frames = []
    for ev_name, df in events_dfs.items():
        tmp = df.copy()
        tmp.insert(0, "evento", ev_name)
        tmp.index.name = "timestamp_utc"
        frames.append(tmp.reset_index())
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(out_dir / "dati_puliti_santerno.csv", index=False)

    payload = {
        "cleaning_report": cleaning_report,
        "peaks_summary": analysis["peaks_summary"],
        "lag_analysis": analysis["lag_analysis"],
    }
    with open(out_dir / "analisi_risultati.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def print_report(cleaning_report: dict, analysis: dict) -> None:
    """Stampa a console un riepilogo leggibile dell'analisi idraulica."""
    print("=" * 80)
    print("ANALISI SERIE IDROMETRICHE FIUME SANTERNO (ARPAE-SIMC)")
    print("=" * 80)

    for ev_name, st_dict in cleaning_report.items():
        print(f"\n--- EVENTO: {ev_name} ---")
        rows = []
        for st in ALL_STATIONS:
            if st not in st_dict:
                continue
            stats = st_dict[st]
            pk = analysis["peaks_summary"][ev_name].get(st, {})
            rows.append(
                {
                    "Stazione": st,
                    "Passo": f"{stats.get('native_step_min', 15)}m",
                    "Oss.15m": stats["raw_count"],
                    "Manc.Orig": stats["raw_missing"],
                    "Inv.Rim": stats["negatives_removed"],
                    "Spike.Rim": stats["spikes_removed"],
                    "Interp.": stats["interpolated"],
                    "Manc.Res": stats["remaining_missing"],
                    "Min(m)": pk.get("min_m"),
                    "Picco(m)": pk.get("max_m"),
                    "Ora Picco (UTC)": pk.get("peak_time_utc"),
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n" + "=" * 80)
    print("TEMPI DI PROPAGAZIONE (LAG TIME) E CORRELAZIONI MONTE -> TARGET")
    print("=" * 80)
    for target in TARGET_STATIONS:
        print(f"\n>>> STAZIONE TARGET: {target}")
        rows = []
        for up, info in analysis["lag_analysis"][target].items():
            rows.append(
                {
                    "Stazione Monte": up,
                    "Lag XCorr (h)": info["pooled_lag_xcorr_h"],
                    "Corr Max": info["pooled_corr_max"],
                    "Corr Lag0": info["pooled_corr_lag0"],
                    "Lag Deriv. (h)": info["pooled_lag_diff_h"],
                    "Corr Deriv.": info["pooled_corr_diff"],
                    "Lag Picco-Picco Med (h)": info["mean_peak_to_peak_h"],
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    events_dfs, cleaning_report = load_all_events(BASE_DIR)
    analysis = analyze_events(events_dfs)
    save_outputs(events_dfs, cleaning_report, analysis, BASE_DIR)
    print_report(cleaning_report, analysis)
    print("\nFile salvati: dati_puliti_santerno.csv, analisi_risultati.json")


if __name__ == "__main__":
    main()
