"""
modello_pioggia_livello.py
Allineamento storico pioggia-livelli dai CSV di progetto (ARPAE SIMC + idrometri Santerno),
addestramento del modello idrologico-ML semi-distribuito pioggia -> livello a monte
(Firenzuola Idro / Borgo Tossignano) e conversione dei picchi previsti in input per
`propagazione_picchi.propagate_peaks`.

Architettura fisica + Machine Learning (ispirata all'app Senio e adattata alla fisiografia del Santerno):
1. Sotto-bacini geometrici IDW reali su shapefile `Santerno Unito Modificato.shp`:
   - `Alto_Firenzuola` (138 km²): alimenta `Firenzuola Idro` e si propaga verso `Borgo Tossignano` (~1.7h).
   - `Medio_CastelDelRio` (195 km²): alimenta il tratto intermedio fino a `Borgo Tossignano` (~0.45h).
2. Bilancio continuo SCS-CN di astrazione iniziale e ritenzione del suolo modulato dal ciclo
   climatologico stagionale dell'evapotraspirazione appenninica (senza alcun parametro cablato
   per singolo evento!) e dal percentile di saturazione iniziale impostato dall'utente (`0..100%`).
3. Idrogrammi unitari a serbatoi lineari in cascata (impulso rapido, corpo d'onda e deflusso lento)
   combinati per conservazione di massa in un ensemble `ml_ensemble`
   (`0.72 * PositiveRidge + 0.28 * RandomForestRegressor`), validato in Leave-One-Event-Out (LOEO-CV).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from meteo_arpae_rt import (
    ALL_RAIN_COLS,
    SUBBASIN_RAIN_COLS,
    compute_areal_rainfall,
    fetch_arpae_observed_precip,
)
from pesi_bacino import WEIGHTS_CACHE_PATH, load_weights_cache
from propagazione_picchi import (
    _predict_pair_level,
    load_propagation_model,
    propagate_peaks,
)

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DATA_PATH = BASE_DIR / "dati_puliti_santerno.csv"
HIST_GAUGES_PATH = BASE_DIR / "storico_pluviometri_santerno.csv"
REPLAY_RAIN_PATH = BASE_DIR / "storico_pioggia_replay_santerno.csv"
REPLAY_HYDRO_PATH = BASE_DIR / "storico_idrometri_replay_santerno.csv"
ALIGNED_CACHE_PATH = BASE_DIR / "storico_pioggia_livelli_santerno.csv"
MODEL_BUNDLE_PATH = BASE_DIR / "modello_pioggia_livello.joblib"
METRICS_PATH = BASE_DIR / "metriche_pioggia_livello.json"
_RUNTIME_BUNDLE_CACHE: Optional[dict] = None

MODEL_SCHEMA_VERSION = 8
UPSTREAM_STATIONS = ("Borgo Tossignano", "Firenzuola Idro")
ROLLING_WINDOWS_H = (1, 3, 6, 12, 24)
API_SATURATION_MAX_MM = 42.0
SOIL_RESERVOIR_MAX_MM = 235.0
SOIL_HOURLY_DECAY = 0.99907
DEFAULT_SOIL_SATURATION_PCT = 50.0

ENSEMBLE_RIDGE_WEIGHT = 0.72
ENSEMBLE_RF_WEIGHT = 0.28

STATION_FEATURE_COLS: Dict[str, List[str]] = {
    "Firenzuola Idro": [
        "fi_q_imp",
        "fi_q_body",
        "fi_q_slow",
        "fi_seas_base",
    ],
    "Borgo Tossignano": [
        "bt_q_imp",
        "bt_q_body",
        "bt_q_slow",
        "bt_seas_base",
    ],
}

FEATURE_COLS: List[str] = sorted({c for cols in STATION_FEATURE_COLS.values() for c in cols})


def seasonal_wetness_index(index: pd.DatetimeIndex) -> np.ndarray:
    """
    Indice climatologico stagionale dell'umidità potenziale dell'Appennino Tosco-Romagnolo [-1, +1]:
    - Massimo invernale / inizio primavera (~21 febbraio, DOY=52): +1.0 (minima evapotraspirazione)
    - Minimo tardo-estivo (~22 agosto, DOY=234): -1.0 (massimo deficit idrico estivo)
    Dipende esclusivamente dalla data del calendario (nessun parametro per nome evento).
    """
    doy = index.day_of_year.to_numpy(dtype=float)
    return np.cos(2.0 * np.pi * (doy - 52.0) / 365.25)


def saturation_pct_to_api(soil_saturation_pct: float) -> float:
    """Converte il percentile iniziale di saturazione del terreno (0-100) in API iniziale (mm)."""
    pct = float(np.clip(soil_saturation_pct, 0.0, 100.0))
    return round(API_SATURATION_MAX_MM * (pct / 100.0), 3)


def saturation_runoff_factor(soil_saturation_pct: Optional[float]) -> float:
    """
    Fattore diagnostico nominale di risposta idrologica rispetto alla condizione neutra (50% -> 1.00):
    -   0%: 0.55 (suolo molto secco, elevata astrazione iniziale)
    -  50%: 1.00 (condizione media di riferimento)
    - 100%: 1.55 (suolo saturo, astrazione iniziale azzerata)
    """
    if soil_saturation_pct is None:
        return 1.0
    pct = float(np.clip(soil_saturation_pct, 0.0, 100.0))
    return round(float(np.interp(pct, [0.0, 50.0, 100.0], [0.55, 1.00, 1.55])), 4)


def compute_dynamic_soil_saturation(
    rain_1h: pd.Series,
    initial_saturation_pct: Optional[float] = DEFAULT_SOIL_SATURATION_PCT,
    anchor_ts: Optional[pd.Timestamp] = None,
) -> Tuple[pd.Series, pd.Series]:
    """
    Calcola la curva dinamica oraria di saturazione percentuale del suolo (`saturazione_pct`, 0-100%)
    e il fattore diagnostico nominale (`runoff_k_series`) per la visualizzazione nei grafici a doppio asse.
    """
    idx = rain_1h.index
    if initial_saturation_pct is None:
        sat_s = pd.Series(np.full(len(idx), DEFAULT_SOIL_SATURATION_PCT), index=idx, dtype=float)
        rk_s = pd.Series(np.ones(len(idx), dtype=float), index=idx, dtype=float)
        return sat_s, rk_s

    init_pct = float(np.clip(initial_saturation_pct, 0.0, 100.0))
    init_mm = SOIL_RESERVOIR_MAX_MM * (init_pct / 100.0)
    vals = rain_1h.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)

    sat_out = np.zeros(len(vals), dtype=float)
    rk_out = np.zeros(len(vals), dtype=float)
    soil_mm = init_mm
    anchored = anchor_ts is None

    for i, (ts, r) in enumerate(zip(idx, vals)):
        sat_frac = float(np.clip(soil_mm / SOIL_RESERVOIR_MAX_MM, 0.0, 1.0))
        infil = float(r) * max(0.25, 1.0 - 0.65 * sat_frac)

        if not anchored:
            if ts >= anchor_ts:
                soil_mm = init_mm + infil
                anchored = True
            else:
                soil_mm = max(init_mm, soil_mm * SOIL_HOURLY_DECAY + infil)
        else:
            soil_mm = soil_mm * SOIL_HOURLY_DECAY + infil

        soil_mm = min(soil_mm, SOIL_RESERVOIR_MAX_MM)
        pct_i = float(np.clip(100.0 * soil_mm / SOIL_RESERVOIR_MAX_MM, 0.0, 100.0))
        sat_out[i] = round(pct_i, 1)
        rk_out[i] = saturation_runoff_factor(pct_i)

    return pd.Series(sat_out, index=idx, dtype=float), pd.Series(rk_out, index=idx, dtype=float)


def _compute_api(
    rain_1h: pd.Series,
    decay: float = 0.92,
    initial_api: float = 0.0,
    anchor_ts: Optional[pd.Timestamp] = None,
) -> pd.Series:
    vals = rain_1h.fillna(0.0).to_numpy(dtype=float)
    idx = rain_1h.index
    out = np.zeros_like(vals)
    init_val = max(0.0, float(initial_api))
    if anchor_ts is None:
        acc = init_val
        for i, r in enumerate(vals):
            acc = acc * decay + max(0.0, float(r))
            out[i] = acc
    else:
        acc = 0.0
        anchored = False
        for i, (ts, r) in enumerate(zip(idx, vals)):
            if not anchored and ts >= anchor_ts:
                acc = max(acc, init_val) + max(0.0, float(r))
                anchored = True
            else:
                acc = acc * decay + max(0.0, float(r))
            out[i] = acc
    return pd.Series(out, index=idx, dtype=float)


def _continuous_scs_runoff(
    rain_1h: pd.Series,
    soil_saturation_pct: float = DEFAULT_SOIL_SATURATION_PCT,
    anchor_ts: Optional[pd.Timestamp] = None,
    ia_base_mm: float = 40.0,
    s_base_mm: float = 74.0,
    p_decay: float = 0.945,
) -> Tuple[pd.Series, pd.Series]:
    """
    Modello continuo SCS-CN con deficit di astrazione iniziale Ia(t), drenaggio inter-evento
    ed evapotraspirazione climatologica:
    - Al 50% di saturazione (default), i moltiplicatori utente valgono esattamente 1.00.
    - Verso 0% (terreno molto asciutto), deficit iniziale fino a 2x e ritenzione S fino a 1.65x.
    - Verso 100% (terreno saturo), deficit iniziale -> 0 mm e ritenzione S ridotta a 0.50x.
    """
    idx = rain_1h.index
    vals = rain_1h.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    if len(vals) == 0:
        empty = pd.Series(dtype=float, index=idx)
        return empty, empty

    seas = seasonal_wetness_index(idx)
    pct = float(np.clip(soil_saturation_pct, 0.0, 100.0))
    user_def_mult = 2.0 * (1.0 - pct / 100.0)
    user_s_mult = float(np.interp(pct, [0.0, 50.0, 100.0], [1.65, 1.00, 0.50]))

    ia_seas_0 = ia_base_mm * float(np.clip(1.0 - 0.78 * seas[0], 0.18, 1.55))
    deficit = ia_seas_0 * user_def_mult
    d_cap = max(15.0, ia_base_mm * 1.6)
    p_active = 0.0
    anchored = anchor_ts is None
    pe_out = np.zeros_like(vals)
    sat_out = np.zeros_like(vals)

    for i, (ts, r, sw_i) in enumerate(zip(idx, vals, seas)):
        if not anchored and ts >= anchor_ts:
            if abs(pct - DEFAULT_SOIL_SATURATION_PCT) > 1e-3:
                ia_here = ia_base_mm * float(np.clip(1.0 - 0.78 * sw_i, 0.18, 1.55))
                target_def = ia_here * user_def_mult
                deficit = min(deficit, target_def) if pct > DEFAULT_SOIL_SATURATION_PCT else max(deficit, target_def)
            anchored = True

        et_rate = 0.25 * float(np.clip(1.0 - 0.70 * sw_i, 0.20, 1.70))
        s_ret = s_base_mm * float(np.clip(1.0 - 0.50 * sw_i, 0.44, 1.50)) * user_s_mult

        if r <= 0.05:
            deficit = min(d_cap, deficit + et_rate)
            p_active *= p_decay
            pe_out[i] = 0.0
        else:
            if deficit > 0.0:
                abs_d = min(deficit, 0.92 * r)
                deficit -= abs_d
                r_rem = r - abs_d
            else:
                r_rem = r

            p_prev = p_active
            p_new = p_prev + r_rem
            q_prev = (p_prev ** 2) / (p_prev + s_ret) if p_prev > 0.0 else 0.0
            q_new = (p_new ** 2) / (p_new + s_ret) if p_new > 0.0 else 0.0
            pe_out[i] = max(0.0, q_new - q_prev) + (0.02 * r if deficit > 0.0 else 0.0)
            p_active = p_new * p_decay

        def_fill = 1.0 - np.clip(deficit / max(12.0, ia_base_mm * 1.4), 0.0, 1.0)
        wet_prog = p_active / (p_active + s_ret)
        sat_out[i] = np.clip(100.0 * (0.65 * def_fill + 0.35 * wet_prog), 0.0, 100.0)

    return pd.Series(pe_out, index=idx, dtype=float), pd.Series(sat_out, index=idx, dtype=float)


def _exp_uh(
    rain_eff: pd.Series,
    tau_h: float,
    lag_h: float = 0.0,
    n_res: int = 2,
) -> pd.Series:
    """
    Idrogramma unitario a cascata di `n_res` invasi lineari di costante `tau_h` (ore)
    con traslazione cinematica frazionaria `lag_h` (ore).
    """
    cur = rain_eff.fillna(0.0).to_numpy(dtype=float)
    if len(cur) == 0:
        return pd.Series(cur, index=rain_eff.index, dtype=float)
    if float(lag_h) > 0.0:
        t = np.arange(len(cur), dtype=float)
        cur = np.interp(t - float(lag_h), t, cur, left=0.0, right=float(cur[-1]))
    alpha = 1.0 - np.exp(-1.0 / max(0.2, float(tau_h)))
    for _ in range(max(1, int(n_res))):
        nxt = np.zeros_like(cur)
        acc = 0.0
        for i, v in enumerate(cur):
            acc = (1.0 - alpha) * acc + alpha * v
            nxt[i] = acc
        cur = nxt
    return pd.Series(cur, index=rain_eff.index, dtype=float)


def build_rainfall_features(
    areal_df: pd.DataFrame,
    soil_saturation_pct: Optional[float] = DEFAULT_SOIL_SATURATION_PCT,
    anchor_ts: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Costruisce le feature idrologiche semi-distribuite per `Firenzuola Idro` e `Borgo Tossignano`
    a partire dalle piogge areali dei sotto-bacini geometrici (`pioggia_alto_mm`, `pioggia_medio_mm`,
    con fallback automatico su `pioggia_totale_mm`).
    """
    df = areal_df.sort_index().copy()
    tot = df["pioggia_totale_mm"].fillna(0.0).clip(lower=0.0)

    def _get_sector(col_name: str) -> pd.Series:
        if col_name in df.columns and df[col_name].notna().any():
            return df[col_name].fillna(tot).clip(lower=0.0)
        return tot.copy()

    r_alto = _get_sector("pioggia_alto_mm")
    r_medio = _get_sector("pioggia_medio_mm")
    pct = DEFAULT_SOIL_SATURATION_PCT if soil_saturation_pct is None else float(np.clip(soil_saturation_pct, 0.0, 100.0))

    feat = pd.DataFrame(index=df.index)
    for w in ROLLING_WINDOWS_H:
        feat[f"rain_{w}h"] = tot.rolling(w, min_periods=1).sum()

    init_api = saturation_pct_to_api(pct) if soil_saturation_pct is not None else 0.0
    feat["api_decay"] = _compute_api(tot, decay=0.92, initial_api=init_api, anchor_ts=anchor_ts)

    pe_a, sat_a = _continuous_scs_runoff(
        r_alto,
        soil_saturation_pct=pct,
        anchor_ts=anchor_ts,
        ia_base_mm=38.0,
        s_base_mm=68.0,
        p_decay=0.945,
    )
    pe_m, sat_m = _continuous_scs_runoff(
        r_medio,
        soil_saturation_pct=pct,
        anchor_ts=anchor_ts,
        ia_base_mm=42.0,
        s_base_mm=76.0,
        p_decay=0.945,
    )
    seas_pos = np.maximum(0.0, seasonal_wetness_index(df.index))
    feat["saturazione_pct"] = (0.45 * sat_a + 0.55 * sat_m).round(1)

    # Sotto-bacino Alto Santerno -> Firenzuola Idro (138 km²)
    feat["fi_q_imp"] = np.power(_exp_uh(pe_a, tau_h=0.85, lag_h=0.35, n_res=2).clip(lower=0.0), 0.85)
    feat["fi_q_body"] = np.power(_exp_uh(pe_a, tau_h=3.00, lag_h=0.35, n_res=2).clip(lower=0.0), 0.85)
    feat["fi_q_slow"] = _exp_uh(pe_a, tau_h=10.50, lag_h=0.0, n_res=1)
    feat["fi_seas_base"] = seas_pos

    # Raccordo per conservazione di massa Alto (+1.6..1.75h) + Medio (+0.45h) -> Borgo Tossignano (332 km²)
    # Peso maggiore su Alto Santerno (bacino montano più ripido) ed esponente impulsivo lineare per
    # distinguere le piene convettive intense (es. picchi appenninici) dalle piogge prolungate moderate
    bt_imp = 0.68 * _exp_uh(pe_a, tau_h=0.90, lag_h=1.75, n_res=2) + 0.32 * _exp_uh(pe_m, tau_h=0.95, lag_h=0.45, n_res=2)
    bt_body = 0.63 * _exp_uh(pe_a, tau_h=2.80, lag_h=1.60, n_res=2) + 0.37 * _exp_uh(pe_m, tau_h=2.60, lag_h=0.45, n_res=2)
    bt_slow = 0.55 * _exp_uh(pe_a, tau_h=9.50, lag_h=1.00, n_res=1) + 0.45 * _exp_uh(pe_m, tau_h=8.50, lag_h=0.0, n_res=1)

    feat["bt_q_imp"] = bt_imp.clip(lower=0.0)
    feat["bt_q_body"] = np.power(bt_body.clip(lower=0.0), 0.85)
    feat["bt_q_slow"] = bt_slow
    feat["bt_seas_base"] = seas_pos

    return feat


def _has_current_schema_columns(df: pd.DataFrame) -> bool:
    needed = set(FEATURE_COLS) | set(SUBBASIN_RAIN_COLS) | {"evento", "Borgo Tossignano", "Firenzuola Idro"}
    return needed.issubset(df.columns)


def build_historical_rainfall_level_dataset(
    clean_csv_path: Path = CLEAN_DATA_PATH,
    weights_path: Path = WEIGHTS_CACHE_PATH,
    local_gz_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Costruisce il dataset storico allineato pioggia sotto-bacini <-> livelli idrometrici
    sui 4 eventi storici del Santerno a partire dai file `.csv` presenti nella cartella di progetto:
    - `storico_pluviometri_santerno.csv` + `pesi_santerno.json` (sotto-bacini geometrici IDW)
    - `storico_idrometri_replay_santerno.csv` + `dati_puliti_santerno.csv`
    Aggiorna `storico_pioggia_replay_santerno.csv` e salva `storico_pioggia_livelli_santerno.csv`.
    """
    if use_cache and ALIGNED_CACHE_PATH.exists():
        cached = pd.read_csv(ALIGNED_CACHE_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
        if _has_current_schema_columns(cached):
            report: Dict[str, dict] = {}
            for ev, grp in cached.groupby("evento"):
                has_levels = any(st in grp.columns and grp[st].notna().any() for st in UPSTREAM_STATIONS)
                has_rain = grp["pioggia_totale_mm"].notna().any()
                report[str(ev)] = {
                    "rows_1h": int(len(grp)),
                    "has_rain": bool(has_rain),
                    "has_levels": bool(has_levels),
                    "total_rain_mm": round(float(grp["pioggia_totale_mm"].fillna(0.0).sum()), 2),
                    "start_utc": str(grp.index.min()),
                    "end_utc": str(grp.index.max()),
                }
            return cached, report

    weights = load_weights_cache(weights_path)
    if weights is None:
        raise FileNotFoundError(f"Pesi bacino non trovati: {weights_path}")

    # Percorso primario dai CSV di progetto (con pre-riscaldamento 48h pre-evento per ogni evento)
    if HIST_GAUGES_PATH.exists() and REPLAY_RAIN_PATH.exists():
        gauges_df = pd.read_csv(HIST_GAUGES_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
        rep_meta = pd.read_csv(REPLAY_RAIN_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
        areal_full = compute_areal_rainfall(gauges_df, weights_payload=weights)

        meta_cols = [c for c in ("evento", "ev_start_utc", "ev_end_utc") if c in rep_meta.columns]
        rep_enriched = areal_full.join(rep_meta[meta_cols], how="inner")
        if not rep_enriched.empty:
            rep_enriched.index.name = "timestamp_utc"
            try:
                rep_enriched.to_csv(REPLAY_RAIN_PATH)
            except OSError:
                pass

        # Unisce idrometri orari di replay (581h) + serie 15min pulite ricampionate a 1h (Firenzuola + BT)
        hydro_parts: List[pd.DataFrame] = []
        if clean_csv_path.exists():
            df_c = pd.read_csv(clean_csv_path, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
            lvl_c = [c for c in UPSTREAM_STATIONS if c in df_c.columns]
            if lvl_c:
                hydro_parts.append(df_c[lvl_c].resample("1h").mean())
        if REPLAY_HYDRO_PATH.exists():
            h_rep = pd.read_csv(REPLAY_HYDRO_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
            lvl_r = [c for c in UPSTREAM_STATIONS if c in h_rep.columns]
            if lvl_r:
                hydro_parts.append(h_rep[lvl_r])

        if hydro_parts:
            hydro_1h = hydro_parts[0].copy()
            for hp in hydro_parts[1:]:
                hydro_1h = hydro_1h.combine_first(hp)
        else:
            hydro_1h = pd.DataFrame(columns=list(UPSTREAM_STATIONS))

        frames: List[pd.DataFrame] = []
        events_report: Dict[str, dict] = {}
        rain_keep = [c for c in (*ALL_RAIN_COLS, "n_stazioni_attive") if c in rep_enriched.columns]

        for ev_name, grp in rep_enriched.groupby("evento"):
            grp_s = grp.sort_index()
            feat_ev = build_rainfall_features(
                grp_s,
                soil_saturation_pct=DEFAULT_SOIL_SATURATION_PCT,
                anchor_ts=None,
            )
            joined = grp_s[rain_keep].join(feat_ev, how="left")
            joined = joined.join(hydro_1h, how="left")
            joined["evento"] = str(ev_name)

            lvl_cols = [c for c in UPSTREAM_STATIONS if c in joined.columns]
            valid_lvl = joined[joined[lvl_cols].notna().any(axis=1)].copy()
            if not valid_lvl.empty:
                frames.append(valid_lvl)

            events_report[str(ev_name)] = {
                "rows_1h": int(len(valid_lvl)),
                "has_rain": bool(valid_lvl["pioggia_totale_mm"].notna().any()) if not valid_lvl.empty else False,
                "has_levels": bool(not valid_lvl.empty),
                "total_rain_mm": round(float(valid_lvl["pioggia_totale_mm"].fillna(0.0).sum()), 2) if not valid_lvl.empty else 0.0,
                "start_utc": str(valid_lvl.index.min()) if not valid_lvl.empty else None,
                "end_utc": str(valid_lvl.index.max()) if not valid_lvl.empty else None,
            }

        if frames:
            aligned = pd.concat(frames).sort_index()
            aligned.index.name = "timestamp_utc"
            try:
                aligned.to_csv(ALIGNED_CACHE_PATH)
            except OSError:
                pass
            return aligned, events_report

    # Fallback remoto ARPAE solo se le cache CSV locali dei pluviometri non sono presenti
    if not clean_csv_path.exists():
        raise FileNotFoundError(f"Dataset idrometrico non trovato: {clean_csv_path}")

    stations = list(weights["weights"].keys())
    df_lvl = pd.read_csv(clean_csv_path, parse_dates=["timestamp_utc"])
    monthly_cache: Dict[str, pd.DataFrame] = {}
    frames = []
    events_report = {}

    for ev_name, grp in df_lvl.groupby("evento"):
        grp_idx = grp.set_index("timestamp_utc").sort_index()
        lvl_cols = [c for c in UPSTREAM_STATIONS if c in grp_idx.columns]
        lvl_1h = grp_idx[lvl_cols].resample("1h").mean()

        t_min = lvl_1h.index.min() - pd.Timedelta(hours=48)
        t_max = lvl_1h.index.max()
        months = sorted({t.strftime("%Y-%m") for t in pd.date_range(t_min, t_max, freq="1D")})

        areal_parts = []
        for ym in months:
            if ym not in monthly_cache:
                gz_file = (local_gz_dir / f"{ym}.json.gz") if local_gz_dir else None
                try:
                    obs_st = fetch_arpae_observed_precip(
                        stations,
                        year_month=ym,
                        last_hours=0,
                        local_gz_path=gz_file,
                    )
                    if not obs_st.empty:
                        monthly_cache[ym] = compute_areal_rainfall(obs_st, weights_payload=weights)
                    else:
                        monthly_cache[ym] = pd.DataFrame()
                except Exception:
                    monthly_cache[ym] = pd.DataFrame()
            if not monthly_cache[ym].empty:
                areal_parts.append(monthly_cache[ym])

        if not areal_parts:
            events_report[str(ev_name)] = {
                "rows_1h": int(len(lvl_1h)),
                "has_rain": False,
                "has_levels": bool(not lvl_1h.empty),
                "total_rain_mm": 0.0,
            }
            continue

        areal_ev = pd.concat(areal_parts).sort_index()
        areal_ev = areal_ev[~areal_ev.index.duplicated(keep="first")]
        areal_win = areal_ev.loc[(areal_ev.index >= t_min) & (areal_ev.index <= t_max)].copy()
        feat_win = build_rainfall_features(
            areal_win,
            soil_saturation_pct=DEFAULT_SOIL_SATURATION_PCT,
            anchor_ts=None,
        )

        rain_keep = [c for c in (*ALL_RAIN_COLS, "n_stazioni_attive") if c in areal_win.columns]
        joined = areal_win[rain_keep].join(feat_win, how="left")
        joined = joined.join(lvl_1h, how="left")
        joined["evento"] = str(ev_name)

        valid_lvl = joined[joined[lvl_cols].notna().any(axis=1)].copy()
        frames.append(valid_lvl)

        events_report[str(ev_name)] = {
            "rows_1h": int(len(valid_lvl)),
            "has_rain": bool(valid_lvl["pioggia_totale_mm"].notna().any()),
            "has_levels": bool(not valid_lvl.empty),
            "total_rain_mm": round(float(areal_win["pioggia_totale_mm"].fillna(0.0).sum()), 2),
            "start_utc": str(valid_lvl.index.min()) if not valid_lvl.empty else None,
            "end_utc": str(valid_lvl.index.max()) if not valid_lvl.empty else None,
        }

    if not frames:
        return pd.DataFrame(), events_report

    aligned = pd.concat(frames).sort_index()
    aligned.index.name = "timestamp_utc"
    aligned.to_csv(ALIGNED_CACHE_PATH)
    return aligned, events_report


def _fit_hydro_ml_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 2.0,
    peak_weight_strength: float = 6.5,
) -> Tuple[Pipeline, RandomForestRegressor]:
    """
    Addestra l'ensemble fisico-ML (`PositiveRidge` + `RandomForestRegressor`) con pesatura
    quadratica sui colmi idrometrici per preservare l'ampiezza dei picchi rispetto alle ore di magra.
    """
    y_lo = float(np.quantile(y, 0.15))
    y_span = max(0.30, float(np.max(y)) - y_lo)
    sw = 1.0 + float(peak_weight_strength) * (np.clip((y - y_lo) / y_span, 0.0, 1.0) ** 2.0)

    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=float(alpha), positive=True)),
    ])
    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=2,
        random_state=42,
    )
    ridge.fit(X, y, ridge__sample_weight=sw)
    rf.fit(X, y, sample_weight=sw)
    return ridge, rf


def _predict_raw_ensemble(
    ridge: Pipeline,
    rf: RandomForestRegressor,
    X: np.ndarray,
) -> np.ndarray:
    return ENSEMBLE_RIDGE_WEIGHT * ridge.predict(X) + ENSEMBLE_RF_WEIGHT * rf.predict(X)


def _smooth_hydro_curve(
    values: np.ndarray,
    floor_val: Optional[float] = None,
) -> np.ndarray:
    """
    Smussa le discontinuità a gradini introdotte dal Random Forest sulla serie oraria
    preservando l'ampiezza dei colmi (Savitzky-Golay 5 punti, ordine 2) ed evitando
    sotto-elongazioni negative prima delle rampe ripide.
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 3:
        return arr.copy()
    if n >= 5:
        sm = savgol_filter(arr, window_length=5, polyorder=2)
    else:
        kernel = np.array([0.2, 0.6, 0.2], dtype=float)
        sm = np.convolve(np.pad(arr, 1, mode="edge"), kernel, mode="valid")
    min_bound = float(np.min(arr)) if floor_val is None else min(float(np.min(arr)), float(floor_val))
    return np.maximum(min_bound, sm)


def _compute_ensemble_peak_gain(
    ridge: Pipeline,
    rf: RandomForestRegressor,
    df_sub: pd.DataFrame,
    st_cols: Sequence[str],
    target_col: str,
    zero_base: float,
    max_gain: float = 1.22,
) -> float:
    """
    Calcola il fattore mediano di calibrazione d'ampiezza al picco sui soli eventi di training
    `(obs_peak - zero_base) / max(0.15, pred_peak - zero_base)`, limitato in `[1.0, max_gain]`.
    """
    if df_sub.empty or "evento" not in df_sub.columns:
        return 1.0
    X_sub = df_sub[list(st_cols)].fillna(0.0).to_numpy(dtype=float)
    preds = pd.Series(_predict_raw_ensemble(ridge, rf, X_sub), index=df_sub.index, dtype=float)
    ratios: List[float] = []
    for _, g in df_sub.groupby("evento"):
        obs_pk = float(g[target_col].max())
        if obs_pk - float(zero_base) <= 0.40:
            continue
        sm_ev = _smooth_hydro_curve(preds.loc[g.index].to_numpy(dtype=float))
        pred_pk = float(np.max(sm_ev))
        denom = max(0.15, pred_pk - float(zero_base))
        ratios.append((obs_pk - float(zero_base)) / denom)
    if not ratios:
        return 1.0
    return round(float(np.clip(np.median(ratios), 1.0, float(max_gain))), 4)


def _apply_peak_gain(raw_pred: np.ndarray, zero_base: float, peak_gain: float) -> np.ndarray:
    signal = np.maximum(0.0, raw_pred - float(zero_base))
    return np.where(raw_pred > float(zero_base), float(zero_base) + signal * float(peak_gain), raw_pred)


def train_rainfall_level_models(
    aligned_df: pd.DataFrame,
    stations: Sequence[str] = UPSTREAM_STATIONS,
    save_artifacts: bool = True,
) -> Tuple[dict, dict]:
    """
    Addestra i modelli `ml_ensemble` (PositiveRidge + RandomForest su deflusso continuo SCS-CN
    ed idrogrammi unitari dei sotto-bacini) per `Borgo Tossignano` e `Firenzuola Idro`,
    valutandoli in rigorosa Leave-One-Event-Out Cross-Validation (LOEO-CV).
    """
    models_dict: Dict[str, dict] = {}
    metrics_dict: Dict[str, dict] = {}

    for st in stations:
        if aligned_df.empty or st not in aligned_df.columns:
            models_dict[st] = {"mode": "fallback", "base_level_m": 0.15 if st == "Borgo Tossignano" else 0.78}
            metrics_dict[st] = {"mode": "fallback", "n_samples": 0}
            continue

        st_cols = [c for c in STATION_FEATURE_COLS.get(st, FEATURE_COLS) if c in aligned_df.columns]
        sub = aligned_df.dropna(subset=[st]).copy()
        if len(sub) < 24 or not st_cols:
            base_lvl = float(sub[st].median()) if not sub.empty else (0.15 if st == "Borgo Tossignano" else 0.78)
            models_dict[st] = {"mode": "fallback", "base_level_m": base_lvl}
            metrics_dict[st] = {"mode": "fallback", "n_samples": int(len(sub))}
            continue

        X = sub[st_cols].fillna(0.0).to_numpy(dtype=float)
        y = sub[st].to_numpy(dtype=float)
        X_z = np.zeros((1, len(st_cols)), dtype=float)

        ridge_full, rf_full = _fit_hydro_ml_ensemble(X, y, alpha=2.0, peak_weight_strength=6.5)
        zero_base_m = float(_predict_raw_ensemble(ridge_full, rf_full, X_z)[0])
        peak_gain_full = _compute_ensemble_peak_gain(ridge_full, rf_full, sub, st_cols, st, zero_base_m)
        raw_in_s = pd.Series(_predict_raw_ensemble(ridge_full, rf_full, X), index=sub.index, dtype=float)
        if "evento" in sub.columns:
            sm_in_s = raw_in_s.copy()
            for _, g_ev in sub.groupby("evento"):
                sm_in_s.loc[g_ev.index] = _smooth_hydro_curve(raw_in_s.loc[g_ev.index].to_numpy(dtype=float))
            raw_in_sm = sm_in_s.to_numpy(dtype=float)
        else:
            raw_in_sm = _smooth_hydro_curve(raw_in_s.to_numpy(dtype=float))
        pred_in = _apply_peak_gain(raw_in_sm, zero_base_m, peak_gain_full)
        rmse_in = float(np.sqrt(np.mean((y - pred_in) ** 2)))
        mae_in = float(np.mean(np.abs(y - pred_in)))

        # Validazione Leave-One-Event-Out (LOEO-CV) senza alcun data leakage
        loeo_preds = pd.Series(index=sub.index, dtype=float)
        loeo_by_event: Dict[str, dict] = {}
        events_list = list(sub["evento"].dropna().unique()) if "evento" in sub.columns else []

        if len(events_list) >= 2:
            for test_ev in events_list:
                tr = sub[sub["evento"] != test_ev]
                te = sub[sub["evento"] == test_ev]
                if len(tr) < 12 or te.empty:
                    continue
                X_tr = tr[st_cols].fillna(0.0).to_numpy(dtype=float)
                y_tr = tr[st].to_numpy(dtype=float)
                X_te = te[st_cols].fillna(0.0).to_numpy(dtype=float)

                r_cv, rf_cv = _fit_hydro_ml_ensemble(X_tr, y_tr, alpha=2.0, peak_weight_strength=6.5)
                zb_cv = float(_predict_raw_ensemble(r_cv, rf_cv, X_z)[0])
                pg_cv = _compute_ensemble_peak_gain(r_cv, rf_cv, tr, st_cols, st, zb_cv)
                raw_te_sm = _smooth_hydro_curve(_predict_raw_ensemble(r_cv, rf_cv, X_te))
                p_te = _apply_peak_gain(raw_te_sm, zb_cv, pg_cv)
                loeo_preds.loc[te.index] = p_te

            ins_s = pd.Series(pred_in, index=sub.index, dtype=float)
            for ev in events_list:
                se = sub[sub["evento"] == ev]
                y_ev = se[st]
                p_ev = loeo_preds.loc[se.index].dropna()
                if p_ev.empty:
                    continue
                y_al = y_ev.loc[p_ev.index]
                pi_ev = ins_s.loc[p_ev.index]
                rmse_ev = float(np.sqrt(np.mean((y_al - p_ev) ** 2)))
                mae_ev = float(np.mean(np.abs(y_al - p_ev)))
                ss_tot = float(np.sum((y_al - y_al.mean()) ** 2))
                r2_ev = 1.0 - float(np.sum((y_al - p_ev) ** 2)) / ss_tot if ss_tot > 1e-9 else 0.0
                dt_h = (p_ev.idxmax() - y_al.idxmax()).total_seconds() / 3600.0
                loeo_by_event[str(ev)] = {
                    "n_hours": int(len(y_al)),
                    "obs_peak_m": round(float(y_al.max()), 2),
                    "obs_peak_time_utc": str(y_al.idxmax())[:16],
                    "pred_peak_insample_m": round(float(pi_ev.max()), 2),
                    "pred_peak_loeo_m": round(float(p_ev.max()), 2),
                    "peak_err_loeo_m": round(float(p_ev.max() - y_al.max()), 2),
                    "peak_dt_h_loeo": round(float(dt_h), 1),
                    "rmse_loeo_m": round(rmse_ev, 3),
                    "mae_loeo_m": round(mae_ev, 3),
                    "r2_loeo": round(r2_ev, 3),
                }

        valid_loeo = loeo_preds.notna()
        rmse_loeo = (
            float(np.sqrt(np.mean((sub.loc[valid_loeo, st] - loeo_preds.loc[valid_loeo]) ** 2)))
            if valid_loeo.any()
            else rmse_in
        )
        mae_loeo = (
            float(np.mean(np.abs(sub.loc[valid_loeo, st] - loeo_preds.loc[valid_loeo])))
            if valid_loeo.any()
            else mae_in
        )

        models_dict[st] = {
            "mode": "ml_ensemble",
            "ridge": ridge_full,
            "rf": rf_full,
            "ridge_weight": ENSEMBLE_RIDGE_WEIGHT,
            "rf_weight": ENSEMBLE_RF_WEIGHT,
            "feature_cols": list(st_cols),
            "zero_base_m": round(zero_base_m, 4),
            "peak_gain": peak_gain_full,
            "min_level_m": float(np.min(y)),
            "max_level_m": float(np.max(y)),
            "base_level_m": float(np.quantile(y, 0.10)),
            "coefs": {c: round(float(v), 4) for c, v in zip(st_cols, ridge_full.named_steps["ridge"].coef_)},
        }
        metrics_dict[st] = {
            "mode": "ml_ensemble",
            "n_samples": int(len(sub)),
            "n_events": int(len(events_list)),
            "feature_cols": list(st_cols),
            "zero_base_m": round(zero_base_m, 3),
            "peak_gain": peak_gain_full,
            "rmse_m": round(rmse_loeo, 3),
            "mae_m": round(mae_loeo, 3),
            "rmse_insample_m": round(rmse_in, 3),
            "mae_insample_m": round(mae_in, 3),
            "min_obs_m": round(float(np.min(y)), 3),
            "max_obs_m": round(float(np.max(y)), 3),
            "loeo_by_event": loeo_by_event,
        }

    global _RUNTIME_BUNDLE_CACHE
    bundle = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "basin": "Fiume Santerno",
        "sklearn_version": sklearn.__version__,
        "feature_cols": list(FEATURE_COLS),
        "station_feature_cols": {k: list(v) for k, v in STATION_FEATURE_COLS.items()},
        "ensemble_weights": {"ridge": ENSEMBLE_RIDGE_WEIGHT, "rf": ENSEMBLE_RF_WEIGHT},
        "models": models_dict,
        "metrics": metrics_dict,
    }
    _RUNTIME_BUNDLE_CACHE = bundle
    if save_artifacts:
        try:
            joblib.dump(bundle, MODEL_BUNDLE_PATH)
            METRICS_PATH.write_text(json.dumps(metrics_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    return bundle, metrics_dict


def load_or_train_rain_level_bundle(path: Path = MODEL_BUNDLE_PATH) -> dict:
    """
    Carica `modello_pioggia_livello.joblib` verificando compatibilità di versione
    scikit-learn e `MODEL_SCHEMA_VERSION`. Se manca o è obsoleto, ri-addestra
    automaticamente dai CSV di progetto e mantiene il bundle in cache RAM.
    """
    global _RUNTIME_BUNDLE_CACHE
    if _RUNTIME_BUNDLE_CACHE is not None and _RUNTIME_BUNDLE_CACHE.get("schema_version") == MODEL_SCHEMA_VERSION:
        return _RUNTIME_BUNDLE_CACHE

    bundle = None
    if path.exists():
        try:
            loaded = joblib.load(path)
            if (
                isinstance(loaded, dict)
                and loaded.get("schema_version") == MODEL_SCHEMA_VERSION
                and loaded.get("sklearn_version") == sklearn.__version__
                and "models" in loaded
            ):
                bundle = loaded
        except Exception:
            bundle = None

    if bundle is None:
        aligned_auto, _ = build_historical_rainfall_level_dataset(use_cache=False)
        bundle, _ = train_rainfall_level_models(aligned_auto, save_artifacts=True)

    _RUNTIME_BUNDLE_CACHE = bundle
    return bundle


def _fallback_predict(feat_df: pd.DataFrame, base_level_m: float) -> np.ndarray:
    """Stima empirica di fallback basata sulle cumulate 3h, 12h e 24h."""
    r3 = feat_df["rain_3h"].to_numpy(dtype=float)
    r12 = feat_df["rain_12h"].to_numpy(dtype=float)
    r24 = feat_df["rain_24h"].to_numpy(dtype=float)
    return base_level_m + 0.025 * r3 + 0.020 * r12 + 0.012 * r24


def predict_upstream_levels(
    rainfall_df: pd.DataFrame,
    bundle: Optional[dict] = None,
    current_levels: Optional[Dict[str, float]] = None,
    forecast_start_utc: Optional[pd.Timestamp] = None,
    soil_saturation_pct: Optional[float] = None,
    saturation_anchor_ts: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Dato un DataFrame di pioggia areale (osservato + previsto a +48h con sotto-bacini),
    stima l'evoluzione oraria del livello a monte (`Firenzuola Idro`, `Borgo Tossignano`)
    e individua il picco previsto con ancoraggio C0 morbido all'osservazione reale a `t0`.
    """
    if bundle is None:
        bundle = load_or_train_rain_level_bundle(MODEL_BUNDLE_PATH)

    sorted_df = rainfall_df.sort_index()
    if sorted_df.empty:
        return pd.DataFrame(), {}

    if forecast_start_utc is not None:
        fc_mask = sorted_df.index >= forecast_start_utc
    elif "source" in sorted_df.columns and (sorted_df["source"] == "previsto").any():
        fc_mask = sorted_df["source"] == "previsto"
    else:
        fc_mask = pd.Series(True, index=sorted_df.index)

    t0_anchor = saturation_anchor_ts if saturation_anchor_ts is not None else (
        sorted_df.index[fc_mask][0] if fc_mask.any() else None
    )
    eff_sat_pct = DEFAULT_SOIL_SATURATION_PCT if soil_saturation_pct is None else float(np.clip(soil_saturation_pct, 0.0, 100.0))

    feat_df = build_rainfall_features(
        sorted_df,
        soil_saturation_pct=eff_sat_pct,
        anchor_ts=t0_anchor,
    )
    sat_series, _ = compute_dynamic_soil_saturation(
        sorted_df["pioggia_totale_mm"],
        initial_saturation_pct=soil_saturation_pct,
        anchor_ts=t0_anchor,
    )

    active_mask = fc_mask if fc_mask.any() else pd.Series(True, index=sorted_df.index)
    if abs(eff_sat_pct - DEFAULT_SOIL_SATURATION_PCT) < 1e-6:
        diag_rf = 1.0
    else:
        pe_sat, _ = _continuous_scs_runoff(
            sorted_df["pioggia_totale_mm"],
            soil_saturation_pct=eff_sat_pct,
            anchor_ts=t0_anchor,
        )
        pe_ref, _ = _continuous_scs_runoff(
            sorted_df["pioggia_totale_mm"],
            soil_saturation_pct=DEFAULT_SOIL_SATURATION_PCT,
            anchor_ts=t0_anchor,
        )
        pe_sat_sum = float(pe_sat.loc[active_mask].sum())
        pe_ref_sum = float(pe_ref.loc[active_mask].sum())
        if pe_ref_sum > 0.15:
            diag_rf = round(float(np.clip(pe_sat_sum / pe_ref_sum, 0.45, 1.85)), 3)
        else:
            diag_rf = round(saturation_runoff_factor(eff_sat_pct), 3)
    rk_series = pd.Series(np.full(len(feat_df), diag_rf), index=feat_df.index, dtype=float)

    preds_df = pd.DataFrame(index=feat_df.index)
    preds_df["pioggia_totale_mm"] = sorted_df["pioggia_totale_mm"].values
    preds_df["api_decay"] = feat_df["api_decay"].round(2).values
    preds_df["saturazione_pct"] = sat_series.values
    preds_df["runoff_k"] = rk_series.round(3).values
    if "source" in sorted_df.columns:
        preds_df["source"] = sorted_df["source"].values

    peaks_summary: Dict[str, dict] = {}
    fc_indices = feat_df.index[fc_mask]
    future_rain_mm = (
        float(sorted_df.loc[fc_mask, "pioggia_totale_mm"].fillna(0.0).sum())
        if fc_mask.any()
        else 0.0
    )

    for st, m_info in bundle["models"].items():
        mode = m_info.get("mode", "fallback")
        st_cols = m_info.get("feature_cols", STATION_FEATURE_COLS.get(st, FEATURE_COLS))
        if mode == "ml_ensemble":
            X_st = feat_df[st_cols].fillna(0.0).to_numpy(dtype=float)
            w_r = float(m_info.get("ridge_weight", ENSEMBLE_RIDGE_WEIGHT))
            w_f = float(m_info.get("rf_weight", ENSEMBLE_RF_WEIGHT))
            raw_pred = w_r * m_info["ridge"].predict(X_st) + w_f * m_info["rf"].predict(X_st)
            X_z = np.zeros((1, len(st_cols)), dtype=float)
            zero_base = float(
                m_info.get(
                    "zero_base_m",
                    w_r * m_info["ridge"].predict(X_z)[0] + w_f * m_info["rf"].predict(X_z)[0],
                )
            )
        else:
            zero_base = float(m_info.get("base_level_m", 0.5))
            raw_pred = _fallback_predict(feat_df, zero_base)

        peak_gain = float(m_info.get("peak_gain", 1.0))
        raw_pred_smooth = _smooth_hydro_curve(raw_pred)
        pure_model_curve = _apply_peak_gain(raw_pred_smooth, zero_base, peak_gain)
        series_pred = pd.Series(pure_model_curve, index=feat_df.index, dtype=float)

        if len(fc_indices) > 0:
            t0 = fc_indices[0]
            has_obs_t0 = bool(current_levels and st in current_levels and current_levels[st] is not None)
            if has_obs_t0:
                obs_t0 = float(current_levels[st])
                err_t0 = obs_t0 - float(series_pred.loc[t0])
                signed_dt_h = (feat_df.index - t0).total_seconds() / 3600.0
                dt_post = np.maximum(0.0, signed_dt_h)
                dt_pre = np.maximum(0.0, -signed_dt_h)
                tau_pre = 4.0
                min_phys = min(obs_t0, float(m_info.get("min_level_m", obs_t0)))

                # Senza pioggia futura (< 1 mm) e con fiume già più basso del modello (err_t0 < 0),
                # impedisce qualsiasi risalita spuria sopra obs_t0 consentendo comunque l'esaurimento post-piena
                if future_rain_mm < 1.0 and err_t0 < 0.0:
                    anchored_post = np.minimum(obs_t0, pure_model_curve + err_t0 * np.exp(-dt_post / 5.0))
                    anchored_post = np.maximum(anchored_post, min_phys)
                else:
                    tau_h = 5.0 if err_t0 < 0.0 else 14.0
                    anchored_post = pure_model_curve + err_t0 * np.exp(-dt_post / tau_h)
                    anchored_post = np.maximum(anchored_post, min_phys)

                pre_arr = np.maximum(min_phys, pure_model_curve + err_t0 * np.exp(-dt_pre / tau_pre))
                series_pred = pd.Series(
                    np.where(signed_dt_h >= 0.0, anchored_post, pre_arr),
                    index=feat_df.index,
                    dtype=float,
                )

        preds_df[f"{st}_livello_m"] = series_pred.round(3)

        fc_slice = series_pred[fc_mask] if fc_mask.any() else series_pred
        pk_time = fc_slice.idxmax()
        pk_val = float(fc_slice.loc[pk_time])
        sat_at_pk = float(sat_series.loc[pk_time])
        sat_max = float(sat_series.max())
        rk_at_pk = float(rk_series.loc[pk_time])
        peaks_summary[st] = {
            "peak_level_m": round(pk_val, 2),
            "peak_time_utc": pk_time,
            "mode": mode,
            "soil_saturation_pct": None if soil_saturation_pct is None else round(float(soil_saturation_pct), 1),
            "peak_saturation_pct": round(sat_at_pk, 1),
            "max_saturation_pct": round(sat_max, 1),
            "runoff_factor": round(rk_at_pk, 3),
        }

    return preds_df, peaks_summary


def extract_propagation_rain_context(
    rainfall_df: pd.DataFrame,
    peak_time_utc: Optional[pd.Timestamp],
    bt_peak_m: Optional[float] = None,
) -> Optional[dict]:
    """
    Estrae i descrittori fisici adimensionali del regime di pioggia nelle 48h precedenti il colmo
    a Borgo Tossignano per modulare la propagazione Monte -> Valle (laminazione golenale e apporti
    del medio bacino):
    - `impulsiveness`: max pioggia 3h / cumulata 48h (distingue eventi impulsivi da piene voluminose)
    - `medio_share`: quota di pioggia 48h sul medio bacino rispetto a (alto + medio)
    """
    if rainfall_df is None or rainfall_df.empty or peak_time_utc is None or "pioggia_totale_mm" not in rainfall_df.columns:
        return None
    pk_t = pd.Timestamp(peak_time_utc)
    df = rainfall_df.sort_index()
    win = df.loc[(df.index > pk_t - pd.Timedelta(hours=48)) & (df.index <= pk_t)]
    if win.empty:
        return None
    s_tot = win["pioggia_totale_mm"].fillna(0.0).clip(lower=0.0)
    r48_tot = float(s_tot.sum())
    r3_max = float(s_tot.rolling(3, min_periods=1).sum().max()) if len(s_tot) > 0 else 0.0
    s_alto = win["pioggia_alto_mm"].fillna(s_tot).clip(lower=0.0) if "pioggia_alto_mm" in win.columns else s_tot
    s_medio = win["pioggia_medio_mm"].fillna(s_tot).clip(lower=0.0) if "pioggia_medio_mm" in win.columns else s_tot
    r48_alto = float(s_alto.sum())
    r48_medio = float(s_medio.sum())
    return {
        "rain_48h_tot_mm": round(r48_tot, 2),
        "rain_3h_max_mm": round(r3_max, 2),
        "impulsiveness": round(r3_max / max(10.0, r48_tot), 4),
        "medio_share": round(r48_medio / max(1.0, r48_alto + r48_medio), 4),
        "bt_peak_m": None if bt_peak_m is None else round(float(bt_peak_m), 3),
    }


def to_propagation_inputs(
    peaks_summary: Dict[str, dict],
    stations: Sequence[str] = ("Borgo Tossignano",),
) -> Dict[str, dict]:
    """
    Converte le stime di picco a monte nel formato `observed_inputs` richiesto da
    `propagazione_picchi.propagate_peaks(prop_model, observed_inputs)`.
    """
    obs_inputs: Dict[str, dict] = {}
    for st in stations:
        info = peaks_summary.get(st)
        if info and info.get("peak_level_m") is not None and info.get("peak_time_utc") is not None:
            obs_inputs[st] = {
                "level_m": float(info["peak_level_m"]),
                "time": pd.Timestamp(info["peak_time_utc"]),
            }
    return obs_inputs


def _shift_series_fractional_hours(series: pd.Series, lag_hours: float) -> np.ndarray:
    """Trasla una serie oraria di `lag_hours` ore (anche frazionarie) con interpolazione lineare."""
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    if n == 0 or lag_hours <= 1e-6:
        return vals.copy()
    t_orig = np.arange(n, dtype=float)
    t_query = t_orig - float(lag_hours)
    return np.interp(t_query, t_orig, vals, left=float(vals[0]), right=float(vals[-1]))


def build_all_station_curves(
    upstream_curve: pd.DataFrame,
    downstream_table: Sequence[dict],
    prop_model: dict,
    driver_station: str = "Borgo Tossignano",
    t0_anchor: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Estende `upstream_curve` calcolando le curve orarie stimate (`{stazione}_livello_m`)
    per tutte le stazioni dell'asta del Santerno (da Firenzuola Idro a S.Bernardino),
    traslando la forma d'onda di `driver_station` secondo i tempi di propagazione calibrati
    (`lag_minutes`) e raccordandola in modo coerente con il picco `livello_m` della tabella
    di propagazione e con il livello osservato a `t0_anchor` (come nell'app Senio).
    """
    out = upstream_curve.copy()
    drv_col = f"{driver_station}_livello_m"
    if out.empty or drv_col not in out.columns:
        return out

    drv_series = out[drv_col].astype(float)
    relations_drv = prop_model.get("relations", {}).get(driver_station, {})

    if t0_anchor is None:
        if "source" in out.columns and (out["source"] == "previsto").any():
            t0_eff = out.index[out["source"] == "previsto"][0]
        else:
            t0_eff = out.index[0]
    else:
        t0_eff = pd.Timestamp(t0_anchor)
        if t0_eff < out.index.min():
            t0_eff = out.index.min()
        elif t0_eff > out.index.max():
            t0_eff = out.index.max()

    t0_pos = int(np.argmin(np.abs((out.index - t0_eff).total_seconds())))
    dt_from_t0 = np.maximum(0.0, (out.index - out.index[t0_pos]).total_seconds() / 3600.0)
    after_t0 = out.index >= out.index[t0_pos]

    for row in downstream_table:
        st_name = row.get("stazione")
        if not st_name:
            continue
        col_name = f"{st_name}_livello_m"
        if col_name in out.columns:
            continue

        st_pk = row.get("livello_m")
        obs_lvl = row.get("livello_osservato_m")
        stato_str = str(row.get("stato", ""))
        if st_pk is None:
            continue
        st_pk_f = float(st_pk)

        rel = relations_drv.get(st_name, {})
        lag_min = float(rel.get("lag_minutes", float(rel.get("lag_hours", 0.0)) * 60.0))
        lag_h = max(0.0, lag_min / 60.0)

        shifted = _shift_series_fractional_hours(drv_series, lag_h)
        s_min = float(np.min(shifted))
        s_max = float(np.max(shifted))
        obs_f = float(obs_lvl) if obs_lvl is not None else None

        if stato_str.startswith("Stabile") and obs_f is not None:
            out[col_name] = round(obs_f, 3)
            continue

        if (s_max - s_min) < 0.03 or (obs_f is not None and abs(st_pk_f - obs_f) < 0.03 and (s_max - s_min) < 0.08):
            out[col_name] = round(st_pk_f, 3)
            continue

        if rel:
            nat_low = float(_predict_pair_level(rel, s_min))
        elif obs_f is not None:
            nat_low = obs_f
        else:
            nat_low = max(0.0, st_pk_f - (s_max - s_min))

        st_low = min(st_pk_f, nat_low)
        shape_u = np.clip((shifted - s_min) / max(0.03, s_max - s_min), 0.0, 1.0)
        nat_curve = st_low + shape_u * (st_pk_f - st_low)

        if obs_f is not None:
            err_t0 = obs_f - float(nat_curve[t0_pos])
            tau_ds = max(3.0, lag_h)
            signed_ds = (out.index - out.index[t0_pos]).total_seconds() / 3600.0
            tau_pre_ds = min(4.0, tau_ds)
            decay_w = np.where(
                signed_ds >= 0.0,
                np.exp(-np.maximum(0.0, signed_ds) / tau_ds),
                np.exp(-np.maximum(0.0, -signed_ds) / tau_pre_ds),
            )
            curve = np.maximum(0.0, nat_curve + err_t0 * decay_w)
        else:
            curve = np.maximum(0.0, nat_curve)

        out[col_name] = np.round(curve, 3)

    return out


def forecast_and_propagate(
    rainfall_df: pd.DataFrame,
    bundle: Optional[dict] = None,
    prop_model: Optional[dict] = None,
    current_levels: Optional[Dict[str, float]] = None,
    driver_stations: Sequence[str] = ("Borgo Tossignano",),
) -> Tuple[pd.DataFrame, Dict[str, dict], List[dict]]:
    """
    Pipeline completa: pioggia areale -> livelli/picchi a monte -> propagazione a valle.
    """
    preds_df, peaks_summary = predict_upstream_levels(
        rainfall_df,
        bundle=bundle,
        current_levels=current_levels,
    )
    if prop_model is None:
        prop_model = load_propagation_model()
    obs_inputs = to_propagation_inputs(peaks_summary, stations=driver_stations)
    bt_pk_info = peaks_summary.get("Borgo Tossignano", {})
    rain_ctx = extract_propagation_rain_context(
        rainfall_df,
        peak_time_utc=bt_pk_info.get("peak_time_utc"),
        bt_peak_m=bt_pk_info.get("peak_level_m"),
    )
    downstream_table = propagate_peaks(prop_model, obs_inputs, rain_context=rain_ctx)
    return preds_df, peaks_summary, downstream_table


def main() -> None:
    aligned, ev_report = build_historical_rainfall_level_dataset(use_cache=False)
    print("Report allineamento eventi:")
    for ev, info in ev_report.items():
        print(f"  - {ev}: {info}")
    _, metrics = train_rainfall_level_models(aligned, save_artifacts=True)
    print("Metriche addestramento (LOEO-CV + In-Sample):", json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
