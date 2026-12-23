"""
assimilazione_rt.py
Gestisce l'aggiornamento in tempo reale (assimilazione) man mano che arrivano
nuove osservazioni reali di precipitazione e livelli idrometrici ARPAE SIMC:
1. Recupera piogge orarie (B13011) e livelli idrometrici (B13215) delle 7 stazioni
   del Santerno da Allerta Meteo Emilia-Romagna (con fallback su archivio ARPAE .json.gz).
2. Sostituisce le ore passate di pioggia con l'osservato reale.
3. Applica i livelli idrometrici osservati più recenti (con eventuale sovrascrittura
   manuale dell'utente) per l'ancoraggio dolce a monte (Borgo Tossignano / Firenzuola Idro).
4. Aggiorna la propagazione Peak-to-Peak verso valle fino a S.Bernardino preservando
   i tempi di corrivazione calibrati.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from meteo_arpae_rt import (
    ARPAE_STORICO_BASE_URL,
    BASE_DIR,
    SANTERNO_HYDRO_STATIONS,
    build_unified_rainfall_series,
    compute_areal_rainfall,
    discover_model_json_files,
    fetch_allertameteo_levels,
    fetch_allertameteo_precip,
    fetch_arpae_observed_levels,
    fetch_arpae_observed_precip,
    load_and_compute_models,
)
from modello_pioggia_livello import (
    UPSTREAM_STATIONS,
    build_all_station_curves,
    extract_propagation_rain_context,
    load_or_train_rain_level_bundle,
    predict_upstream_levels,
    to_propagation_inputs,
)
from pesi_bacino import WEIGHTS_CACHE_PATH, load_weights_cache
from propagazione_picchi import load_propagation_model, propagate_peaks


TRANSIT_MARGIN_MINUTES = 180
HYDRO_HISTORY_HOURS = 24


def _load_or_train_rain_level_bundle() -> dict:
    return load_or_train_rain_level_bundle()


def _normalize_hydro_df_index(hydro_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if hydro_df is None or hydro_df.empty:
        return pd.DataFrame(columns=list(SANTERNO_HYDRO_STATIONS))
    df = hydro_df.copy()
    idx = pd.to_datetime(df.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx
    df = df[~df.index.isna()].sort_index()
    return df


def _extract_recent_station_peak(
    hydro_df: Optional[pd.DataFrame],
    station: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> Tuple[Optional[float], Optional[pd.Timestamp]]:
    """
    Estrae il massimo livello idrometrico reale osservato per `station`
    nella finestra `(window_start, window_end]` in UTC tz-naive, filtrando
    eventuali outlier non fisici fuori da `[-5.0, 25.0]`.
    """
    if hydro_df is None or hydro_df.empty or station not in hydro_df.columns:
        return None, None
    ws = pd.Timestamp(window_start)
    we = pd.Timestamp(window_end)
    if ws.tzinfo is not None:
        ws = ws.tz_convert("UTC").tz_localize(None)
    if we.tzinfo is not None:
        we = we.tz_convert("UTC").tz_localize(None)

    s = pd.to_numeric(hydro_df[station], errors="coerce").dropna()
    if s.empty:
        return None, None
    s = s[(s >= -5.0) & (s <= 25.0)]
    if s.empty:
        return None, None
    idx = s.index
    if getattr(idx, "tz", None) is not None:
        s.index = idx.tz_convert("UTC").tz_localize(None)
    s_win = s.loc[(s.index > ws) & (s.index <= we)]
    if s_win.empty:
        return None, None
    pk_ts = s_win.idxmax()
    pk_val = float(s_win.loc[pk_ts])
    return round(pk_val, 2), pd.Timestamp(pk_ts)


def _download_current_arpae_gz(year_month: Optional[str] = None) -> bytes:
    ym = year_month or pd.Timestamp.utcnow().strftime("%Y-%m")
    url = f"{ARPAE_STORICO_BASE_URL}/{ym}.json.gz"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.content


def _build_empty_hydro_latest() -> Dict[str, dict]:
    return {
        st: {
            "level_m": None,
            "time_utc": None,
            "age_hours": None,
            "is_recent": False,
            "status": "mancante",
            "source": "nessuno",
        }
        for st in SANTERNO_HYDRO_STATIONS
    }


def run_realtime_assimilation(
    observed_levels_now: Optional[Dict[str, Optional[float]]] = None,
    model_paths: Optional[Mapping[str, Path]] = None,
    observed_hours: int = 48,
    forecast_hours: int = 48,
    local_observed_gz: Optional[Path] = None,
    driver_stations: Sequence[str] = ("Borgo Tossignano",),
    fetch_observed: bool = True,
    stale_hours: float = 3.0,
    soil_saturation_pct: Optional[float] = 50.0,
) -> dict:
    """
    Esegue un ciclo completo di assimilazione real-time (piogge + idrometri)
    e previsione monte-valle lungo l'asta del Fiume Santerno.
    """
    weights = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights is None:
        raise FileNotFoundError(
            f"File pesi bacino non trovato ({WEIGHTS_CACHE_PATH}). Esegui prima pesi_bacino.py."
        )

    stations = list(weights.get("weights", {}).keys())

    # 1. Recupera piogge (B13011) e livelli idrometrici (B13215) in tempo reale:
    #    Fonte primaria = Allerta Meteo Emilia-Romagna; fallback = archivio ARPAE YYYY-MM.json.gz
    obs_areal = pd.DataFrame()
    obs_stations_df = pd.DataFrame()
    hydro_levels_df = pd.DataFrame(columns=list(SANTERNO_HYDRO_STATIONS))
    hydro_latest = _build_empty_hydro_latest()
    observed_error: Optional[str] = None
    rain_observed_source = "nessuno"

    if fetch_observed:
        need_arpae_fallback = local_observed_gz is not None and local_observed_gz.exists()
        if not need_arpae_fallback:
            try:
                obs_st = fetch_allertameteo_precip(
                    stations,
                    last_hours=int(observed_hours),
                )
                if not obs_st.empty:
                    obs_stations_df = obs_st
                    obs_areal = compute_areal_rainfall(obs_st, weights_payload=weights)
                    rain_observed_source = "allerta_meteo"

                hydro_levels_df, hydro_latest = fetch_allertameteo_levels(
                    SANTERNO_HYDRO_STATIONS,
                    stale_hours=stale_hours,
                    history_hours=HYDRO_HISTORY_HOURS,
                )
                for st_info in hydro_latest.values():
                    st_info["source"] = "allerta_meteo" if st_info["level_m"] is not None else "nessuno"
            except Exception as exc:
                observed_error = f"Allerta Meteo non raggiungibile ({exc}); provo fallback ARPAE."
                need_arpae_fallback = True

            if obs_areal.empty or all(v["level_m"] is None for v in hydro_latest.values()):
                need_arpae_fallback = True

        if need_arpae_fallback:
            try:
                if local_observed_gz is not None and local_observed_gz.exists():
                    gz_bytes = local_observed_gz.read_bytes()
                else:
                    gz_bytes = _download_current_arpae_gz()

                if obs_areal.empty:
                    obs_st = fetch_arpae_observed_precip(
                        stations,
                        last_hours=observed_hours,
                        raw_gz_bytes=gz_bytes,
                    )
                    if not obs_st.empty:
                        obs_stations_df = obs_st
                        obs_areal = compute_areal_rainfall(obs_st, weights_payload=weights)
                        rain_observed_source = "arpae_storico"

                if all(v["level_m"] is None for v in hydro_latest.values()):
                    hydro_levels_df, hydro_latest = fetch_arpae_observed_levels(
                        SANTERNO_HYDRO_STATIONS,
                        last_hours=observed_hours,
                        raw_gz_bytes=gz_bytes,
                        stale_hours=stale_hours,
                    )
                    for st_info in hydro_latest.values():
                        st_info["source"] = "arpae_auto" if st_info["level_m"] is not None else "nessuno"
            except Exception as exc:
                observed_error = f"{observed_error + ' | ' if observed_error else ''}{exc}"

    hydro_levels_df = _normalize_hydro_df_index(hydro_levels_df)

    # 2. Applica eventuale sovrascrittura manuale dell'utente sui livelli osservati
    now_utc = pd.Timestamp.utcnow().tz_localize(None).floor("min")
    ref_now_12h = hydro_levels_df.index.max() if not hydro_levels_df.empty else now_utc
    hydro_recent_peaks: Dict[str, dict] = {}
    for st in SANTERNO_HYDRO_STATIONS:
        pk12_m, pk12_ts = _extract_recent_station_peak(
            hydro_levels_df,
            st,
            ref_now_12h - pd.Timedelta(hours=12),
            ref_now_12h,
        )
        hydro_recent_peaks[st] = {
            "peak_level_m": pk12_m,
            "peak_time_utc": pk12_ts,
        }

    effective_upstream_levels: Dict[str, float] = {}
    for st in SANTERNO_HYDRO_STATIONS:
        manual_val = observed_levels_now.get(st) if observed_levels_now else None
        if manual_val is not None:
            hydro_latest[st] = {
                "level_m": round(float(manual_val), 2),
                "time_utc": now_utc,
                "age_hours": 0.0,
                "is_recent": True,
                "status": "ok",
                "source": "manuale",
            }
        info = hydro_latest[st]
        if st in UPSTREAM_STATIONS and info["level_m"] is not None and info["is_recent"]:
            effective_upstream_levels[st] = float(info["level_m"])

    # 3. Cerca o carica i JSON dei modelli meteo
    if model_paths is None:
        discovered = discover_model_json_files(BASE_DIR)
        resolved_paths: Dict[str, Path] = {p.stem: p for p in discovered}
    else:
        resolved_paths = {str(k): Path(v) for k, v in model_paths.items()}

    if not resolved_paths:
        return {
            "status": "no_model_jsons",
            "model_files": [],
            "rain_observed_source": rain_observed_source,
            "observed_areal": obs_areal,
            "observed_stations": obs_stations_df,
            "observed_hours": int(len(obs_areal)),
            "observed_last_utc": obs_areal.index.max() if not obs_areal.empty else None,
            "observed_error": observed_error,
            "hydro_levels_df": hydro_levels_df,
            "hydro_latest": hydro_latest,
            "hydro_recent_peaks": hydro_recent_peaks,
            "models_areal": {},
            "unified_rainfall": pd.DataFrame(),
            "upstream_curve": pd.DataFrame(),
            "upstream_peaks": {},
            "downstream_table": [],
            "by_model_propagation": {},
        }

    # 4. Calcola pioggia areale per ciascun modello + media d'ensemble
    models_areal = load_and_compute_models(
        resolved_paths,
        weights_payload=weights,
        max_hours=forecast_hours,
    )
    bundle = _load_or_train_rain_level_bundle()
    prop_model = load_propagation_model()

    def _run_scenario(fc_df: pd.DataFrame) -> dict:
        unified_s = build_unified_rainfall_series(
            observed_areal_df=obs_areal,
            forecast_areal_df=fc_df,
            observed_hours=observed_hours,
            forecast_hours=forecast_hours,
        )
        raw_curve_s, _ = predict_upstream_levels(
            unified_s,
            bundle=bundle,
            current_levels=None,
            soil_saturation_pct=soil_saturation_pct,
        )
        anchored_curve_s, peaks_s = predict_upstream_levels(
            unified_s,
            bundle=bundle,
            current_levels=effective_upstream_levels if effective_upstream_levels else None,
            soil_saturation_pct=soil_saturation_pct,
        )

        fc_mask_s = (
            unified_s["source"] == "previsto"
            if "source" in unified_s.columns
            else pd.Series(True, index=unified_s.index)
        )
        t0_s = unified_s.index[fc_mask_s][0] if fc_mask_s.any() else unified_s.index[0]
        if not hydro_levels_df.empty:
            hydro_max_ts = hydro_levels_df.index.max()
            if abs((hydro_max_ts - t0_s).total_seconds()) <= 48 * 3600:
                ref_now = max(t0_s, hydro_max_ts)
            else:
                ref_now = t0_s
        else:
            ref_now = t0_s

        for st, pk in peaks_s.items():
            col = f"{st}_livello_m"
            raw_t0 = float(raw_curve_s.loc[t0_s, col]) if col in raw_curve_s.columns else None
            obs_t0 = effective_upstream_levels.get(st)
            pk["raw_at_t0_m"] = round(raw_t0, 2) if raw_t0 is not None else None
            pk["obs_at_t0_m"] = round(obs_t0, 2) if obs_t0 is not None else None
            pk["obs_source"] = hydro_latest.get(st, {}).get("source", "nessuno")
            pk["bias_correction_m"] = (
                round(obs_t0 - raw_t0, 2) if (obs_t0 is not None and raw_t0 is not None) else 0.0
            )
            pk["future_peak_level_m"] = pk["peak_level_m"]
            pk["future_peak_time_utc"] = pk["peak_time_utc"]
            pk["past_peak_dominated"] = False
            pk["past_peak_level_m"] = None
            pk["past_peak_time_utc"] = None

            if (
                pk["obs_source"] != "manuale"
                and not hydro_levels_df.empty
                and st in hydro_levels_df.columns
            ):
                max_lag_min = int(
                    prop_model.get("relations", {}).get(st, {}).get("S.Bernardino", {}).get("lag_minutes", 425)
                )
                transit_window = pd.Timedelta(minutes=max_lag_min + TRANSIT_MARGIN_MINUTES)
                past_pk_m, past_pk_ts = _extract_recent_station_peak(
                    hydro_levels_df,
                    st,
                    ref_now - transit_window,
                    ref_now,
                )
                pk["past_peak_level_m"] = past_pk_m
                pk["past_peak_time_utc"] = past_pk_ts

                if past_pk_m is not None and past_pk_ts is not None:
                    lowflow_ref = 0.35 if st == "Borgo Tossignano" else 0.85
                    obs_now = pk.get("obs_at_t0_m")
                    is_real_wave = (past_pk_m > lowflow_ref + 0.20) or (
                        obs_now is not None and (past_pk_m - float(obs_now)) >= 0.15
                    )
                    if is_real_wave and past_pk_m > float(pk["future_peak_level_m"]) + 0.02:
                        pk["peak_level_m"] = past_pk_m
                        pk["peak_time_utc"] = past_pk_ts
                        pk["past_peak_dominated"] = True
                        if "saturazione_pct" in anchored_curve_s.columns and not anchored_curve_s.empty:
                            near_pos = int(np.argmin(np.abs((anchored_curve_s.index - past_pk_ts).total_seconds())))
                            pk["peak_saturation_pct"] = round(
                                float(anchored_curve_s["saturazione_pct"].iloc[near_pos]), 1
                            )

                # Innesta la forma d'onda reale osservata in anchored_curve_s per gli istanti <= t0_s
                s_obs_raw = pd.to_numeric(hydro_levels_df[st], errors="coerce").dropna()
                s_obs_raw = s_obs_raw[(s_obs_raw >= -5.0) & (s_obs_raw <= 25.0)]
                if not s_obs_raw.empty and col in anchored_curve_s.columns:
                    s_obs_hr = s_obs_raw.resample("1h").mean().dropna()
                    if past_pk_m is not None and past_pk_ts is not None:
                        pk_hr = past_pk_ts.floor("1h")
                        if pk_hr in s_obs_hr.index:
                            s_obs_hr.loc[pk_hr] = max(float(s_obs_hr.loc[pk_hr]), float(past_pk_m))
                    idx_overlap = anchored_curve_s.index.intersection(s_obs_hr.index)
                    idx_overlap = idx_overlap[idx_overlap <= t0_s]
                    if len(idx_overlap) > 0:
                        anchored_curve_s.loc[idx_overlap, col] = np.round(
                            s_obs_hr.loc[idx_overlap].to_numpy(dtype=float), 3
                        )

        obs_inputs_s = to_propagation_inputs(peaks_s, stations=driver_stations)
        bt_pk_s = peaks_s.get("Borgo Tossignano", {})
        bt_pk_time = bt_pk_s.get("peak_time_utc")
        rain_ctx_s = extract_propagation_rain_context(
            unified_s,
            peak_time_utc=bt_pk_time,
            bt_peak_m=bt_pk_s.get("peak_level_m"),
        )
        ds_table_s = propagate_peaks(prop_model, obs_inputs_s, rain_context=rain_ctx_s)

        manual_driver = any(peaks_s.get(drv, {}).get("obs_source") == "manuale" for drv in driver_stations)
        any_past_dominated = any(peaks_s.get(drv, {}).get("past_peak_dominated", False) for drv in driver_stations)
        wave_strengths = []
        rises_now = []
        excesses_lowflow = []
        for drv in driver_stations:
            pk_drv = peaks_s.get(drv, {})
            pk_lvl = pk_drv.get("peak_level_m")
            obs_drv = pk_drv.get("obs_at_t0_m")
            lowflow_ref = 0.35 if drv == "Borgo Tossignano" else 0.85
            if pk_lvl is not None:
                exc = max(0.0, float(pk_lvl) - lowflow_ref)
                excesses_lowflow.append(exc)
                if obs_drv is not None:
                    r_now = max(0.0, float(pk_lvl) - float(obs_drv))
                    rises_now.append(r_now)
                    wave_strengths.append(max(exc, r_now))
                else:
                    wave_strengths.append(exc)

        is_dry_stable = (
            not any_past_dominated
            and bool(rises_now)
            and max(rises_now) < 0.05
            and (max(excesses_lowflow) if excesses_lowflow else 0.0) < 0.20
        )
        max_wave = max(wave_strengths) if wave_strengths else None
        blend_w = 1.0 if max_wave is None else min(1.0, max_wave / 0.55)

        for row in ds_table_s:
            st_name = row["stazione"]
            h_info = hydro_latest.get(st_name, {})
            obs_lvl = h_info.get("level_m")
            row["livello_osservato_m"] = obs_lvl
            row["orario_osservato_utc"] = h_info.get("time_utc")
            row["stato_sensore"] = h_info.get("status", "mancante")
            row["fonte_osservato"] = h_info.get("source", "nessuno")

            if row["livello_m"] is None and st_name in peaks_s:
                pk_st = peaks_s[st_name]
                row["livello_m"] = pk_st["peak_level_m"]
                row["orario"] = pk_st["peak_time_utc"]
                if pk_st.get("past_peak_dominated"):
                    row["stato"] = "Picco già osservato"
                    row["stazioni_guida"] = "Osservato recente (picco di monte)"
                else:
                    row["stato"] = (
                        "Stabile (nessuna piena)"
                        if (obs_lvl is not None and abs(float(pk_st["peak_level_m"]) - float(obs_lvl)) < 0.05)
                        else "Stimato (ML)"
                    )
                    row["stazioni_guida"] = "Modello pioggia → livello"
                continue

            if st_name in driver_stations:
                if peaks_s.get(st_name, {}).get("past_peak_dominated"):
                    row["stato"] = "Picco già osservato (onda in transito)"
                    row["stazioni_guida"] = "Osservato recente (picco di monte)"
                elif is_dry_stable:
                    row["stato"] = "Stabile (nessuna piena)"
                    row["stazioni_guida"] = "Modello pioggia → livello"
                elif manual_driver and obs_lvl is not None and abs(float(row["livello_m"]) - float(obs_lvl)) < 0.05:
                    row["stato"] = "Osservato (manuale)"
                    row["stazioni_guida"] = "Modello pioggia → livello"
                else:
                    row["stato"] = "Stimato (ML)"
                    row["stazioni_guida"] = "Modello pioggia → livello"
                continue

            if obs_lvl is not None and row["livello_m"] is not None:
                raw_prop = float(row["livello_m"])
                if is_dry_stable:
                    row["livello_m"] = round(float(obs_lvl), 2)
                    row["stato"] = "Stabile (nessuna piena)"
                else:
                    target_flood = max(float(obs_lvl), raw_prop)
                    anchored_val = (1.0 - blend_w) * float(obs_lvl) + blend_w * target_flood
                    row["livello_m"] = round(float(anchored_val), 2)

            if row["livello_m"] is not None:
                if bt_pk_time is not None and pd.Timestamp(bt_pk_time) <= ref_now:
                    win_start_ds = pd.Timestamp(bt_pk_time) - pd.Timedelta(hours=1)
                else:
                    win_start_ds = ref_now - pd.Timedelta(hours=12)
                ds_past_m, ds_past_ts = _extract_recent_station_peak(
                    hydro_levels_df,
                    st_name,
                    win_start_ds,
                    ref_now,
                )
                if ds_past_m is not None and ds_past_m > float(row["livello_m"]) + 0.02:
                    row["livello_m"] = ds_past_m
                    row["orario"] = ds_past_ts
                    row["stato"] = "Picco già osservato"
                    row["stazioni_guida"] = "Osservato reale"
                elif any_past_dominated:
                    row_t = row.get("orario")
                    is_passed_and_falling = (
                        row_t is not None
                        and pd.notna(row_t)
                        and pd.Timestamp(row_t) < ref_now - pd.Timedelta(minutes=45)
                        and ds_past_m is not None
                        and obs_lvl is not None
                        and float(obs_lvl) < ds_past_m - 0.05
                    )
                    if is_passed_and_falling:
                        row["livello_m"] = ds_past_m
                        row["orario"] = ds_past_ts
                        row["stato"] = "Picco già osservato"
                        row["stazioni_guida"] = "Osservato reale"
                    else:
                        row["stato"] = "Onda in transito (da picco monte)"

        full_curve_s = build_all_station_curves(
            anchored_curve_s,
            ds_table_s,
            prop_model,
            driver_station=driver_stations[0] if driver_stations else "Borgo Tossignano",
            t0_anchor=t0_s,
        )

        return {
            "unified_rainfall": unified_s,
            "upstream_curve": full_curve_s,
            "upstream_peaks": peaks_s,
            "downstream_table": ds_table_s,
        }

    by_model_propagation: Dict[str, dict] = {}
    for m_name, m_df in models_areal.items():
        by_model_propagation[m_name] = _run_scenario(m_df)

    ens_scenario = by_model_propagation["ensemble_mean"]

    return {
        "status": "ok",
        "soil_saturation_pct": soil_saturation_pct,
        "model_files": [str(p) for p in resolved_paths.values()],
        "rain_observed_source": rain_observed_source,
        "observed_areal": obs_areal,
        "observed_stations": obs_stations_df,
        "observed_hours": int(len(obs_areal)),
        "observed_last_utc": obs_areal.index.max() if not obs_areal.empty else None,
        "observed_error": observed_error,
        "hydro_levels_df": hydro_levels_df,
        "hydro_latest": hydro_latest,
        "hydro_recent_peaks": hydro_recent_peaks,
        "models_areal": models_areal,
        "unified_rainfall": ens_scenario["unified_rainfall"],
        "upstream_curve": ens_scenario["upstream_curve"],
        "upstream_peaks": ens_scenario["upstream_peaks"],
        "downstream_table": ens_scenario["downstream_table"],
        "by_model_propagation": by_model_propagation,
    }
