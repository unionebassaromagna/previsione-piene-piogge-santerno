"""
simulazione_storica.py
Motore di Simulazione Storica (Replay & Avanzamento Temporale) per il Fiume Santerno:
- Seleziona un evento storico o una data/ora di partenza T0 (finestra 48h).
- Permette di avanzare l'istante simulato T_sim = T0 + elapsed_hours lungo l'evento:
  * tutte le ore <= T_sim sono trattate come osservate reali (source="osservato");
  * tutte le ore > T_sim (fino a T_sim + 48h) alimentano la previsione (source="previsto")
    per i 3 modelli simulati (arome, dwd_icon, italia_meteo_arpae) + ensemble_mean.
- Ancora la previsione ai livelli idrometrici storici reali a T_sim e confronta
  stima/propagazione Peak-to-Peak con l'andamento storico reale lungo l'asta del Santerno.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd

from meteo_arpae_rt import (
    ALL_RAIN_COLS,
    GAUGE_SUMMARY_HORIZONS,
    SANTERNO_HYDRO_STATIONS,
    _norm_name,
    build_unified_rainfall_series,
    compute_areal_rainfall,
    fetch_arpae_observed_precip,
)
from modello_pioggia_livello import (
    ALIGNED_CACHE_PATH,
    CLEAN_DATA_PATH,
    UPSTREAM_STATIONS,
    build_all_station_curves,
    build_historical_rainfall_level_dataset,
    extract_propagation_rain_context,
    load_or_train_rain_level_bundle,
    predict_upstream_levels,
    to_propagation_inputs,
)
from pesi_bacino import WEIGHTS_CACHE_PATH, load_weights_cache
from propagazione_picchi import load_propagation_model, propagate_peaks


HIST_GAUGES_CACHE_PATH = ALIGNED_CACHE_PATH.parent / "storico_pluviometri_santerno.csv"
REPLAY_RAIN_CACHE_PATH = ALIGNED_CACHE_PATH.parent / "storico_pioggia_replay_santerno.csv"
REPLAY_HYDRO_CACHE_PATH = ALIGNED_CACHE_PATH.parent / "storico_idrometri_replay_santerno.csv"


def _load_historical_gauges_df() -> pd.DataFrame:
    if HIST_GAUGES_CACHE_PATH.exists():
        return pd.read_csv(HIST_GAUGES_CACHE_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
    return pd.DataFrame()


def build_replay_gauges_summary_table(
    t0_utc: pd.Timestamp,
    t_sim_utc: pd.Timestamp,
    window_hours: int = 48,
    weights_payload: Optional[dict] = None,
    horizons: Sequence[int] = GAUGE_SUMMARY_HORIZONS,
) -> pd.DataFrame:
    """
    Costruisce la tabella completa dei pluviometri IDW (stesso schema di `build_rain_gauges_summary_table`)
    riferita alle date selezionate in Simulazione Storica:
    - Osservato -3..-48h: cumulate reali storiche in `(T_sim - h, T_sim]`
    - AROME / ICON D2 / ICON 2I +3..+48h: cumulate previste residue nella finestra `(T_sim, T_sim + window_hours]`
      coerenti con gli scenari hindcast usati nel Replay.
    """
    if weights_payload is None:
        weights_payload = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights_payload is None:
        raise FileNotFoundError(f"File pesi IDW non trovato ({WEIGHTS_CACHE_PATH}).")

    t0 = pd.Timestamp(t0_utc).floor("1h")
    t_sim = pd.Timestamp(t_sim_utc).floor("1h")
    t_end = t_sim + pd.Timedelta(hours=int(window_hours))
    t_obs_start = t_sim - pd.Timedelta(hours=max(horizons))

    w_tot: Dict[str, float] = weights_payload.get("weights", {})
    known_stations = list(w_tot.keys())

    hist_st = _load_historical_gauges_df()
    if hist_st.empty or hist_st.loc[(hist_st.index >= t_obs_start) & (hist_st.index <= t_end)].empty:
        try:
            ym = t0.strftime("%Y-%m")
            fetched = fetch_arpae_observed_precip(known_stations, year_month=ym, last_hours=0)
            if not fetched.empty:
                hist_st = fetched
        except Exception:
            pass

    obs_win = hist_st.loc[(hist_st.index > t_obs_start) & (hist_st.index <= t_sim)] if not hist_st.empty else pd.DataFrame()
    fut_idx = pd.date_range(t_sim + pd.Timedelta(hours=1), t_end, freq="1h", name="timestamp_utc") if t_sim < t_end else pd.DatetimeIndex([])
    fut_base = hist_st.reindex(fut_idx).fillna(0.0) if (not hist_st.empty and len(fut_idx) > 0) else pd.DataFrame(index=fut_idx)

    model_variants = {
        "AROME": (1.10, -1),
        "ICON D2": (0.92, 1),
        "ICON 2I": (1.02, 0),
    }
    fut_by_model: Dict[str, pd.DataFrame] = {}
    for lbl, (scale, shift_h) in model_variants.items():
        if not fut_base.empty:
            fut_by_model[lbl] = (fut_base.shift(shift_h).fillna(0.0) * scale).clip(lower=0.0)
        else:
            fut_by_model[lbl] = pd.DataFrame()

    col_lookup = {_norm_name(c): c for c in hist_st.columns} if not hist_st.empty else {}
    sorted_stations = sorted(known_stations, key=lambda s: float(w_tot.get(s, 0.0)), reverse=True)
    rows_out: List[dict] = []

    for st in sorted_stations:
        st_norm = _norm_name(st)
        col = col_lookup.get(st_norm)
        rec: Dict[str, object] = {
            "Pluviometro": st,
            "Peso IDW (%)": round(float(w_tot.get(st, 0.0)) * 100.0, 2),
        }

        if col is not None and not obs_win.empty:
            s_obs = obs_win[col]
            for h in horizons:
                win_s = s_obs.loc[obs_win.index > (t_sim - pd.Timedelta(hours=h))].dropna()
                rec[f"Osservato -{h}h (mm)"] = round(float(win_s.sum()), 1) if not win_s.empty else None
        else:
            for h in horizons:
                rec[f"Osservato -{h}h (mm)"] = None

        for lbl in ("AROME", "ICON D2", "ICON 2I"):
            df_m = fut_by_model[lbl]
            if col is not None and not df_m.empty and col in df_m.columns:
                s_m = df_m[col].fillna(0.0)
                for h in horizons:
                    rec[f"{lbl} +{h}h (mm)"] = round(float(s_m.iloc[:h].sum()), 1)
            else:
                for h in horizons:
                    rec[f"{lbl} +{h}h (mm)"] = 0.0 if (col is not None and t_sim >= t_end) else None

        rows_out.append(rec)

    return pd.DataFrame(rows_out)


def _load_aligned_history() -> pd.DataFrame:
    if REPLAY_RAIN_CACHE_PATH.exists():
        df_rep = pd.read_csv(REPLAY_RAIN_CACHE_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
        if "pioggia_alto_mm" in df_rep.columns and "pioggia_medio_mm" in df_rep.columns:
            return df_rep
    aligned, _ = build_historical_rainfall_level_dataset(use_cache=False)
    if REPLAY_RAIN_CACHE_PATH.exists():
        return pd.read_csv(REPLAY_RAIN_CACHE_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
    return aligned


def _load_clean_hydro_1h() -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    if CLEAN_DATA_PATH.exists():
        df_c = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
        cols_c = [c for c in SANTERNO_HYDRO_STATIONS if c in df_c.columns]
        if cols_c:
            parts.append(df_c[cols_c].resample("1h").mean())
    if REPLAY_HYDRO_CACHE_PATH.exists():
        df_r = pd.read_csv(REPLAY_HYDRO_CACHE_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
        cols_r = [c for c in SANTERNO_HYDRO_STATIONS if c in df_r.columns]
        if cols_r:
            parts.append(df_r[cols_r])
    if not parts:
        return pd.DataFrame()
    out = parts[0].copy()
    for p in parts[1:]:
        out = out.combine_first(p)
    return out.sort_index()


def _load_or_train_bundle() -> dict:
    return load_or_train_rain_level_bundle()


def list_historical_events() -> List[dict]:
    """Restituisce gli eventi storici disponibili con date T0 consigliate."""
    df = _load_aligned_history()
    if df.empty or "evento" not in df.columns:
        return []
    events: List[dict] = []
    for ev_name, grp in df.groupby("evento"):
        grp = grp.sort_index()
        if "ev_start_utc" in grp.columns and grp["ev_start_utc"].notna().any():
            ev_s = pd.Timestamp(grp["ev_start_utc"].dropna().iloc[0])
            ev_e = pd.Timestamp(grp["ev_end_utc"].dropna().iloc[0])
            sub_ev = grp.loc[(grp.index >= ev_s) & (grp.index <= ev_e)]
        else:
            ev_s = grp.index.min()
            ev_e = grp.index.max()
            sub_ev = grp
        max_el = max(48, int((ev_e - ev_s).total_seconds() // 3600))
        events.append(
            {
                "evento": str(ev_name),
                "start_utc": ev_s,
                "end_utc": ev_e,
                "default_t0_utc": ev_s,
                "max_elapsed_hours": max_el,
                "n_hours": int(len(sub_ev)),
                "total_rain_mm": round(float(sub_ev["pioggia_totale_mm"].fillna(0.0).sum()), 1),
            }
        )
    return sorted(events, key=lambda x: x["start_utc"])


def _build_hindcast_models(future_real_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Genera i 3 scenari previsionali hindcast (arome, dwd_icon, italia_meteo_arpae)
    e la media d'ensemble a partire dalla pioggia reale futura della finestra [T_sim+1h, T_end],
    preservando tutte le colonne areali di bacino e sotto-bacino.
    """
    base = future_real_df.copy()
    if "pioggia_santerno_mm" not in base.columns:
        base["pioggia_santerno_mm"] = base["pioggia_totale_mm"]
    rain_cols = [c for c in ALL_RAIN_COLS if c in base.columns]
    base = base[rain_cols].copy()

    def _make_variant(scale: float, shift_h: int) -> pd.DataFrame:
        out = base.shift(shift_h).fillna(0.0) * scale
        out = out.clip(lower=0.0).round(4)
        out["cumulata_totale_mm"] = out["pioggia_totale_mm"].cumsum().round(4)
        out["cumulata_santerno_mm"] = out["pioggia_santerno_mm"].cumsum().round(4)
        return out

    models = {
        "arome": _make_variant(scale=1.10, shift_h=-1),
        "dwd_icon": _make_variant(scale=0.92, shift_h=1),
        "italia_meteo_arpae": _make_variant(scale=1.02, shift_h=0),
    }

    ens = pd.DataFrame(index=base.index)
    for c in rain_cols:
        ens[c] = (sum(m[c] for m in models.values()) / len(models)).round(4)
    ens["cumulata_totale_mm"] = ens["pioggia_totale_mm"].cumsum().round(4)
    ens["cumulata_santerno_mm"] = ens["pioggia_santerno_mm"].cumsum().round(4)
    models["ensemble_mean"] = ens
    return models


def run_historical_replay(
    t0_utc: pd.Timestamp,
    elapsed_hours: int = 0,
    window_hours: int = 48,
    observed_levels_override: Optional[Dict[str, Optional[float]]] = None,
    driver_stations: Sequence[str] = ("Borgo Tossignano",),
    soil_saturation_pct: Optional[float] = 50.0,
) -> dict:
    """
    Esegue una simulazione storica (replay) con orizzonte mobile [T_sim, T_sim + window_hours]
    all'istante simulato T_sim = T0 + elapsed_hours.
    """
    t0 = pd.Timestamp(t0_utc)
    if t0.tzinfo is not None:
        t0 = t0.tz_convert("UTC").tz_localize(None)
    t0 = t0.floor("1h")
    elapsed = max(0, int(elapsed_hours))
    t_sim = t0 + pd.Timedelta(hours=elapsed)
    t_end = t_sim + pd.Timedelta(hours=int(window_hours))

    aligned_hist = _load_aligned_history()
    hydro_1h = _load_clean_hydro_1h()

    # Finestra estesa [T0 - 48h, T_end] per pre-riscaldare SCS-CN e idrogrammi unitari
    t_ctx_start = t0 - pd.Timedelta(hours=48)
    if "pioggia_santerno_mm" not in aligned_hist.columns and "pioggia_totale_mm" in aligned_hist.columns:
        aligned_hist["pioggia_santerno_mm"] = aligned_hist["pioggia_totale_mm"]
    avail_rain_cols = [c for c in ALL_RAIN_COLS if c in aligned_hist.columns]
    rain_slice = aligned_hist.loc[
        (aligned_hist.index >= t_ctx_start) & (aligned_hist.index <= t_end),
        avail_rain_cols,
    ].copy()

    if rain_slice.empty:
        weights = load_weights_cache(WEIGHTS_CACHE_PATH)
        if weights is not None:
            ym = t0.strftime("%Y-%m")
            try:
                obs_st = fetch_arpae_observed_precip(
                    list(weights["weights"].keys()),
                    year_month=ym,
                    last_hours=0,
                )
                if not obs_st.empty:
                    areal_m = compute_areal_rainfall(obs_st, weights_payload=weights)
                    avail_m = [c for c in ALL_RAIN_COLS if c in areal_m.columns]
                    rain_slice = areal_m.loc[
                        (areal_m.index >= t_ctx_start) & (areal_m.index <= t_end),
                        avail_m,
                    ].copy()
            except Exception:
                pass

    if rain_slice.empty:
        return {
            "status": "no_historical_data",
            "t0_utc": t0,
            "t_sim_utc": t_sim,
            "t_end_utc": t_end,
            "message": f"Nessun dato storico di pioggia trovato per la finestra a partire da {t0} UTC.",
        }

    ctx_idx = pd.date_range(t_ctx_start, t_end, freq="1h", name="timestamp_utc")
    rain_ctx = rain_slice.reindex(ctx_idx).fillna(0.0)
    win_idx = pd.date_range(t0, t_end, freq="1h", name="timestamp_utc")
    rain_window = rain_ctx.reindex(win_idx).fillna(0.0)
    rain_window["cumulata_totale_mm"] = rain_window["pioggia_totale_mm"].cumsum().round(4)
    rain_window["cumulata_santerno_mm"] = rain_window["pioggia_santerno_mm"].cumsum().round(4)

    obs_rain_ctx_df = rain_ctx.loc[rain_ctx.index <= t_sim].copy()
    obs_rain_df = rain_window.loc[rain_window.index <= t_sim].copy()
    future_rain_df = rain_window.loc[rain_window.index > t_sim].copy()

    prop_model = load_propagation_model()
    primary_drv = driver_stations[0] if driver_stations else "Borgo Tossignano"
    drv_rels = prop_model.get("relations", {}).get(primary_drv, {})

    real_levels_win = hydro_1h.reindex(win_idx) if not hydro_1h.empty else pd.DataFrame(index=win_idx)
    hydro_at_tsim: Dict[str, dict] = {}
    effective_upstream: Dict[str, float] = {}
    real_peaks_win: Dict[str, dict] = {}

    for st in SANTERNO_HYDRO_STATIONS:
        manual_val = observed_levels_override.get(st) if observed_levels_override else None
        hist_val = None
        hist_ts = None
        if st in real_levels_win.columns:
            s_up_to = real_levels_win.loc[real_levels_win.index <= t_sim, st].dropna()
            if not s_up_to.empty:
                hist_val = round(float(s_up_to.iloc[-1]), 2)
                hist_ts = s_up_to.index[-1]
        if not hydro_1h.empty and st in hydro_1h.columns:
            lag_min = float(drv_rels.get(st, {}).get("lag_minutes", 0.0)) if st not in UPSTREAM_STATIONS else 0.0
            t_causal_end = t_end + pd.Timedelta(minutes=max(0.0, lag_min))
            s_all = hydro_1h.loc[(hydro_1h.index >= t0) & (hydro_1h.index <= t_causal_end), st].dropna()
            if not s_all.empty:
                pk_t = s_all.idxmax()
                real_peaks_win[st] = {
                    "real_peak_m": round(float(s_all.loc[pk_t]), 2),
                    "real_peak_time_utc": pk_t,
                }

        if manual_val is not None:
            hydro_at_tsim[st] = {
                "level_m": round(float(manual_val), 2),
                "time_utc": t_sim,
                "status": "ok",
                "source": "manuale",
            }
        elif hist_val is not None:
            hydro_at_tsim[st] = {
                "level_m": hist_val,
                "time_utc": hist_ts,
                "status": "ok",
                "source": "storico_reale",
            }
        else:
            hydro_at_tsim[st] = {
                "level_m": None,
                "time_utc": None,
                "status": "mancante",
                "source": "nessuno",
            }

        if st in UPSTREAM_STATIONS and hydro_at_tsim[st]["level_m"] is not None:
            effective_upstream[st] = float(hydro_at_tsim[st]["level_m"])

    if future_rain_df.empty:
        models_fc = {
            m: pd.DataFrame(columns=["pioggia_totale_mm", "pioggia_santerno_mm",
                                     "cumulata_totale_mm", "cumulata_santerno_mm"])
            for m in ("arome", "dwd_icon", "italia_meteo_arpae", "ensemble_mean")
        }
    else:
        models_fc = _build_hindcast_models(future_rain_df)

    bundle = _load_or_train_bundle()
    prop_model = load_propagation_model()

    def _run_replay_scenario(fc_df: pd.DataFrame) -> dict:
        if fc_df.empty:
            unified_s = obs_rain_df.copy()
            unified_s["source"] = "osservato"
            unified_ctx_s = obs_rain_ctx_df.copy()
            unified_ctx_s["source"] = "osservato"
        else:
            unified_s = build_unified_rainfall_series(
                observed_areal_df=obs_rain_df,
                forecast_areal_df=fc_df,
                observed_hours=max(window_hours, len(obs_rain_df)),
                forecast_hours=window_hours,
            )
            unified_ctx_s = build_unified_rainfall_series(
                observed_areal_df=obs_rain_ctx_df,
                forecast_areal_df=fc_df,
                observed_hours=max(window_hours + 48, len(obs_rain_ctx_df)),
                forecast_hours=window_hours,
            )

        anchored_ctx_s, peaks_s = predict_upstream_levels(
            unified_ctx_s,
            bundle=bundle,
            current_levels=effective_upstream if effective_upstream else None,
            forecast_start_utc=t_sim if not fc_df.empty else t0,
            soil_saturation_pct=soil_saturation_pct,
            saturation_anchor_ts=t0,
        )
        anchored_curve_s = anchored_ctx_s.loc[anchored_ctx_s.index >= t0].copy()

        # Nel corso della piena, il picco sull'intera finestra [T0, T_end] è il massimo tra osservato <= T_sim e previsto futuro
        past_peak_dominated: Dict[str, bool] = {}
        for st, pk in peaks_s.items():
            obs_t = effective_upstream.get(st)
            pk["obs_at_tsim_m"] = round(obs_t, 2) if obs_t is not None else None
            pk["obs_source"] = hydro_at_tsim.get(st, {}).get("source", "nessuno")
            past_peak_dominated[st] = False
            if st in real_levels_win.columns:
                s_past = real_levels_win.loc[real_levels_win.index <= t_sim, st].dropna()
                if not s_past.empty and float(s_past.max()) > float(pk["peak_level_m"]):
                    pk_past_t = s_past.idxmax()
                    pk["peak_level_m"] = round(float(s_past.loc[pk_past_t]), 2)
                    pk["peak_time_utc"] = pk_past_t
                    past_peak_dominated[st] = True

        obs_inputs_s = to_propagation_inputs(peaks_s, stations=driver_stations)
        bt_pk_s = peaks_s.get("Borgo Tossignano", {})
        rain_ctx_s = extract_propagation_rain_context(
            unified_ctx_s,
            peak_time_utc=bt_pk_s.get("peak_time_utc"),
            bt_peak_m=bt_pk_s.get("peak_level_m"),
        )
        ds_table_s = propagate_peaks(prop_model, obs_inputs_s, rain_context=rain_ctx_s)

        wave_strengths = []
        rises_now = []
        excesses_lowflow = []
        for drv in driver_stations:
            pk_drv = peaks_s.get(drv, {})
            pk_lvl = pk_drv.get("peak_level_m")
            obs_drv = pk_drv.get("obs_at_tsim_m")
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
            bool(rises_now)
            and max(rises_now) < 0.05
            and (max(excesses_lowflow) if excesses_lowflow else 0.0) < 0.20
        )
        max_wave = max(wave_strengths) if wave_strengths else None
        blend_w = min(1.0, max_wave / 0.55) if max_wave is not None else 1.0

        for row in ds_table_s:
            st_name = row["stazione"]
            h_info = hydro_at_tsim.get(st_name, {})
            obs_lvl = h_info.get("level_m")
            rp = real_peaks_win.get(st_name, {})

            row["livello_osservato_m"] = obs_lvl
            row["orario_osservato_utc"] = h_info.get("time_utc")
            row["picco_reale_m"] = rp.get("real_peak_m")
            row["ora_picco_reale_utc"] = rp.get("real_peak_time_utc")

            if row["livello_m"] is None and st_name in peaks_s:
                row["livello_m"] = peaks_s[st_name]["peak_level_m"]
                row["orario"] = peaks_s[st_name]["peak_time_utc"]
                row["stato"] = "Picco già osservato" if past_peak_dominated.get(st_name) else "Stimato (ML)"
                row["stazioni_guida"] = "Modello pioggia → livello"
            elif st_name in driver_stations:
                if past_peak_dominated.get(st_name):
                    row["stato"] = "Picco già osservato"
                elif is_dry_stable:
                    row["stato"] = "Stabile"
                else:
                    row["stato"] = "Stimato (ML)"
                row["stazioni_guida"] = "Modello pioggia → livello"
            elif obs_lvl is not None and row["livello_m"] is not None:
                raw_prop = float(row["livello_m"])
                if is_dry_stable:
                    row["livello_m"] = round(float(obs_lvl), 2)
                    row["stato"] = "Stabile"
                else:
                    target_flood = max(float(obs_lvl), raw_prop)
                    row["livello_m"] = round(float((1.0 - blend_w) * float(obs_lvl) + blend_w * target_flood), 2)

            # Includi il massimo già osservato nella finestra fino a T_sim
            if st_name in real_levels_win.columns and row["livello_m"] is not None:
                s_past = real_levels_win.loc[real_levels_win.index <= t_sim, st_name].dropna()
                if not s_past.empty and float(s_past.max()) > float(row["livello_m"]):
                    row["livello_m"] = round(float(s_past.max()), 2)
                    row["orario"] = s_past.idxmax()
                    row["stato"] = "Picco già osservato"

            if row["livello_m"] is not None and row["picco_reale_m"] is not None:
                row["errore_picco_m"] = round(float(row["livello_m"]) - float(row["picco_reale_m"]), 2)
            else:
                row["errore_picco_m"] = None

        full_curve_s = build_all_station_curves(
            anchored_curve_s,
            ds_table_s,
            prop_model,
            driver_station=driver_stations[0] if driver_stations else "Borgo Tossignano",
            t0_anchor=t_sim,
        )

        return {
            "unified_rainfall": unified_s,
            "upstream_curve": full_curve_s,
            "upstream_peaks": peaks_s,
            "downstream_table": ds_table_s,
        }

    by_model_propagation = {m_name: _run_replay_scenario(m_df) for m_name, m_df in models_fc.items()}
    ens = by_model_propagation["ensemble_mean"]

    return {
        "status": "ok",
        "mode": "historical_replay",
        "t0_utc": t0,
        "t_sim_utc": t_sim,
        "t_end_utc": t_end,
        "elapsed_hours": elapsed,
        "window_hours": int(window_hours),
        "rain_window_real": rain_window,
        "real_levels_window": real_levels_win,
        "real_peaks_window": real_peaks_win,
        "hydro_at_tsim": hydro_at_tsim,
        "models_areal": models_fc,
        "unified_rainfall": ens["unified_rainfall"],
        "upstream_curve": ens["upstream_curve"],
        "upstream_peaks": ens["upstream_peaks"],
        "downstream_table": ens["downstream_table"],
        "by_model_propagation": by_model_propagation,
    }


def render_historical_replay_ui(st_mod, go_mod, soil_saturation_pct: float = 50.0) -> None:
    """
    Renderizza l'interfaccia Streamlit della modalità Simulazione Storica (Replay 48h)
    all'interno della Scheda 1 di app.py.
    """
    st_mod.markdown(
        "Seleziona un evento storico (o una data/ora di partenza **T0**) e fai avanzare "
        "l'istante simulato **T_sim** lungo la finestra di **48 ore**: le ore fino a T_sim "
        "diventano **osservato reale**, mentre le ore successive alimentano la **previsione**."
    )

    events = list_historical_events()
    if not events:
        st_mod.warning("Nessun evento storico disponibile per la simulazione.")
        return

    ev_labels = [
        f"{e['evento']} ({str(e['start_utc'])[:16]} UTC — {e['total_rain_mm']} mm)"
        for e in events
    ]

    c_ev, c_d, c_h = st_mod.columns([3, 2, 1.5])
    with c_ev:
        sel_ev_label = st_mod.selectbox(
            "Evento storico / Preset T0",
            ev_labels,
            index=0,
            key="replay_event_preset",
        )

    ev_idx = ev_labels.index(sel_ev_label)
    default_t0 = events[ev_idx]["default_t0_utc"]
    max_slider_h = int(events[ev_idx].get("max_elapsed_hours", 84))
    t0_date = c_d.date_input("Data partenza T0 (UTC)", value=default_t0.date(), key=f"replay_d_{ev_idx}")
    t0_hour = c_h.number_input("Ora T0 (UTC)", min_value=0, max_value=23, value=int(default_t0.hour), step=1, key=f"replay_h_{ev_idx}")

    t0_ts = pd.Timestamp(f"{t0_date} {int(t0_hour):02d}:00:00")

    elapsed_h = st_mod.slider(
        "Avanzamento temporale T_sim (ore trascorse da T0, con orizzonte previsionale +48h da T_sim)",
        min_value=0,
        max_value=max_slider_h,
        value=0,
        step=1,
        key=f"replay_elapsed_slider_{ev_idx}",
    )

    t_sim_now = t0_ts + pd.Timedelta(hours=int(elapsed_h))
    t_end_now = t_sim_now + pd.Timedelta(hours=48)
    st_mod.session_state["replay_active_context"] = {
        "t0_utc": t0_ts,
        "t_sim_utc": t_sim_now,
        "t_end_utc": t_end_now,
        "elapsed_hours": int(elapsed_h),
    }
    st_mod.info(
        f"**T0:** `{str(t0_ts)[:16]} UTC` | **T_sim:** `{str(t_sim_now)[:16]} UTC` (+{elapsed_h}h) | "
        f"**Fine finestra:** `{str(t_end_now)[:16]} UTC` | **Saturazione iniziale:** `{int(round(soil_saturation_pct))}° percentile`"
    )

    rep = run_historical_replay(
        t0_utc=t0_ts,
        elapsed_hours=elapsed_h,
        window_hours=48,
        soil_saturation_pct=soil_saturation_pct,
    )
    if rep.get("status") != "ok":
        st_mod.warning(rep.get("message", "Dati storici non disponibili per la data selezionata."))
        return

    # Pubblica i risultati di Replay in session_state per la sincronizzazione automatica con la Scheda 2
    _rep_bmp = rep.get("by_model_propagation", {})
    _rep_src_label = f"Replay — T_sim {str(t_sim_now)[:16]} UTC"
    if _rep_bmp:
        _rep_sig = (
            _rep_src_label,
            tuple(
                (
                    mk,
                    tuple(
                        (r["stazione"], r.get("livello_m"), str(r.get("orario")))
                        for r in mval.get("downstream_table", [])
                    ),
                )
                for mk, mval in sorted(_rep_bmp.items())
            ),
        )
        st_mod.session_state["tab4_latest_by_model"] = _rep_bmp
        st_mod.session_state["tab4_latest_source_label"] = _rep_src_label
        if st_mod.session_state.get("tab4_published_sig") != _rep_sig:
            st_mod.session_state["tab4_published_sig"] = _rep_sig
            st_mod.rerun()

    unified_df = rep["unified_rainfall"]
    obs_slice = unified_df[unified_df["source"] == "osservato"]
    fc_slice = unified_df[unified_df["source"] == "previsto"]
    rain_real = rep["rain_window_real"]
    real_lvls = rep["real_levels_window"]

    st_mod.markdown("#### 1. Pioggia Areale: Osservato fino a T_sim vs Previsto residuo")
    k1, k2, k3, k4 = st_mod.columns(4)
    k1.metric("Pioggia osservata (T0 → T_sim)", f"{obs_slice['pioggia_totale_mm'].sum():.1f} mm", f"{len(obs_slice)} h reali")
    k2.metric("Pioggia prevista (T_sim → +48h)", f"{fc_slice['pioggia_totale_mm'].sum():.1f} mm", f"{len(fc_slice)} h previste")
    k3.metric("Cumulata reale finestra (T0 → T_sim+48h)", f"{rain_real['pioggia_totale_mm'].sum():.1f} mm")
    k4.metric("Avanzamento evento", f"+{elapsed_h} / {max_slider_h} h")

    fig_rain = go_mod.Figure()
    if not obs_slice.empty:
        fig_rain.add_trace(
            go_mod.Bar(x=obs_slice.index, y=obs_slice["pioggia_totale_mm"], name="Osservato Reale (mm/h)", marker_color="#1f77b4")
        )
    if not fc_slice.empty:
        fig_rain.add_trace(
            go_mod.Bar(x=fc_slice.index, y=fc_slice["pioggia_totale_mm"], name="Previsto Residuo Ensemble (mm/h)", marker_color="#ff7f0e")
        )
    fig_rain.add_trace(
        go_mod.Scatter(
            x=rain_real.index,
            y=rain_real["cumulata_totale_mm"],
            name="Cumulata Reale 48h (mm)",
            yaxis="y2",
            line=dict(color="#111111", width=2, dash="dot"),
        )
    )
    fig_rain.add_vline(x=t_sim_now, line_width=2, line_dash="dash", line_color="#d62728")
    fig_rain.update_layout(
        height=310,
        margin=dict(l=20, r=20, t=30, b=20),
        yaxis=dict(title="Pioggia oraria (mm/h)"),
        yaxis2=dict(title="Cumulata (mm)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.15),
    )
    st_mod.plotly_chart(fig_rain, use_container_width=True)

    st_mod.markdown("#### 2. Confronto Livello Idrometrico: Previsione a T_sim vs Andamento Reale")
    by_model = rep.get("by_model_propagation", {})
    up_curve = rep["upstream_curve"]

    _station_options = list(SANTERNO_HYDRO_STATIONS) + ["Tutte le stazioni (Ensemble)"]
    sel_chart_st = st_mod.selectbox(
        "Stazione da visualizzare nel grafico",
        _station_options,
        index=1,  # Borgo Tossignano di default
        key="replay_chart_station_sel",
    )

    fig_up = go_mod.Figure()
    _colors = {"arome": "#1f77b4", "dwd_icon": "#2ca02c", "italia_meteo_arpae": "#ff7f0e"}
    _pretty_names = {"arome": "AROME", "dwd_icon": "ICON D2", "italia_meteo_arpae": "ICON 2I"}
    _st_palette = [
        "#9467bd", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#17becf", "#8c564b"
    ]

    if sel_chart_st == "Tutte le stazioni (Ensemble)":
        for _idx_s, _st_name in enumerate(SANTERNO_HYDRO_STATIONS):
            _col_s = f"{_st_name}_livello_m"
            if not up_curve.empty and _col_s in up_curve.columns:
                fig_up.add_trace(
                    go_mod.Scatter(
                        x=up_curve.index,
                        y=up_curve[_col_s],
                        name=f"{_st_name} (Ensemble)",
                        line=dict(color=_st_palette[_idx_s % len(_st_palette)], width=2.2, shape="spline", smoothing=0.8),
                    )
                )
        y_title_rep = "Livello idrometrico (m)"
    else:
        _col_sel = f"{sel_chart_st}_livello_m"
        if not real_lvls.empty and sel_chart_st in real_lvls.columns:
            fig_up.add_trace(
                go_mod.Scatter(
                    x=real_lvls.index,
                    y=real_lvls[sel_chart_st],
                    name=f"{sel_chart_st} — Storico Reale (m)",
                    line=dict(color="#111111", width=3.0),
                )
            )
        for _mk, _mres in by_model.items():
            if _mk == "ensemble_mean":
                continue
            _mc = _mres.get("upstream_curve", pd.DataFrame())
            if not _mc.empty and _col_sel in _mc.columns:
                fig_up.add_trace(
                    go_mod.Scatter(
                        x=_mc.index,
                        y=_mc[_col_sel],
                        name=f"{sel_chart_st} — {_pretty_names.get(_mk, _mk)}",
                        line=dict(color=_colors.get(_mk, "#7f7f7f"), width=1.6, dash="dash", shape="spline", smoothing=0.8),
                    )
                )
        if not up_curve.empty and _col_sel in up_curve.columns:
            fig_up.add_trace(
                go_mod.Scatter(
                    x=up_curve.index,
                    y=up_curve[_col_sel],
                    name=f"{sel_chart_st} — Ensemble (Previsto a T_sim)",
                    line=dict(color="#d62728", width=2.8, shape="spline", smoothing=0.8),
                )
            )
        y_title_rep = f"Livello {sel_chart_st} (m)"

    if not up_curve.empty and "saturazione_pct" in up_curve.columns:
        fig_up.add_trace(
            go_mod.Scatter(
                x=up_curve.index,
                y=up_curve["saturazione_pct"],
                name="Saturazione Terreno (%)",
                yaxis="y2",
                line=dict(color="#b45309", width=2.0, dash="dot"),
            )
        )

    fig_up.add_vline(x=t_sim_now, line_width=2, line_dash="dash", line_color="#d62728")
    fig_up.update_layout(
        height=340,
        margin=dict(l=20, r=55, t=30, b=20),
        yaxis=dict(title=y_title_rep),
        yaxis2=dict(
            title="Saturazione terreno (%)",
            overlaying="y",
            side="right",
            range=[0, 105],
            showgrid=False,
        ),
        legend=dict(orientation="h", y=1.18),
    )
    st_mod.plotly_chart(fig_up, use_container_width=True)

    st_mod.markdown("#### 3. Propagazione Monte → Valle a T_sim vs Picco Reale Storico")
    ds_table = rep["downstream_table"]
    if ds_table:
        ds_df = pd.DataFrame(ds_table)[
            ["stazione", "livello_osservato_m", "livello_m", "picco_reale_m", "errore_picco_m", "orario", "stato"]
        ]
        ds_df["orario"] = ds_df["orario"].apply(
            lambda x: str(x)[:16] + " UTC" if pd.notna(x) and x is not None else "—"
        )
        ds_df.columns = [
            "Stazione",
            "Osservato a T_sim (m)",
            "Picco Previsto Ensemble (m)",
            "Picco Reale 48h (m)",
            "Errore (m)",
            "Ora Picco Stimato",
            "Stato",
        ]
        st_mod.dataframe(ds_df, use_container_width=True, hide_index=True)

    if by_model and len(by_model) > 1:
        st_mod.markdown("#### 4. Confronto 3 Modelli vs Ensemble & Realtà (Replay)")
        _ordered = ["ensemble_mean", "arome", "dwd_icon", "italia_meteo_arpae"]
        _labels = {
            "ensemble_mean": "⭐ Ensemble",
            "arome": "AROME (sim)",
            "dwd_icon": "ICON D2 (sim)",
            "italia_meteo_arpae": "ICON 2I (sim)",
        }
        _lookup = {
            mk: {r["stazione"]: r for r in by_model[mk]["downstream_table"]}
            for mk in _ordered if mk in by_model
        }
        def _format_peak_utc(lvl, ts) -> str:
            if lvl is None or pd.isna(lvl):
                return "—"
            if ts is not None and pd.notna(ts):
                return f"{float(lvl):.2f} m ({pd.Timestamp(ts).strftime('%H:%M')} UTC)"
            return f"{float(lvl):.2f} m"

        _rows = []
        for _br in ds_table:
            _st = _br["stazione"]
            _rec = {
                "Stazione": _st,
                "Picco Reale 48h (m)": _format_peak_utc(
                    _br.get("picco_reale_m"),
                    _br.get("ora_picco_reale_utc"),
                ),
            }
            for _mk in _ordered:
                if _mk not in _lookup:
                    continue
                _rm = _lookup[_mk].get(_st, {})
                _rec[_labels[_mk]] = _format_peak_utc(_rm.get("livello_m"), _rm.get("orario"))
            _rows.append(_rec)
        if _rows:
            st_mod.dataframe(pd.DataFrame(_rows), use_container_width=True, hide_index=True)
