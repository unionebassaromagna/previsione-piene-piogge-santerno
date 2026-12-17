"""
propagazione_picchi.py
Motore di analisi storica Peak-to-Peak e propagazione sequenziale dei picchi di piena
da monte a valle lungo il bacino del Fiume Santerno (riscritto da zero secondo
l'architettura e i criteri di valutazione parametri di Previsione Senio Pioggia).

Catena idrografica da monte a valle:
1. Firenzuola Idro (Monte)
2. Borgo Tossignano (Alto-Medio Santerno)
3. Codrignano (Pedecollinare)
4. Imola (Alta Pianura)
5. Mordano (Media Pianura)
6. S.Agata (Bassa Pianura)
7. S.Bernardino (Valle)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.signal import find_peaks
from sklearn.isotonic import IsotonicRegression

from analisi_dati import (
    BASE_DIR,
    compute_cross_correlation_lag,
    discover_arpae_csv_files,
    get_csv_signature,
    load_all_events,
)

PROPAGATION_CACHE_PATH = BASE_DIR / "propagazione_picchi.json"
REPLAY_HYDRO_CSV_PATH = BASE_DIR / "storico_idrometri_replay_santerno.csv"
REPLAY_RAIN_CSV_PATH = BASE_DIR / "storico_pioggia_replay_santerno.csv"
PROPAGATION_SCHEMA_VERSION = 7

# Ordine idrografico ufficiale da monte a valle (Fiume Santerno)
BASIN_STATIONS_META: List[Tuple[str, str, str]] = [
    ("Firenzuola Idro", "Monte", "Fiume Santerno"),
    ("Borgo Tossignano", "Alto-Medio Santerno", "Fiume Santerno"),
    ("Codrignano", "Pedecollinare", "Fiume Santerno"),
    ("Imola", "Alta Pianura", "Fiume Santerno"),
    ("Mordano", "Media Pianura", "Fiume Santerno"),
    ("S.Agata", "Bassa Pianura", "Fiume Santerno"),
    ("S.Bernardino", "Valle", "Fiume Santerno"),
]

ORDERED_STATIONS: List[str] = [m[0] for m in BASIN_STATIONS_META]
STATION_SECTOR: Dict[str, str] = {m[0]: m[1] for m in BASIN_STATIONS_META}
STATION_BRANCH: Dict[str, str] = {m[0]: m[2] for m in BASIN_STATIONS_META}
STATION_RANK: Dict[str, int] = {m[0]: i for i, m in enumerate(BASIN_STATIONS_META)}

# Offset di zero idrometrico per statistiche di rapporto (magre fino a valori leggermente negativi)
STATION_ZERO_OFFSET: Dict[str, float] = {
    "Borgo Tossignano": 0.5,
    "Codrignano": 0.3,
}

# Grafo idrografico causale (stazione -> tutte le stazioni fisicamente a valle)
DOWNSTREAM_MAP: Dict[str, List[str]] = {
    st: ORDERED_STATIONS[i + 1 :] for i, st in enumerate(ORDERED_STATIONS)
}

# Finestre causali di ricerca del picco rispetto al colmo di riferimento a Mordano (ore: [min_offset, max_offset])
CAUSAL_WINDOW_REL_MORDANO_H: Dict[str, Tuple[float, float]] = {
    "Firenzuola Idro": (-9.5, -3.0),
    "Borgo Tossignano": (-7.0, -2.5),
    "Codrignano": (-6.5, -2.25),
    "Imola": (-5.0, -1.25),
    "Mordano": (-0.5, 0.5),
    "S.Agata": (0.5, 3.5),
    "S.Bernardino": (1.0, 6.0),
}


def _is_truncated_by_outage(series: pd.Series, peak_ts: pd.Timestamp) -> bool:
    """Rileva se un picco locale è in realtà l'ultimo valore prima di un blackout sensore."""
    if peak_ts not in series.index:
        return True
    after = series.loc[peak_ts + pd.Timedelta(minutes=15) : peak_ts + pd.Timedelta(hours=2)]
    if len(after) >= 4 and after.isna().mean() >= 0.75:
        return True
    return False


def extract_matched_waves(events_dfs: Dict[str, pd.DataFrame]) -> List[dict]:
    """
    Estrae tutte le onde di piena reali (inclusi doppi colmi significativi) dai file storici,
    ancorandole ai colmi di Mordano (prominenza >= 1,0 m oppure onde secondarie in piena >= 9,5 m,
    escludendo increspature di magra non rappresentative della celerità d'onda di piena)
    e associando in finestre causali il picco corrispondente di ogni stazione.
    """
    waves: List[dict] = []
    anchor_station = "Mordano"

    for ev_name, df in events_dfs.items():
        if anchor_station not in df.columns or df[anchor_station].dropna().empty:
            continue

        s_anchor = df[anchor_station].interpolate(limit=4)
        vals = s_anchor.to_numpy(dtype=float)
        clean_vals = np.nan_to_num(vals, nan=-99.0)

        pks_main, _ = find_peaks(clean_vals, distance=24, prominence=1.0)
        pks_high, _ = find_peaks(clean_vals, distance=24, prominence=0.35, height=9.5)
        gmax_idx = int(np.nanargmax(vals))
        peak_indices = sorted(set(pks_main.tolist() + pks_high.tolist() + [gmax_idx]))

        filtered_indices: List[int] = []
        for idx in peak_indices:
            if all(abs(idx - prev) >= 20 for prev in filtered_indices):
                filtered_indices.append(idx)
            else:
                last = filtered_indices[-1]
                if vals[idx] > vals[last]:
                    filtered_indices[-1] = idx

        n_waves_ev = len(filtered_indices)
        for w_i, anc_idx in enumerate(filtered_indices, start=1):
            t_anc = df.index[anc_idx]
            wave_label = ev_name if n_waves_ev == 1 else f"{ev_name} (Onda {w_i})"
            is_main = anc_idx == gmax_idx

            wave_peaks: Dict[str, dict] = {}
            for st in ORDERED_STATIONS:
                if st not in df.columns:
                    continue
                s_st = df[st]
                w_min_h, w_max_h = CAUSAL_WINDOW_REL_MORDANO_H[st]
                t_start = t_anc + pd.Timedelta(hours=w_min_h)
                t_end = t_anc + pd.Timedelta(hours=w_max_h)
                sub = s_st.loc[t_start:t_end].dropna()
                if len(sub) < 4:
                    continue
                pk_ts = sub.idxmax()
                pk_val = float(sub.max())
                truncated = _is_truncated_by_outage(s_st, pk_ts)
                wave_peaks[st] = {
                    "level_m": round(pk_val, 2),
                    "time_utc": pk_ts.strftime("%Y-%m-%d %H:%M"),
                    "truncated": bool(truncated),
                }

            waves.append(
                {
                    "evento": ev_name,
                    "onda": wave_label,
                    "principale": bool(is_main),
                    "peaks": wave_peaks,
                }
            )

    return waves


def _load_replay_hydro_csv(base_dir: Path) -> pd.DataFrame:
    csv_p = base_dir / REPLAY_HYDRO_CSV_PATH.name
    if not csv_p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_p, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
    except Exception:
        return pd.DataFrame()


def _fit_monotone_stage_curve(
    u: str,
    d: str,
    lag_h: float,
    events_dfs: Dict[str, pd.DataFrame],
    rep_hydro_df: pd.DataFrame,
    xs_pk: List[float],
    ys_pk: List[float],
) -> Optional[Tuple[List[float], List[float], float, float, float]]:
    """
    Costruisce una curva di corrispondenza idrometrica monotona (IsotonicRegression)
    da magra -> Soglia 1 -> Soglia 2 -> Soglia 3 -> colmo estremo combinando:
    - i campioni di rampa di salita / colmo e magra iniziale pre-evento delle serie storiche
      sfasate di `lag_h` (escludendo le code di esaurimento post-piena in cui la pianura
      drena lentamente mentre il monte è già rientrato in magra, evitando isteresi artificiali)
    - i colmi Peak-to-Peak abbinati con peso maggiorato (ancoraggio preciso sui picchi).
    """
    lag_steps_15 = max(1, int(round(lag_h * 4.0)))
    xs_ts: List[float] = []
    ys_ts: List[float] = []
    low_anchors_x: List[float] = []
    low_anchors_y: List[float] = []

    def _collect_primary_rising_pairs(df_src: pd.DataFrame, step_lag: int, diff_steps: int) -> None:
        if u not in df_src.columns or d not in df_src.columns:
            return
        s_u_full = df_src[u].dropna()
        s_d_full = df_src[d].dropna()
        if s_u_full.empty or s_d_full.empty:
            return

        # Individua il primo colmo principale a valle (>= 85% del massimo dell'evento)
        # per escludere l'isteresi di svuotamento post-colmo e le onde secondarie sovrapposte
        d_max = float(s_d_full.max())
        d_min = float(s_d_full.min())
        crest_thresh = d_min + 0.85 * (d_max - d_min)
        high_pts = s_d_full[s_d_full >= crest_thresh]
        first_crest_ts = high_pts.index[0] if not high_pts.empty else s_d_full.idxmax()
        cutoff_ts = first_crest_ts + pd.Timedelta(hours=2)

        sub_df = df_src.loc[df_src.index <= cutoff_ts]
        if len(sub_df) < step_lag + 3:
            return

        d_init = float(sub_df[d].dropna().iloc[:3].mean()) if len(sub_df[d].dropna()) >= 3 else d_min
        u_init = float(sub_df[u].dropna().iloc[:3].mean()) if len(sub_df[u].dropna()) >= 3 else float(s_u_full.min())
        if u_init <= 0.30 and d_init <= d_min + 0.25 * max(1.0, d_max - d_min):
            low_anchors_x.append(u_init)
            low_anchors_y.append(d_init)

        u_sh = sub_df[u].shift(step_lag)
        non_receding = (sub_df[d].diff(diff_steps).fillna(0.0) >= -0.01) & (
            u_sh.diff(diff_steps).fillna(0.0) >= -0.03
        )
        if d in ("Mordano", "S.Agata", "S.Bernardino") and u in ("Firenzuola Idro", "Borgo Tossignano", "Codrignano", "Imola"):
            non_receding = non_receding & ~((u_sh < 0.45) & (sub_df[d] > 6.8))

        aligned = pd.concat([u_sh, sub_df[d]], axis=1).loc[non_receding].dropna()
        if len(aligned) >= 4:
            xs_ts.extend(aligned.iloc[:, 0].to_numpy(dtype=float).tolist())
            ys_ts.extend(aligned.iloc[:, 1].to_numpy(dtype=float).tolist())

    for df in events_dfs.values():
        _collect_primary_rising_pairs(df, lag_steps_15, diff_steps=4)

    if not rep_hydro_df.empty and u in rep_hydro_df.columns and d in rep_hydro_df.columns:
        lag_steps_1h = max(1, int(round(lag_h)))
        grp_iter = rep_hydro_df.groupby("evento") if "evento" in rep_hydro_df.columns else [("all", rep_hydro_df)]
        for _, grp in grp_iter:
            _collect_primary_rising_pairs(grp.sort_index(), lag_steps_1h, diff_steps=1)

    # Fallback sull'intera serie allineata se i campioni di sola salita sono pochi
    if len(xs_ts) < 20:
        for df in events_dfs.values():
            if u not in df.columns or d not in df.columns:
                continue
            aligned_all = pd.concat([df[u].shift(lag_steps_15), df[d]], axis=1).dropna()
            xs_ts.extend(aligned_all.iloc[:, 0].to_numpy(dtype=float).tolist())
            ys_ts.extend(aligned_all.iloc[:, 1].to_numpy(dtype=float).tolist())

    if len(xs_ts) < 15:
        return None

    x_ts = np.array(xs_ts, dtype=float)
    y_ts = np.array(ys_ts, dtype=float)
    ts_corr = (
        float(np.corrcoef(x_ts, y_ts)[0, 1])
        if (np.std(x_ts) > 1e-6 and np.std(y_ts) > 1e-6)
        else 0.80
    )
    ts_corr = max(0.0, ts_corr) if not np.isnan(ts_corr) else 0.80

    knot_x: List[float] = []
    knot_y: List[float] = []
    knot_w: List[float] = []

    # Ancoraggio esplicito dello stato di magra pre-evento reale
    if low_anchors_x and low_anchors_y:
        knot_x.append(float(np.min(low_anchors_x)))
        knot_y.append(float(np.min(low_anchors_y)))
        knot_w.append(3.0)

    qs = np.linspace(0.02, 0.96, 12)
    edges = np.unique(np.quantile(x_ts, qs))
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (x_ts >= lo) & (x_ts <= hi)
        if int(m.sum()) >= 3:
            knot_x.append(float(np.median(x_ts[m])))
            knot_y.append(float(np.quantile(y_ts[m], 0.55)))
            knot_w.append(1.0)

    # Ancoraggio ai colmi reali Peak-to-Peak
    for xp, yp in zip(xs_pk, ys_pk):
        knot_x.append(float(xp))
        knot_y.append(float(yp))
        knot_w.append(4.5)

    if len(knot_x) < 2:
        return None

    order = np.argsort(knot_x)
    kx = np.array(knot_x, dtype=float)[order]
    ky = np.array(knot_y, dtype=float)[order]
    kw = np.array(knot_w, dtype=float)[order]

    iso = IsotonicRegression(increasing=True)
    ky_iso = iso.fit_transform(kx, ky, sample_weight=kw)

    span = max(0.5, float(kx[-1] - kx[0]))
    ux: List[float] = []
    uy: List[float] = []
    for xi, yi in zip(kx, ky_iso):
        if not ux or (float(xi) - ux[-1]) > 0.03 * span:
            ux.append(float(xi))
            uy.append(float(yi))
        else:
            ux[-1] = 0.5 * (ux[-1] + float(xi))
            uy[-1] = 0.5 * (uy[-1] + float(yi))

    if len(ux) >= 2:
        k_lo = max(1, len(ux) // 3)
        slope_lo = float(np.clip((uy[k_lo] - uy[0]) / max(ux[k_lo] - ux[0], 0.1), 0.15, 3.0))
        k_hi = max(0, len(ux) - 1 - max(1, len(ux) // 3))
        slope_hi = float(np.clip((uy[-1] - uy[k_hi]) / max(ux[-1] - ux[k_hi], 0.1), 0.10, 1.8))
    else:
        slope_lo, slope_hi = 0.5, 0.5

    return (
        [round(v, 3) for v in ux],
        [round(v, 3) for v in uy],
        round(slope_lo, 4),
        round(slope_hi, 4),
        ts_corr,
    )


def _compute_additive_reach_lags_minutes(
    waves: List[dict],
    xcorr_lags: Dict[str, Dict[str, Tuple[float, float]]],
) -> Dict[Tuple[str, str], int]:
    """
    Calibra i tempi di propagazione (in minuti, arrotondati ai 5 min) per ciascuna tratta
    adiacente tramite minimi quadrati non negativi (NNLS) su tutte le mediane storiche
    Peak-to-Peak (coppie dirette e multi-tratta).
    Garantisce rigorosa additività lungo l'asta fluviale:
        lag(A -> C) == lag(A -> B) + lag(B -> C)
    """
    n_st = len(ORDERED_STATIONS)
    adj_pairs = list(zip(ORDERED_STATIONS[:-1], ORDERED_STATIONS[1:]))
    A_rows: List[np.ndarray] = []
    b_vals: List[float] = []

    for i in range(n_st):
        for j in range(i + 1, n_st):
            u, d = ORDERED_STATIONS[i], ORDERED_STATIONS[j]
            dts_m: List[float] = []
            for w in waves:
                pu = w["peaks"].get(u)
                pd_pk = w["peaks"].get(d)
                if pu is None or pd_pk is None or pu["truncated"] or pd_pk["truncated"]:
                    continue
                dt_m = (pd.Timestamp(pd_pk["time_utc"]) - pd.Timestamp(pu["time_utc"])).total_seconds() / 60.0
                if 10.0 <= dt_m <= 840.0:
                    dts_m.append(dt_m)

            if dts_m:
                target_m = float(np.median(dts_m))
                weight = 1.0 / ((j - i) ** 0.5)
            elif d in xcorr_lags.get(u, {}):
                target_m = float(xcorr_lags[u][d][0]) * 60.0
                weight = 0.4 / ((j - i) ** 0.5)
            else:
                continue

            row = np.zeros(n_st - 1, dtype=float)
            row[i:j] = 1.0
            A_rows.append(row * weight)
            b_vals.append(target_m * weight)

    if not A_rows:
        return {pair: 90 for pair in adj_pairs}

    x_opt, _ = nnls(np.vstack(A_rows), np.array(b_vals, dtype=float))
    reach_min: Dict[Tuple[str, str], int] = {}
    for k, pair in enumerate(adj_pairs):
        val_m = max(15, int(round(float(x_opt[k]) / 5.0) * 5))
        reach_min[pair] = val_m
    return reach_min


def build_propagation_model(
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    base_dir: Path = BASE_DIR,
) -> dict:
    """
    Costruisce e salva la matrice completa delle relazioni di propagazione (tempi Δt
    additivi coerenti lungo l'asta fluviale e curva idrometrica monotona da magra a piena).
    """
    discovered = discover_arpae_csv_files(base_dir)
    csv_sig = get_csv_signature(base_dir)
    if events_dfs is None:
        events_dfs, _ = load_all_events(base_dir)

    rep_hydro_df = _load_replay_hydro_csv(base_dir)
    waves = extract_matched_waves(events_dfs)

    # Cross-correlazione pooled come fallback fisico robusto
    xcorr_lags: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for u in ORDERED_STATIONS:
        xcorr_lags[u] = {}
        for d in DOWNSTREAM_MAP[u]:
            u_list, d_list = [], []
            for df in events_dfs.values():
                if u in df.columns and d in df.columns:
                    sep = pd.Series([np.nan] * 60)
                    u_list.extend([df[u].reset_index(drop=True), sep])
                    d_list.extend([df[d].reset_index(drop=True), sep])
            if u_list:
                lag_h, r_val, _ = compute_cross_correlation_lag(
                    pd.concat(u_list, ignore_index=True),
                    pd.concat(d_list, ignore_index=True),
                    max_lag_hours=14.0,
                )
                if not np.isnan(lag_h) and lag_h > 0:
                    xcorr_lags[u][d] = (float(lag_h), max(0.0, float(r_val)))

    reach_lags_min = _compute_additive_reach_lags_minutes(waves, xcorr_lags)

    relations: Dict[str, Dict[str, dict]] = {}
    for u in ORDERED_STATIONS:
        relations[u] = {}
        x_offset = STATION_ZERO_OFFSET.get(u, 0.0)
        idx_u = ORDERED_STATIONS.index(u)
        for d in DOWNSTREAM_MAP[u]:
            idx_d = ORDERED_STATIONS.index(d)
            dts_h: List[float] = []
            xs: List[float] = []
            ys: List[float] = []

            for w in waves:
                pu = w["peaks"].get(u)
                pd_pk = w["peaks"].get(d)
                if pu is None or pd_pk is None:
                    continue
                if pu["truncated"] or pd_pk["truncated"]:
                    continue
                tu = pd.Timestamp(pu["time_utc"])
                td = pd.Timestamp(pd_pk["time_utc"])
                dt_h = (td - tu).total_seconds() / 3600.0
                if 0.15 <= dt_h <= 14.0:
                    dts_h.append(dt_h)
                xs.append(float(pu["level_m"]))
                ys.append(float(pd_pk["level_m"]))

            _, xcorr_r = xcorr_lags.get(u, {}).get(d, (1.5, 0.75))

            lag_minutes = int(
                sum(
                    reach_lags_min[(ORDERED_STATIONS[k], ORDERED_STATIONS[k + 1])]
                    for k in range(idx_u, idx_d)
                )
            )
            lag_h = round(lag_minutes / 60.0, 2)
            lag_std_h = round(float(np.std(dts_h)), 2) if len(dts_h) >= 2 else 0.75

            if len(xs) >= 2:
                x_arr = np.array(xs, dtype=float)
                y_arr = np.array(ys, dtype=float)
                x_eff_arr = np.maximum(x_arr + x_offset, 0.20)
                ratio_med = float(np.median(y_arr / x_eff_arr))
                if np.std(x_arr) > 0.12:
                    xm, ym = float(np.mean(x_arr)), float(np.mean(y_arr))
                    sxx = float(np.sum((x_arr - xm) ** 2))
                    sxy = float(np.sum((x_arr - xm) * (y_arr - ym)))
                    slope = max(0.15, float(sxy / (sxx + 0.15)))
                    intercept = float(ym - slope * xm)
                    corr = float(np.corrcoef(x_arr, y_arr)[0, 1]) if np.std(y_arr) > 1e-6 else xcorr_r
                    r_val = max(0.0, corr) if not np.isnan(corr) else xcorr_r
                else:
                    slope, intercept, r_val = ratio_med, ratio_med * x_offset, xcorr_r
            elif len(xs) == 1:
                x_eff_0 = max(xs[0] + x_offset, 0.20)
                ratio_med = float(ys[0] / x_eff_0)
                slope, intercept, r_val = ratio_med, ratio_med * x_offset, xcorr_r
            else:
                ratio_med, slope, intercept, r_val = 1.0, 1.0, 0.0, xcorr_r

            curve_pack = _fit_monotone_stage_curve(u, d, lag_h, events_dfs, rep_hydro_df, xs, ys)
            rel_entry: dict = {
                "n_waves": len(xs),
                "lag_hours": round(lag_h, 2),
                "lag_minutes": lag_minutes,
                "lag_std_hours": lag_std_h,
                "slope": round(slope, 4),
                "intercept": round(intercept, 4),
                "ratio_median": round(ratio_med, 4),
                "x_offset": round(x_offset, 3),
                "w_ols": 1.0,
            }
            if curve_pack is not None:
                ux, uy, slope_lo, slope_hi, ts_corr = curve_pack
                rel_entry["curve_x"] = ux
                rel_entry["curve_y"] = uy
                rel_entry["slope_lo"] = slope_lo
                rel_entry["slope_hi"] = slope_hi
                eff_r = round(0.55 * max(r_val, 0.35 * xcorr_r) + 0.45 * ts_corr, 3)
            else:
                eff_r = round(max(r_val, 0.35 * xcorr_r), 3)

            if len(xs) >= 2:
                preds = [_predict_pair_level(rel_entry, xv) for xv in xs]
                mae_m = round(float(np.mean(np.abs(np.array(preds) - np.array(ys)))), 2)
            else:
                mae_m = 0.50

            rel_entry["corr"] = eff_r
            rel_entry["mae_m"] = mae_m
            relations[u][d] = rel_entry

    main_peaks_by_event: Dict[str, Dict[str, dict]] = {}
    for w in waves:
        if w["principale"]:
            main_peaks_by_event[w["evento"]] = w["peaks"]

    wave_regime_adjustments = _calibrate_wave_regime_adjustments(base_dir, relations)

    payload = {
        "schema_version": PROPAGATION_SCHEMA_VERSION,
        "basin": "Fiume Santerno",
        "csv_signature": csv_sig,
        "event_files": [p.name for p in discovered],
        "event_names": list(events_dfs.keys()),
        "n_events": len(events_dfs),
        "n_waves_matched": len(waves),
        "stations_order": ORDERED_STATIONS,
        "reach_lags_minutes": {f"{u} -> {d}": m for (u, d), m in reach_lags_min.items()},
        "waves": waves,
        "main_peaks_by_event": main_peaks_by_event,
        "relations": relations,
        "wave_regime_adjustments": wave_regime_adjustments,
    }

    try:
        with open(base_dir / PROPAGATION_CACHE_PATH.name, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except OSError:
        pass

    return payload


def load_propagation_model(
    base_dir: Path = BASE_DIR,
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    csv_signature: Optional[str] = None,
) -> dict:
    """Carica il modello di propagazione Peak-to-Peak, rigenerandolo se i file storici sono cambiati."""
    current_sig = csv_signature if csv_signature is not None else get_csv_signature(base_dir)
    cache_path = base_dir / PROPAGATION_CACHE_PATH.name
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                data.get("schema_version", 0) >= PROPAGATION_SCHEMA_VERSION
                and data.get("stations_order") == ORDERED_STATIONS
                and data.get("csv_signature") == current_sig
            ):
                return data
        except Exception:
            pass
    return build_propagation_model(events_dfs=events_dfs, base_dir=base_dir)


def parse_peak_time_input(raw_str: str, ref_date: Optional[pd.Timestamp] = None) -> Tuple[Optional[pd.Timestamp], bool]:
    """
    Interpreta un orario inserito dall'utente nei formati:
    - 'GG/MM HH:MM' (es. '25/12 15:15')
    - 'GG/MM/AAAA HH:MM' o 'AAAA-MM-GG HH:MM'
    - solo 'HH:MM' (es. '15:15', associato alla data odierna o di riferimento)
    Restituisce (Timestamp, is_invalid_non_empty).
    """
    if raw_str is None:
        return None, False
    s = str(raw_str).strip()
    if s == "" or s.lower() in ("none", "nan", "-", "—"):
        return None, False

    base_day = (ref_date or pd.Timestamp.now()).normalize()

    m_hm = re.fullmatch(r"(\d{1,2})[:.](\d{2})", s)
    if m_hm:
        hh, mm = int(m_hm.group(1)), int(m_hm.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return base_day + pd.Timedelta(hours=hh, minutes=mm), False
        return None, True

    m_dm = re.fullmatch(r"(\d{1,2})[/\-](\d{1,2})\s+(\d{1,2})[:.](\d{2})", s)
    if m_dm:
        dd, mo, hh, mm = int(m_dm.group(1)), int(m_dm.group(2)), int(m_dm.group(3)), int(m_dm.group(4))
        try:
            return pd.Timestamp(year=base_day.year, month=mo, day=dd, hour=hh, minute=mm), False
        except ValueError:
            return None, True

    ts = pd.to_datetime(s, dayfirst=True, errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return None, True
    return pd.Timestamp(ts), False


def _predict_pair_level(rel: dict, level_u: float) -> float:
    ux = rel.get("curve_x")
    uy = rel.get("curve_y")
    if ux and uy and len(ux) >= 2:
        if level_u <= ux[0]:
            return max(0.0, float(uy[0]) + float(rel.get("slope_lo", 0.5)) * (level_u - float(ux[0])))
        if level_u >= ux[-1]:
            return max(0.0, float(uy[-1]) + float(rel.get("slope_hi", 0.4)) * (level_u - float(ux[-1])))
        return max(0.0, float(np.interp(level_u, ux, uy)))
    return max(0.0, float(rel["intercept"]) + float(rel["slope"]) * level_u)


def _calibrate_wave_regime_adjustments(
    base_dir: Path,
    relations: Dict[str, Dict[str, dict]],
) -> Dict[str, dict]:
    """
    Calibra dai dati storici (pioggia areale sotto-bacini + idrometri orari) una correzione
    fisica regolarizzata (Ridge 1D, limitata a ±0.80 m) sui residui della propagazione da
    `Borgo Tossignano` verso le stazioni di pianura:
    - `Mordano`: modulata da `medio_share` (quota di pioggia 48h nel medio bacino -> apporti laterali).
    - `S.Agata`, `S.Bernardino`: modulate da `impulsiveness` (max 3h / cumulata 48h -> laminazione
      golenale delle onde impulsive rispetto alle piene lunghe e voluminose).
    """
    rain_p = base_dir / REPLAY_RAIN_CSV_PATH.name
    hydro_p = base_dir / REPLAY_HYDRO_CSV_PATH.name
    bt_rels = relations.get("Borgo Tossignano", {})
    if not rain_p.exists() or not hydro_p.exists() or not bt_rels:
        return {}
    try:
        df_r = pd.read_csv(rain_p, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
        df_h = pd.read_csv(hydro_p, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
    except Exception:
        return {}

    if "evento" not in df_r.columns or "Borgo Tossignano" not in df_h.columns:
        return {}

    rows: List[dict] = []
    for ev, sub_r in df_r.groupby("evento"):
        sub_r = sub_r.sort_index()
        t0, t1 = sub_r.index.min(), sub_r.index.max()
        sub_h = df_h.loc[(df_h.index >= t0) & (df_h.index <= t1)]
        if "Borgo Tossignano" not in sub_h.columns or sub_h["Borgo Tossignano"].dropna().empty:
            continue
        bt_s = sub_h["Borgo Tossignano"].dropna()
        bt_pk = float(bt_s.max())
        bt_t = bt_s.idxmax()
        win_r = sub_r.loc[(sub_r.index > bt_t - pd.Timedelta(hours=48)) & (sub_r.index <= bt_t)]
        if win_r.empty or "pioggia_totale_mm" not in win_r.columns:
            continue
        s_tot = win_r["pioggia_totale_mm"].fillna(0.0).clip(lower=0.0)
        r48_t = float(s_tot.sum())
        if r48_t < 15.0:
            continue
        r3_max = float(s_tot.rolling(3, min_periods=1).sum().max())
        s_a = win_r["pioggia_alto_mm"].fillna(s_tot).clip(lower=0.0) if "pioggia_alto_mm" in win_r.columns else s_tot
        s_m = win_r["pioggia_medio_mm"].fillna(s_tot).clip(lower=0.0) if "pioggia_medio_mm" in win_r.columns else s_tot
        rec = {
            "impulsiveness": r3_max / max(10.0, r48_t),
            "medio_share": float(s_m.sum()) / max(1.0, float(s_a.sum()) + float(s_m.sum())),
        }
        for st in ("Mordano", "S.Agata", "S.Bernardino"):
            if st in sub_h.columns and st in bt_rels and sub_h[st].dropna().any():
                rec[st] = float(sub_h[st].max()) - _predict_pair_level(bt_rels[st], bt_pk)
        rows.append(rec)

    if len(rows) < 3:
        return {}

    cal_df = pd.DataFrame(rows)
    feature_map = {
        "Mordano": "medio_share",
        "S.Agata": "impulsiveness",
        "S.Bernardino": "impulsiveness",
    }
    out: Dict[str, dict] = {}
    for st, feat_name in feature_map.items():
        if st not in cal_df.columns or cal_df[st].dropna().shape[0] < 3:
            continue
        sub = cal_df[[feat_name, st]].dropna()
        x = sub[feat_name].to_numpy(dtype=float)
        y = sub[st].to_numpy(dtype=float)
        xb, yb = float(np.mean(x)), float(np.mean(y))
        vx = float(np.sum((x - xb) ** 2))
        if vx <= 1e-8:
            continue
        slope = float(np.sum((x - xb) * (y - yb)) / (vx + 0.20 * vx))
        out[st] = {
            "feature": feat_name,
            "x_mean": round(xb, 4),
            "y_mean": round(yb, 4),
            "slope": round(slope, 4),
            "max_abs_adj_m": 0.80,
            "n_events": int(len(sub)),
        }
    return out


def _compute_wave_regime_adjustment(
    prop_model: dict,
    target_st: str,
    observed_inputs: Dict[str, dict],
    rain_context: Optional[dict],
) -> float:
    """
    Calcola la correzione fisica (laminazione / apporti laterali) per `target_st` quando
    la propagazione parte da `Borgo Tossignano` e sono disponibili i descrittori di pioggia 48h.
    Si azzera dolcemente in condizioni di magra o pioggia debole.
    """
    if not rain_context:
        return 0.0
    adj_cfg = (prop_model.get("wave_regime_adjustments") or {}).get(target_st)
    if not adj_cfg:
        return 0.0

    # Applica solo se Borgo Tossignano è driver e non ci sono stazioni osservate più a valle
    bt_rank = STATION_RANK["Borgo Tossignano"]
    if "Borgo Tossignano" not in observed_inputs or observed_inputs["Borgo Tossignano"].get("level_m") is None:
        return 0.0
    for u, obs_u in observed_inputs.items():
        if u in STATION_RANK and STATION_RANK[u] > bt_rank and obs_u.get("level_m") is not None:
            return 0.0

    r48 = float(rain_context.get("rain_48h_tot_mm", 0.0))
    bt_lvl = float(rain_context.get("bt_peak_m") if rain_context.get("bt_peak_m") is not None else observed_inputs["Borgo Tossignano"]["level_m"])
    w_rain = float(np.clip((r48 - 20.0) / 30.0, 0.0, 1.0))
    w_lvl = float(np.clip((bt_lvl - 0.65) / 0.40, 0.0, 1.0))
    w_flood = w_rain * w_lvl
    if w_flood <= 1e-4:
        return 0.0

    feat_name = adj_cfg["feature"]
    x_val = rain_context.get(feat_name)
    if x_val is None:
        return 0.0

    raw_adj = float(adj_cfg["y_mean"]) + float(adj_cfg["slope"]) * (float(x_val) - float(adj_cfg["x_mean"]))
    cap = float(adj_cfg.get("max_abs_adj_m", 0.80))
    return float(np.clip(raw_adj, -cap, cap)) * w_flood


def propagate_peaks(
    prop_model: dict,
    observed_inputs: Dict[str, dict],
    rain_context: Optional[dict] = None,
) -> List[dict]:
    """
    Propaga dinamicamente i picchi osservati (livello e/o orario) verso tutte le
    stazioni a valle non ancora compilate, dando maggior peso alle stazioni osservate
    più vicine (più a valle) e con correlazione storica più alta.
    """
    relations = prop_model["relations"]
    results: List[dict] = []

    for st in ORDERED_STATIONS:
        obs = observed_inputs.get(st, {})
        obs_lvl = obs.get("level_m")
        obs_time = obs.get("time")

        has_obs_lvl = obs_lvl is not None
        has_obs_time = obs_time is not None

        if has_obs_lvl or has_obs_time:
            est_lvl, est_time, drivers, avg_dt_min, rel_meta = _estimate_station_from_upstream(
                st, observed_inputs, relations
            )
            final_lvl = float(obs_lvl) if has_obs_lvl else est_lvl
            final_time = obs_time if has_obs_time else est_time
            if has_obs_lvl and has_obs_time:
                stato = "Osservato"
                note_guida = "Dato inserito dall'utente"
                eff_meta = {"eff_lag_hours": 0.0, "eff_corr": 1.0, "eff_mae_m": 0.05}
            elif has_obs_lvl:
                stato = "Osservato (livello)"
                note_guida = f"Orario stimato da {drivers}" if drivers else "Solo livello osservato"
                eff_meta = {"eff_lag_hours": 0.0, "eff_corr": 1.0, "eff_mae_m": 0.05}
            else:
                stato = "Osservato (orario)"
                note_guida = f"Livello stimato da {drivers}" if drivers else "Solo orario osservato"
                eff_meta = rel_meta
        else:
            final_lvl, final_time, drivers, avg_dt_min, rel_meta = _estimate_station_from_upstream(
                st, observed_inputs, relations
            )
            if final_lvl is not None and rain_context is not None:
                final_lvl = max(
                    0.0,
                    float(final_lvl) + _compute_wave_regime_adjustment(prop_model, st, observed_inputs, rain_context),
                )
            eff_meta = rel_meta
            if final_lvl is not None or final_time is not None:
                stato = "Stimato"
                note_guida = drivers
            else:
                stato = "In attesa"
                note_guida = "Nessun picco a monte inserito"

        results.append(
            {
                "stazione": st,
                "settore": STATION_SECTOR[st],
                "ramo": STATION_BRANCH[st],
                "stato": stato,
                "livello_m": None if final_lvl is None else round(float(final_lvl), 2),
                "orario": final_time,
                "delta_t_min": avg_dt_min if stato != "Osservato" else None,
                "stazioni_guida": note_guida,
                "eff_lag_hours": eff_meta.get("eff_lag_hours"),
                "eff_corr": eff_meta.get("eff_corr"),
                "eff_mae_m": eff_meta.get("eff_mae_m"),
            }
        )

    return results


def _estimate_station_from_upstream(
    target_st: str,
    observed_inputs: Dict[str, dict],
    relations: Dict[str, Dict[str, dict]],
) -> Tuple[Optional[float], Optional[pd.Timestamp], str, Optional[int], dict]:
    """
    Calcola la stima pesata di livello e orario per `target_st` da tutte le stazioni
    osservate a monte, privilegiando le stazioni più vicine (più a valle).
    """
    lvl_preds: List[Tuple[float, float, str, float, float, float]] = []
    time_preds: List[Tuple[pd.Timestamp, float, str, int]] = []

    rank_d = STATION_RANK[target_st]
    for u in ORDERED_STATIONS:
        if target_st not in DOWNSTREAM_MAP.get(u, []):
            continue
        obs_u = observed_inputs.get(u)
        if not obs_u:
            continue
        rel = relations.get(u, {}).get(target_st)
        if not rel:
            continue

        rank_u = STATION_RANK[u]
        step_dist = max(1, rank_d - rank_u)
        lag_h = max(0.25, float(rel["lag_hours"]))
        corr = max(0.35, float(rel["corr"]))
        mae_m = max(0.05, float(rel.get("mae_m", 0.35)))

        w_prox = float(np.exp(-lag_h / 2.2)) * (1.0 / (step_dist ** 1.35))
        w_total = w_prox * (corr ** 2)

        if obs_u.get("level_m") is not None:
            y_hat = _predict_pair_level(rel, float(obs_u["level_m"]))
            lvl_preds.append((y_hat, w_total, u, lag_h, corr, mae_m))

        if obs_u.get("time") is not None:
            t_u: pd.Timestamp = obs_u["time"]
            t_hat = t_u + pd.Timedelta(minutes=int(rel["lag_minutes"]))
            time_preds.append((t_hat, w_total, u, int(rel["lag_minutes"])))

    est_lvl: Optional[float] = None
    est_time: Optional[pd.Timestamp] = None
    avg_dt_min: Optional[int] = None
    driver_weights: Dict[str, float] = {}
    rel_meta: dict = {"eff_lag_hours": None, "eff_corr": None, "eff_mae_m": None}

    if lvl_preds:
        w_sum = sum(w for _, w, _, _, _, _ in lvl_preds)
        est_lvl = sum(y * w for y, w, _, _, _, _ in lvl_preds) / w_sum
        rel_meta = {
            "eff_lag_hours": round(sum(lh * w for _, w, _, lh, _, _ in lvl_preds) / w_sum, 2),
            "eff_corr": round(sum(cr * w for _, w, _, _, cr, _ in lvl_preds) / w_sum, 3),
            "eff_mae_m": round(sum(mm * w for _, w, _, _, _, mm in lvl_preds) / w_sum, 2),
        }
        for _, w, u_name, _, _, _ in lvl_preds:
            driver_weights[u_name] = driver_weights.get(u_name, 0.0) + w / w_sum

    if time_preds:
        w_sum_t = sum(w for _, w, _, _ in time_preds)
        ref_t = time_preds[0][0]
        avg_offset_s = sum(((ts - ref_t).total_seconds()) * w for ts, w, _, _ in time_preds) / w_sum_t
        est_time = (ref_t + pd.Timedelta(seconds=avg_offset_s)).round("5min")
        avg_dt_min = int(round(sum(lm * w for _, w, _, lm in time_preds) / w_sum_t))
        if not driver_weights:
            for _, w, u_name, _ in time_preds:
                driver_weights[u_name] = driver_weights.get(u_name, 0.0) + w / w_sum_t

    if driver_weights:
        top_drivers = sorted(driver_weights.items(), key=lambda kv: kv[1], reverse=True)
        drivers_str = ", ".join(f"{name} ({int(round(100 * w))}%)" for name, w in top_drivers[:3])
    else:
        drivers_str = ""

    return est_lvl, est_time, drivers_str, avg_dt_min, rel_meta


def main() -> None:
    model = build_propagation_model(base_dir=BASE_DIR)
    print("=" * 96)
    print(f"ANALISI PEAK-TO-PEAK FIUME SANTERNO ({model['n_events']} eventi, {model['n_waves_matched']} onde abbinate)")
    print("=" * 96)
    print("\n--- ONDE DI PIENA ABBINATE ---")
    for w in model["waves"]:
        pks_str = " | ".join(
            f"{st}:{w['peaks'][st]['level_m']:.2f}m@{w['peaks'][st]['time_utc'][11:]}"
            + ("*" if w["peaks"][st]["truncated"] else "")
            for st in ORDERED_STATIONS
            if st in w["peaks"]
        )
        print(f"  {w['onda']:28s}: {pks_str}")

    print("\n--- RELAZIONI PRINCIPALI MONTE -> VALLE (Δt medio e correlazione) ---")
    key_pairs = [
        ("Firenzuola Idro", "Borgo Tossignano"),
        ("Firenzuola Idro", "Codrignano"),
        ("Borgo Tossignano", "Codrignano"),
        ("Borgo Tossignano", "Imola"),
        ("Codrignano", "Imola"),
        ("Codrignano", "Mordano"),
        ("Imola", "Mordano"),
        ("Mordano", "S.Agata"),
        ("S.Agata", "S.Bernardino"),
    ]
    for u, d in key_pairs:
        r = model["relations"][u][d]
        print(
            f"  {u:16s} -> {d:16s} | Δt={r['lag_hours']:4.2f}h ({r['lag_minutes']:3d} min) | "
            f"r={r['corr']:.3f} | ratio={r['ratio_median']:.2f} | slope={r['slope']:.2f} (n={r['n_waves']}, MAE={r['mae_m']:.2f}m)"
        )


if __name__ == "__main__":
    main()
