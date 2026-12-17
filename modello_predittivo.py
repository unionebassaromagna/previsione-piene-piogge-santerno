"""
modello_predittivo.py
Motore di calcolo UNIVARIATO a 10 ore (40 passi da 15 minuti) per la previsione
del livello idrometrico e del picco di piena sul Fiume Santerno
(Imola, Mordano, S.Agata, S.Bernardino).

Caratteristiche:
- Input rigorosamente UNIVARIATO: utilizza ESCLUSIVAMENTE i valori recenti
  (minimo 4 valori, consigliati 6-12 a passo 15 min) della singola stazione selezionata.
  Nessuna dipendenza da stazioni di monte in fase di previsione autonoma.
- Architettura ibrida univariata (Kinematic Dynamic Floodplain Lamination + Residual Ridge):
  1. Integrazione cinematica passo-passo (dt = 15 min) con inerzia adattiva sulla velocità
     di salita (dH/dt), gate di decelerazione al colmo e laminazione golenale DINAMICA B(H(t))
     valutata lungo l'evoluzione futura della quota idrometrica (evita overshoot irrealistici
     quando una rampa rapida parte sotto quota golena ed entra nella sezione arginata).
  2. Correzione residua Ridge regolarizzata su feature adimensionali/limitate con z-score
     clipping, validata in Leave-One-Event-Out Cross-Validation (LOEO-CV).
- Fusione C¹ opzionale con il vincolo di picco proveniente dalla Propagazione Monte-Valle.
- Banda di confidenza progressiva: da ±0,08 m (+15m) a ±0,25 m (+2 ore),
  ±0,45 m (+6 ore) fino a ±0,65 m (+10 ore).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from analisi_dati import (
    BASE_DIR,
    TARGET_STATIONS,
    analyze_events,
    discover_arpae_csv_files,
    get_csv_signature,
    load_all_events,
    save_outputs,
)

MODEL_PATH = BASE_DIR / "modelli_santerno_univariato.joblib"
METRICS_PATH = BASE_DIR / "metriche_univariato.json"
SCHEMA_VERSION = 12

STEP_MINUTES = 15
HORIZON_HOURS = 10
HORIZON_STEPS = HORIZON_HOURS * 4  # 40 passi da 15 minuti
HORIZONS: List[int] = list(range(1, HORIZON_STEPS + 1))
DT_HOURS = np.arange(1, HORIZON_STEPS + 1, dtype=float) * (STEP_MINUTES / 60.0)

# Parametri idraulici e di correzione residua calibrati sulle sezioni reali del Fiume Santerno
STATION_INERTIA_PARAMS: Dict[str, dict] = {
    "Imola": {
        "tau_v": 1.65,
        "delay_h": 0.45,
        "c_close": 0.68,
        "lift_m": 0.16,
        "floodplain_start_m": 2.15,
        "soft_crest_m": 2.80,
        "floodplain_damp": 0.62,
        "v_ref": 0.28,
        "stage_span_m": 1.60,
        "res_weight": 0.40,
        "z_clip": 2.5,
        "alpha": 120.0,
    },
    "Mordano": {
        "tau_v": 2.45,
        "delay_h": 0.70,
        "c_close": 0.50,
        "lift_m": 0.28,
        "floodplain_start_m": 10.10,
        "soft_crest_m": 11.15,
        "floodplain_damp": 0.42,
        "v_ref": 0.40,
        "stage_span_m": 3.80,
        "res_weight": 0.40,
        "z_clip": 2.5,
        "alpha": 110.0,
    },
    "S.Agata": {
        "tau_v": 2.60,
        "delay_h": 0.78,
        "c_close": 0.47,
        "lift_m": 0.28,
        "floodplain_start_m": 11.35,
        "soft_crest_m": 12.65,
        "floodplain_damp": 0.38,
        "v_ref": 0.38,
        "stage_span_m": 3.80,
        "res_weight": 0.40,
        "z_clip": 2.5,
        "alpha": 110.0,
    },
    "S.Bernardino": {
        "tau_v": 2.75,
        "delay_h": 0.80,
        "c_close": 0.45,
        "lift_m": 0.26,
        "floodplain_start_m": 10.80,
        "soft_crest_m": 12.10,
        "floodplain_damp": 0.40,
        "v_ref": 0.35,
        "stage_span_m": 3.80,
        "res_weight": 0.40,
        "z_clip": 2.5,
        "alpha": 110.0,
    },
}


def compute_confidence_band_halfwidths() -> Dict[int, float]:
    """
    Banda di confidenza progressiva e leggibile per uso operativo fino a 10 ore:
    - +15 min (step 1)  → +2 ore (step 8):   da ±0,08 m a ±0,25 m
    - +2 ore (step 8)   → +6 ore (step 24):  da ±0,25 m a ±0,45 m
    - +6 ore (step 24)  → +10 ore (step 40): da ±0,45 m a ±0,65 m
    """
    hw: Dict[int, float] = {}
    for h in HORIZONS:
        if h <= 8:
            val = 0.08 + (0.25 - 0.08) * ((h - 1) / 7.0)
        elif h <= 24:
            val = 0.25 + (0.45 - 0.25) * ((h - 8) / 16.0)
        else:
            val = 0.45 + (0.65 - 0.45) * ((h - 24) / 16.0)
        hw[h] = round(float(val), 2)
    return hw


BAND_HALFWIDTH_BY_H: Dict[int, float] = compute_confidence_band_halfwidths()


def fit_local_kinematics(values: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Stima livello corrente y0, derivata prima v0 (m/h), derivata seconda a0 (m/h²)
    e velocità dell'ultima ora v1h (m/h) sugli ultimi 4–9 campioni validi (1–2 ore).
    Usa regolarizzazione di Tikhonov sulla curvatura a0 e raccordo progressivo
    lineare → quadratico da n=4 a n=8 per garantire stabilità numerica.
    """
    w = values[~np.isnan(values)]
    if len(w) < 2:
        y0 = float(w[-1]) if len(w) == 1 else 0.0
        return y0, 0.0, 0.0, 0.0
    if len(w) > 9:
        w = w[-9:]
    n = len(w)
    tau = np.linspace(-0.25 * (n - 1), 0.0, n)

    if n >= 5:
        weights = np.linspace(0.65, 1.35, n)
        A = np.column_stack([np.ones(n), tau, 0.5 * (tau ** 2)])
        Aw = A * weights[:, None]
        bw = w * weights
        lam_eff = 0.22 * ((9.0 / n) ** 2)
        reg = np.diag([0.0, 0.0, lam_eff])
        coeffs = np.linalg.solve(Aw.T @ Aw + reg, Aw.T @ bw)
        v_quad = float(coeffs[1])
        a_quad = float(coeffs[2])
        blend = float(np.clip((n - 4) / 4.0, 0.0, 1.0))
        v_lin = float(np.polyfit(tau, w, 1)[0])
        v0 = blend * v_quad + (1.0 - blend) * v_lin
        a0 = blend * a_quad
    else:
        v0 = float(np.polyfit(tau, w, 1)[0])
        a0 = 0.0

    w1 = w[-min(5, n) :]
    t1 = np.linspace(-0.25 * (len(w1) - 1), 0.0, len(w1))
    v1h = float(np.polyfit(t1, w1, 1)[0]) if len(w1) >= 2 else v0
    return float(w[-1]), v0, a0, v1h


def simple_damped_parabola(y0: float, v0: float, a0: float) -> np.ndarray:
    """Riferimento base: semplice estrapolazione parabolica smorzata senza laminazione dinamica."""
    dt = DT_HOURS
    if v0 > 0.03:
        a_close = min(-0.42 * v0, a0) if a0 < 0 else -0.42 * v0
        v_t = (v0 + a_close * dt) * np.exp(-dt / 1.8)
        v_t = np.maximum(-max(0.15, 0.045 * y0), v_t)
    else:
        v_t = v0 * np.exp(-dt / 2.5)
    return np.maximum(0.0, y0 + np.cumsum(v_t * 0.25))


def inertial_damped_extrapolation(
    y0: float,
    v0: float,
    a0: float,
    v1h: float,
    params: dict,
) -> np.ndarray:
    """
    Integrazione cinematica passo-passo (40 step da 15 min) con laminazione golenale dinamica:
    - Sulla rampa di salita mantiene inerzia idrologica calibrata sulla velocità caratteristica
      della sezione (`v_ref`).
    - Quando l'onda decelera vicino al colmo (`a0 < 0`), spegne progressivamente spinta e
      ritardo di chiusura (`crest_gate`) per far convergere il picco previsto sul colmo reale.
    - Valuta l'allargamento golenale `dyn_damp(y_cur)` ad ogni passo `k` sulla quota evolutiva
      `y_cur`, evitando sovrastime quando la rampa parte al di sotto della quota di golena.
    """
    v_eff = 0.60 * v0 + 0.40 * v1h
    out = np.zeros(HORIZON_STEPS, dtype=float)
    y_cur = float(y0)

    fp_start = float(params["floodplain_start_m"])
    fp_damp = float(params["floodplain_damp"])
    fp_cap = float(params.get("soft_crest_m", fp_start + 1.25))
    v_ref = float(params.get("v_ref", 0.35))

    if v_eff > 0.025:
        decel_idx = max(0.0, -a0) / max(v_eff, 0.05)
        dec_gate = 1.0 / (1.0 + (2.0 * decel_idx) ** 2)
        speed_scale = float(np.clip((v_eff / v_ref) ** 0.25, 0.72, 1.22))
        crest_gate = dec_gate * float(np.clip(speed_scale, 0.72, 1.15))
        rise_strength = float(np.tanh(v_eff / max(0.25, 1.4 * v_ref)))
        delay_eff = float(params["delay_h"]) * crest_gate
        boost_center = 0.45 + 0.65 * float(np.clip(crest_gate, 0.0, 1.15))
        rec_cap = -max(0.12, 0.042 * max(y0, 1.0))

        for k in range(HORIZON_STEPS):
            t_h = float(DT_HOURS[k])
            t_dec = max(0.0, t_h - delay_eff)

            exc_fp = max(0.0, y_cur - fp_start)
            exc_cap = max(0.0, y_cur - fp_cap)
            dyn_damp = 1.0 + fp_damp * exc_fp + 1.8 * fp_damp * (exc_cap ** 2)

            c_close_eff = (float(params["c_close"]) * dyn_damp) / speed_scale
            a_close = -c_close_eff * v_eff + 0.65 * min(0.0, a0)
            a_pos = 0.14 * max(0.0, min(a0, 0.7)) * np.exp(-t_h / 1.0)
            v_boost = (
                (float(params["lift_m"]) / 2.1)
                * float(np.clip(crest_gate, 0.0, 1.10))
                * rise_strength
                * np.exp(-((t_h - boost_center) ** 2) / (2.0 * (0.95 ** 2)))
                / dyn_damp
            )
            v_k = (v_eff + a_pos * min(t_h, 0.8) + a_close * t_dec) * np.exp(-t_h / float(params["tau_v"])) + v_boost
            if v_k > 0.0:
                v_k = v_k / (1.0 + 0.55 * fp_damp * exc_fp + 1.4 * fp_damp * (exc_cap ** 2))
            v_k = max(rec_cap, float(v_k))
            y_cur = max(0.0, y_cur + 0.25 * v_k)
            out[k] = y_cur
    else:
        a_clip = float(np.clip(a0, -0.3, 0.3))
        for k in range(HORIZON_STEPS):
            t_h = float(DT_HOURS[k])
            v_k = v_eff * np.exp(-t_h / 3.2) + 0.10 * a_clip * t_h * np.exp(-t_h / 1.5)
            y_cur = max(0.0, y_cur + 0.25 * float(v_k))
            out[k] = y_cur

    return out


def _extract_single_row_features(
    vals: np.ndarray,
    idx: int,
    params: dict,
) -> List[float]:
    """
    Costruisce il vettore di feature strettamente univariato e limitato in scala:
    variazioni relative (d30, d1h, d2h), cinematica locale (v0, v1h, a0), indicatori
    adimensionali di invaso/golena via tanh e proiezione cinematica locale.
    """
    w = vals[max(0, idx - 12) : idx + 1]
    y0, v0, a0, v1h = fit_local_kinematics(w)

    def gd(lag_steps: int) -> float:
        j = max(0, idx - lag_steps)
        prev = float(vals[j]) if not np.isnan(vals[j]) else y0
        return y0 - prev

    v_pos = max(0.0, v0)
    v_neg = min(0.0, v0)
    w_recent = w[-min(9, len(w)) :]
    drop_max = float(np.nanmax(w_recent)) - y0

    fp_start = float(params.get("floodplain_start_m", 10.0))
    span_m = max(0.8, float(params.get("stage_span_m", 3.8)))
    fp_sat = float(np.tanh(max(0.0, y0 - (fp_start - 0.30 * span_m)) / (0.65 * span_m)))
    stage_norm = float(np.tanh((y0 - (fp_start - 0.90 * span_m)) / span_m))
    kin_d = inertial_damped_extrapolation(y0, v0, a0, v1h, params) - y0

    return [
        stage_norm,
        fp_sat,
        gd(2),   # delta 30 min
        gd(4),   # delta 1 h
        gd(8),   # delta 2 h
        v0,
        v1h,
        float(np.clip(a0, -1.5, 1.5)),
        v_pos,
        v_neg,
        drop_max,
        float(kin_d[3]),   # +1h
        float(kin_d[7]),   # +2h
        float(kin_d[15]),  # +4h
        float(kin_d[23]),  # +6h
        float(kin_d[31]),  # +8h
        float(kin_d[39]),  # +10h
    ]


FEATURE_COLS: List[str] = [
    "stage_norm",
    "fp_sat",
    "d30",
    "d1h",
    "d2h",
    "v0",
    "v1h",
    "a0",
    "v_pos",
    "v_neg",
    "drop_max",
    "kin_1h",
    "kin_2h",
    "kin_4h",
    "kin_6h",
    "kin_8h",
    "kin_10h",
]


def build_univariate_dataset(series: pd.Series, params: dict) -> Tuple[pd.DataFrame, np.ndarray]:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    rows: List[List[float]] = []
    kin_rows: List[np.ndarray] = []
    valid_idx: List[int] = []
    for i in range(5, len(vals)):  # minimo 6 campioni validi (1.25h)
        w = vals[max(0, i - 12) : i + 1]
        if np.isnan(vals[i]) or np.isnan(w[-6:]).sum() > 1:
            continue
        rows.append(_extract_single_row_features(vals, i, params))
        y0, v0, a0, v1h = fit_local_kinematics(w)
        kin_rows.append(inertial_damped_extrapolation(y0, v0, a0, v1h, params) - y0)
        valid_idx.append(i)
    X_df = pd.DataFrame(rows, index=series.index[valid_idx], columns=FEATURE_COLS)
    kin_mat = np.vstack(kin_rows) if kin_rows else np.zeros((0, HORIZON_STEPS), dtype=float)
    return X_df, kin_mat


def _smooth_deltas(deltas: np.ndarray) -> np.ndarray:
    anchored = np.concatenate([[0.0], deltas])
    sm = savgol_filter(anchored, window_length=5, polyorder=2)
    return 0.7 * sm[1:] + 0.3 * deltas


def train_and_evaluate(
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    base_dir: Path = BASE_DIR,
    cleaning_report: Optional[Dict[str, Dict[str, dict]]] = None,
) -> Tuple[dict, dict]:
    """
    Carica tutti i file storici Arpae-SIMC del Santerno presenti nella cartella,
    aggiorna `analisi_risultati.json` e `dati_puliti_santerno.csv`, addestra i modelli
    univariati per Imola, Mordano, S.Agata e S.Bernardino, valuta in LOEO-CV e verifica
    la calibrazione sui colmi reali (-4h, -2h, -1h).
    """
    discovered_files = discover_arpae_csv_files(base_dir)
    csv_signature = get_csv_signature(base_dir)

    if events_dfs is None:
        events_dfs, cleaning_report = load_all_events(base_dir)
    analysis = analyze_events(events_dfs)
    if cleaning_report is not None or not (base_dir / "analisi_risultati.json").exists():
        try:
            save_outputs(events_dfs, cleaning_report or {}, analysis, base_dir)
        except OSError:
            pass

    bundle: dict = {
        "schema_version": SCHEMA_VERSION,
        "basin": "Fiume Santerno",
        "univariate": True,
        "residual_mode": True,
        "csv_signature": csv_signature,
        "event_files": [p.name for p in discovered_files],
        "event_names": list(events_dfs.keys()),
        "step_minutes": STEP_MINUTES,
        "horizon_hours": HORIZON_HOURS,
        "horizon_steps": HORIZON_STEPS,
        "band_halfwidth_by_h": BAND_HALFWIDTH_BY_H,
        "targets": {},
    }
    metrics_report: dict = {
        "basin": "Fiume Santerno",
        "csv_signature": csv_signature,
        "event_files": [p.name for p in discovered_files],
        "event_names": list(events_dfs.keys()),
        "n_events": len(events_dfs),
        "band_halfwidth_by_h": {str(k): v for k, v in BAND_HALFWIDTH_BY_H.items()},
    }

    for target in TARGET_STATIONS:
        params = STATION_INERTIA_PARAMS[target]
        res_weight = float(params.get("res_weight", 0.40))
        z_clip = float(params.get("z_clip", 2.5))
        alpha = float(params["alpha"])

        ev_data = {}
        for ev_name, df_ev in events_dfs.items():
            if target not in df_ev.columns or df_ev[target].dropna().empty:
                continue
            s = df_ev[target]
            X, kin_mat = build_univariate_dataset(s, params)
            if X.empty:
                continue
            Y = pd.DataFrame({h: s.shift(-h) - s for h in HORIZONS}, index=s.index).loc[X.index]
            ev_data[ev_name] = (X, Y, kin_mat, s.loc[X.index])

        # 1. Leave-One-Event-Out Cross-Validation (LOEO-CV)
        sq_errs = {h: [] for h in HORIZONS}
        abs_errs = {h: [] for h in HORIZONS}
        for test_ev in ev_data:
            X_tr = pd.concat([ev_data[e][0] for e in ev_data if e != test_ev])
            Y_tr = pd.concat([ev_data[e][1] for e in ev_data if e != test_ev])
            kin_tr = np.vstack([ev_data[e][2] for e in ev_data if e != test_ev])
            X_te, Y_te, kin_te, _ = ev_data[test_ev]

            sc = StandardScaler()
            X_tr_s = np.clip(sc.fit_transform(X_tr), -z_clip, z_clip)
            X_te_s = np.clip(sc.transform(X_te), -z_clip, z_clip)

            res_mat = np.zeros((len(X_te), HORIZON_STEPS))
            for j, h in enumerate(HORIZONS):
                y_res = Y_tr[h].to_numpy() - kin_tr[:, j]
                m = ~np.isnan(y_res)
                reg = Ridge(alpha=alpha)
                reg.fit(X_tr_s[m], y_res[m])
                res_mat[:, j] = res_weight * reg.predict(X_te_s)

            comb = kin_te + res_mat
            sm = np.vstack([_smooth_deltas(comb[i]) for i in range(len(X_te))])

            for j, h in enumerate(HORIZONS):
                m_te = Y_te[h].notna().to_numpy()
                if m_te.any():
                    err = sm[m_te, j] - Y_te.loc[m_te, h].to_numpy()
                    sq_errs[h].extend((err ** 2).tolist())
                    abs_errs[h].extend(np.abs(err).tolist())

        rmse_by_h = {h: round(float(np.sqrt(np.mean(sq_errs[h]))), 3) for h in HORIZONS}
        mae_by_h = {h: round(float(np.mean(abs_errs[h])), 3) for h in HORIZONS}

        # 2. Addestramento finale Residual Ridge su tutti gli eventi storici della stazione
        X_all = pd.concat([ev_data[e][0] for e in ev_data])
        Y_all = pd.concat([ev_data[e][1] for e in ev_data])
        kin_all = np.vstack([ev_data[e][2] for e in ev_data])
        sc_final = StandardScaler()
        X_all_s = np.clip(sc_final.fit_transform(X_all), -z_clip, z_clip)

        final_models: Dict[int, Ridge] = {}
        for j, h in enumerate(HORIZONS):
            y_res = Y_all[h].to_numpy() - kin_all[:, j]
            m = ~np.isnan(y_res)
            reg = Ridge(alpha=alpha)
            reg.fit(X_all_s[m], y_res[m])
            final_models[h] = reg

        bundle["targets"][target] = {
            "params": params,
            "feature_cols": FEATURE_COLS,
            "scaler": sc_final,
            "models": final_models,
            "rmse_by_h": rmse_by_h,
            "mae_by_h": mae_by_h,
        }

        # 3. Verifica calibrazione sui colmi reali (-4h, -2h, -1h) + confronto con parabola semplice
        calibration_rows = []
        for ev_name, df_ev in events_dfs.items():
            if target not in df_ev.columns or df_ev[target].dropna().empty:
                continue
            s = df_ev[target]
            pk_ts = s.idxmax()
            pk_val = float(s.max())
            for lead_h in (4, 2, 1):
                t0 = pk_ts - pd.Timedelta(hours=lead_h)
                win = s.loc[t0 - pd.Timedelta(hours=2.5) : t0].dropna()
                if len(win) < 6 or t0 not in s.index or pd.isna(s.loc[t0]):
                    continue
                _, sm_info = predict_univariate_10h(bundle, target, win)
                err_m = round(sm_info["forecast_peak_m"] - pk_val, 2)
                dt_min = int(round((sm_info["forecast_peak_time"] - pk_ts).total_seconds() / 60.0))
                calibration_rows.append(
                    {
                        "evento": ev_name,
                        "finestra": f"-{lead_h}h dal colmo",
                        "t0_utc": t0.strftime("%Y-%m-%d %H:%M"),
                        "picco_reale_m": round(pk_val, 2),
                        "picco_previsto_m": sm_info["forecast_peak_m"],
                        "errore_cm": int(round(err_m * 100)),
                        "orario_reale": pk_ts.strftime("%d/%m %H:%M"),
                        "orario_previsto": sm_info["forecast_peak_time"].strftime("%d/%m %H:%M"),
                        "errore_orario_min": dt_min,
                        "parabola_semplice_m": sm_info["baseline_parabola_peak_m"],
                        "delta_vs_parabola_m": sm_info["delta_peak_vs_parabola_m"],
                        "ritardo_vs_parabola_min": sm_info["delay_vs_parabola_min"],
                        "banda_min_m": sm_info["forecast_peak_min_m"],
                        "banda_max_m": sm_info["forecast_peak_max_m"],
                    }
                )

        metrics_report[target] = {
            "rmse_1h": rmse_by_h[4],
            "rmse_2h": rmse_by_h[8],
            "rmse_3h": rmse_by_h[12],
            "rmse_4h": rmse_by_h[16],
            "rmse_6h": rmse_by_h[24],
            "rmse_8h": rmse_by_h[32],
            "rmse_10h": rmse_by_h[40],
            "mae_2h": mae_by_h[8],
            "mae_6h": mae_by_h[24],
            "mae_10h": mae_by_h[40],
            "mean_lift_vs_parabola_m": round(float(np.mean([r["delta_vs_parabola_m"] for r in calibration_rows])), 2)
            if calibration_rows
            else 0.0,
            "mean_delay_vs_parabola_min": int(round(float(np.mean([r["ritardo_vs_parabola_min"] for r in calibration_rows]))))
            if calibration_rows
            else 0,
            "calibration_tests": calibration_rows,
        }

    bundle["metrics_report"] = metrics_report
    bundle["peaks_summary"] = analysis.get("peaks_summary", {})

    try:
        joblib.dump(bundle, base_dir / MODEL_PATH.name, compress=3)
        with open(base_dir / METRICS_PATH.name, "w", encoding="utf-8") as f:
            json.dump(metrics_report, f, indent=2, ensure_ascii=False)
    except OSError:
        pass

    return bundle, metrics_report


def load_model_bundle(
    path: Path = MODEL_PATH,
    base_dir: Path = BASE_DIR,
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    cleaning_report: Optional[Dict[str, Dict[str, dict]]] = None,
    csv_signature: Optional[str] = None,
) -> dict:
    """
    Carica il modello univariato; riaddestra AUTOMATICAMENTE dai file storici se:
    - il file .joblib non esiste o è incompatibile tra versioni di scikit-learn/Python
    - lo schema è obsoleto (< SCHEMA_VERSION)
    - sono stati aggiunti/modificati file storici nella cartella
    """
    current_sig = csv_signature if csv_signature is not None else get_csv_signature(base_dir)
    bundle = None
    if path.exists():
        try:
            bundle = joblib.load(path)
        except Exception:
            bundle = None

    if (
        bundle is None
        or not isinstance(bundle, dict)
        or bundle.get("schema_version", 0) < SCHEMA_VERSION
        or bundle.get("horizon_hours") != HORIZON_HOURS
        or not bundle.get("univariate", False)
        or not bundle.get("residual_mode", False)
        or bundle.get("csv_signature") != current_sig
        or not all(t in bundle.get("targets", {}) for t in TARGET_STATIONS)
    ):
        bundle, _ = train_and_evaluate(
            events_dfs=events_dfs, base_dir=base_dir, cleaning_report=cleaning_report
        )
    return bundle


def compute_auto_upstream_weight(
    upstream_target: dict,
    n_local_obs: int = 8,
    t0: Optional[pd.Timestamp] = None,
) -> Tuple[float, str]:
    """
    Calcola il peso automatico idrologico w ∈ [0.30, 0.85] (arrotondato a passi del 5%)
    da assegnare alla stima di Propagazione Monte-Valle rispetto al modello univariato locale:
    - Picco lontano (>= 3-4h): prevale la rete di monte (70-85%).
    - Avvicinamento (1-3h): transizione fluida (50-70%).
    - Picco imminente (<= 1h): prevale progressivamente la misura locale (30-45%).
    """
    eff_lag_h = upstream_target.get("eff_lag_hours")
    eff_corr = upstream_target.get("eff_corr")
    eff_mae_m = upstream_target.get("eff_mae_m")
    raw_t_up = upstream_target.get("time")

    lag_h = 3.5 if eff_lag_h is None else max(0.0, float(eff_lag_h))
    corr = 0.90 if eff_corr is None else float(np.clip(eff_corr, 0.40, 1.0))
    mae_m = 0.30 if eff_mae_m is None else max(0.05, float(eff_mae_m))

    s_prox = float(np.exp(-lag_h / 9.0))
    s_corr = corr ** 2
    s_mae = 1.0 / (1.0 + mae_m / 0.50)
    q_up = 0.35 * s_prox + 0.35 * s_corr + 0.30 * s_mae

    lead_h: Optional[float] = None
    if t0 is not None and raw_t_up is not None:
        lead_h = (pd.Timestamp(raw_t_up) - pd.Timestamp(t0)).total_seconds() / 3600.0

    if lead_h is not None:
        far_frac = float(np.clip((lead_h - 0.5) / 4.0, 0.0, 1.0))
        w_base = (0.28 + 0.44 * far_frac) + 0.14 * q_up
        n_eff = max(4, int(n_local_obs))
        near_local_adj = (1.0 - far_frac) * (-0.06 * float(np.clip((n_eff - 4) / 8.0, 0.0, 1.0)))
        w_raw = float(np.clip(w_base + near_local_adj, 0.30, 0.85))
        w_rounded = round(w_raw * 20.0) / 20.0
        lead_it = f"{max(0.0, lead_h):.1f}".replace(".", ",")
        corr_it = f"{corr:.2f}".replace(".", ",")
        reason = f"picco tra ~{lead_it}h, r={corr_it}"
    else:
        w_raw = float(np.clip(0.35 + 0.40 * q_up, 0.35, 0.75))
        w_rounded = round(w_raw * 20.0) / 20.0
        lag_it = f"{lag_h:.1f}".replace(".", ",")
        corr_it = f"{corr:.2f}".replace(".", ",")
        reason = f"Δt≈{lag_it}h, r={corr_it}"

    return float(w_rounded), reason


def apply_upstream_peak_constraint(
    t0: pd.Timestamp,
    y0: float,
    v0: float,
    v1h: float,
    base_levels: np.ndarray,
    upstream_target: dict,
    upstream_weight: Optional[float] = None,
    n_local_obs: int = 8,
) -> Tuple[np.ndarray, dict]:
    """
    Fonde in modo fluido (C¹) la previsione univariata locale con il picco stimato
    dalla rete di monte (Propagazione Monte-Valle) tramite peso w ∈ [0, 1].
    """
    y_up = float(upstream_target["level_m"])
    raw_t_target = upstream_target.get("time")
    t_up: Optional[pd.Timestamp] = (
        pd.Timestamp(raw_t_target) if raw_t_target is not None else None
    )

    auto_w, auto_reason = compute_auto_upstream_weight(
        upstream_target, n_local_obs=n_local_obs, t0=t0
    )
    w = auto_w if upstream_weight is None else float(np.clip(upstream_weight, 0.0, 1.0))

    auto_max = float(np.max(base_levels))
    auto_pk_idx = int(np.argmax(base_levels >= auto_max - 0.01))
    auto_T = float(DT_HOURS[auto_pk_idx])
    auto_pk_val = float(base_levels[auto_pk_idx])
    v_eff = 0.60 * v0 + 0.40 * v1h

    time_constrained = False
    target_note: Optional[str] = None
    plot_target_time: Optional[pd.Timestamp] = None

    if t_up is not None:
        dt_h = (t_up - t0).total_seconds() / 3600.0
        if 0.25 <= dt_h <= 16.0:
            T_up = float(dt_h)
            time_constrained = True
            plot_target_time = t_up
        elif 0.0 < dt_h < 0.25:
            T_up = 0.25
            time_constrained = True
            plot_target_time = t0 + pd.Timedelta(minutes=15)
        elif -2.0 <= dt_h <= 0.0:
            T_up = 0.25 if y_up > y0 + 0.05 else 0.0
            time_constrained = True
            plot_target_time = t_up
            target_note = (
                f"Orario picco stimato da monte ({t_up.strftime('%d/%m %H:%M')}) "
                f"coincidente o appena trascorso rispetto all'ultimo dato locale ({t0.strftime('%d/%m %H:%M')})."
            )
        else:
            T_up = max(1.0, auto_T) if y_up > y0 + 0.05 else max(0.5, auto_T)
            time_constrained = False
            plot_target_time = t0 + pd.Timedelta(minutes=int(round(T_up * 60)))
            y_it = f"{y_up:.2f}".replace(".", ",")
            target_note = (
                f"Orario stimato da monte ({t_up.strftime('%d/%m %H:%M')}) fuori dalla finestra locale "
                f"(rispetto a {t0.strftime('%d/%m %H:%M')}): applicata la fusione sul livello ({y_it} m) "
                f"all'orario del modello locale."
            )
    else:
        T_up = max(1.0, auto_T) if y_up > y0 + 0.05 else max(0.5, auto_T)
        time_constrained = False
        plot_target_time = t0 + pd.Timedelta(minutes=int(round(T_up * 60)))
        target_note = (
            "Orario picco non disponibile dalla propagazione monte-valle: "
            "applicata la fusione sul solo livello all'orario del modello locale."
        )

    if w <= 1e-6:
        info = {
            "applied": True,
            "weight_used": 0.0,
            "auto_weight": auto_w,
            "auto_weight_reason": auto_reason,
            "fused_level_m": round(auto_pk_val, 2),
            "fused_time": t0 + pd.Timedelta(minutes=int(round(auto_T * 60.0))),
            "target_level_m": round(y_up, 2),
            "target_time_raw": t_up,
            "target_time_plot": plot_target_time,
            "time_constrained": bool(time_constrained),
            "beyond_horizon": False,
            "beyond_6h": False,
            "target_lead_min": int(round(auto_T * 60.0)),
            "stato": upstream_target.get("stato", "Stimato"),
            "stazioni_guida": upstream_target.get("stazioni_guida", "Propagazione Monte-Valle"),
            "note": target_note,
        }
        return base_levels.copy(), info

    y_fused = w * y_up + (1.0 - w) * auto_pk_val
    T_fused = (w * T_up + (1.0 - w) * auto_T) if time_constrained else auto_T

    rem_h = max(0.5, float(HORIZON_HOURS) - auto_T)
    base_drop_rate = max(0.0, float(base_levels[auto_pk_idx] - base_levels[-1])) / rem_h
    r_phys = max(0.16, 0.042 * max(y_fused, y0))
    r_max = float(np.clip(0.5 * base_drop_rate + 0.5 * r_phys, 0.14, max(0.32, 0.055 * max(y_fused, y0))))
    tau_r = 1.15
    tau_d = 7.50
    tau_c = (tau_r * tau_d) / (tau_r + tau_d)

    if T_fused <= 0.0:
        s = DT_HOURS
        v_start = min(0.0, v_eff)
        rec_int = tau_d * (1.0 - np.exp(-s / tau_d)) - tau_c * (1.0 - np.exp(-s / tau_c))
        y_guide = y0 + v_start * tau_r * (1.0 - np.exp(-s / tau_r)) - r_max * rec_int
    else:
        dy = y_fused - y0
        if dy >= 0.0:
            v_init = float(np.clip(v_eff, 0.0, 2.4 * dy / max(T_fused, 0.25)))
        else:
            v_init = float(np.clip(v_eff, 2.4 * dy / max(T_fused, 0.25), 0.0))

        u = np.clip(DT_HOURS / T_fused, 0.0, 1.0)
        h00 = 2.0 * (u ** 3) - 3.0 * (u ** 2) + 1.0
        h10 = (u ** 3) - 2.0 * (u ** 2) + u
        h01 = -2.0 * (u ** 3) + 3.0 * (u ** 2)
        y_rise = h00 * y0 + h10 * (T_fused * v_init) + h01 * y_fused

        s = np.maximum(0.0, DT_HOURS - T_fused)
        rec_int = tau_d * (1.0 - np.exp(-s / tau_d)) - tau_c * (1.0 - np.exp(-s / tau_c))
        y_rec = y_fused - r_max * rec_int

        y_guide = np.where(DT_HOURS <= T_fused, y_rise, y_rec)

    if w < 0.20:
        alpha_w = w / 0.20
        y_const = alpha_w * y_guide + (1.0 - alpha_w) * base_levels
    else:
        y_const = y_guide

    y_const = np.maximum(0.0, y_const)

    beyond_h = bool(time_constrained and T_up > float(HORIZON_HOURS))
    info = {
        "applied": True,
        "weight_used": round(w, 2),
        "auto_weight": auto_w,
        "auto_weight_reason": auto_reason,
        "fused_level_m": round(float(y_fused), 2),
        "fused_time": t0 + pd.Timedelta(minutes=int(round(T_fused * 60.0))),
        "target_level_m": round(y_up, 2),
        "target_time_raw": t_up,
        "target_time_plot": plot_target_time,
        "time_constrained": bool(time_constrained),
        "beyond_horizon": beyond_h,
        "beyond_6h": beyond_h,
        "target_lead_min": int(round(T_fused * 60.0)),
        "stato": upstream_target.get("stato", "Stimato"),
        "stazioni_guida": upstream_target.get("stazioni_guida", "Propagazione Monte-Valle"),
        "note": target_note,
    }
    return y_const, info


def predict_univariate_10h(
    bundle: dict,
    target_station: str,
    recent_series: pd.Series,
    upstream_peak_target: Optional[dict] = None,
    upstream_weight: Optional[float] = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Previsione UNIVARIATA a 10 ore (40 passi da 15 minuti) a partire dalla serie
    storica recente (minimo 4 valori, consigliati 6-12) della stazione scelta.
    """
    if target_station not in bundle["targets"]:
        raise ValueError(f"Stazione non supportata: {target_station}")

    s = pd.to_numeric(recent_series, errors="coerce").dropna().sort_index()
    if len(s) < 4:
        raise ValueError("Inserire almeno 4 valori numerici validi (consigliati 6–12 valori a passo 15 minuti).")

    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="15min")
    s_reg = s.reindex(full_idx).interpolate(method="time", limit=4).dropna()
    if len(s_reg) < 4:
        raise ValueError("Servono almeno 4 intervalli validi a passo 15 minuti.")

    pack = bundle["targets"][target_station]
    params = pack["params"]
    res_weight = float(params.get("res_weight", 0.40))
    z_clip = float(params.get("z_clip", 2.5))

    vals = s_reg.to_numpy(dtype=float)
    t0 = s_reg.index[-1]
    y0, v0, a0, v1h = fit_local_kinematics(vals)

    # 1. Baseline fisica: integrazione cinematica con laminazione golenale dinamica
    kin_levels = inertial_damped_extrapolation(y0, v0, a0, v1h, params)
    kin_deltas = kin_levels - y0

    # 2. Correzione residua Ridge su feature adimensionali con z-score clipping
    feat_vec = _extract_single_row_features(vals, len(vals) - 1, params)
    X_row = pd.DataFrame([feat_vec], columns=pack["feature_cols"])
    X_sc = np.clip(pack["scaler"].transform(X_row), -z_clip, z_clip)
    res_deltas = np.array([res_weight * float(pack["models"][h].predict(X_sc)[0]) for h in HORIZONS], dtype=float)

    # Combinazione fisica + residuo appreso + smoothing Savitzky-Golay ancorato a t0
    comb_deltas = kin_deltas + res_deltas
    sm_deltas = _smooth_deltas(comb_deltas)
    autonomous_levels = np.maximum(0.0, y0 + sm_deltas)

    constraint_info: dict = {"applied": False}
    if upstream_peak_target is not None and upstream_peak_target.get("level_m") is not None:
        pred_levels, constraint_info = apply_upstream_peak_constraint(
            t0=t0,
            y0=y0,
            v0=v0,
            v1h=v1h,
            base_levels=autonomous_levels,
            upstream_target=upstream_peak_target,
            upstream_weight=upstream_weight,
            n_local_obs=int(len(s_reg)),
        )
    else:
        pred_levels = autonomous_levels

    parab_levels = simple_damped_parabola(y0, v0, a0)

    hw_arr = np.array([BAND_HALFWIDTH_BY_H[h] for h in HORIZONS], dtype=float)
    band_min = np.maximum(0.0, pred_levels - hw_arr)
    band_max = pred_levels + hw_arr

    future_times = [t0 + pd.Timedelta(minutes=h * STEP_MINUTES) for h in HORIZONS]
    forecast_df = pd.DataFrame(
        {
            "livello_previsto_m": np.round(pred_levels, 2),
            "livello_autonomo_m": np.round(autonomous_levels, 2),
            "banda_min_m": np.round(band_min, 2),
            "banda_max_m": np.round(band_max, 2),
            "semiampiezza_m": np.round(hw_arr, 2),
            "parabola_semplice_m": np.round(parab_levels, 2),
            "orizzonte_min": [h * STEP_MINUTES for h in HORIZONS],
        },
        index=pd.DatetimeIndex(future_times, name="timestamp"),
    )

    pred_max = float(np.max(pred_levels))
    if constraint_info.get("applied") and float(constraint_info.get("weight_used", 0.0)) >= 0.20:
        peak_idx = int(np.argmax(pred_levels))
    else:
        peak_idx = int(np.argmax(pred_levels >= pred_max - 0.01))
    peak_val = float(pred_levels[peak_idx])
    peak_time = future_times[peak_idx]
    peak_hw = float(hw_arr[peak_idx])
    peak_min = float(band_min[peak_idx])
    peak_max = float(band_max[peak_idx])

    auto_max = float(np.max(autonomous_levels))
    auto_pk_idx = int(np.argmax(autonomous_levels >= auto_max - 0.01))
    auto_pk_val = float(autonomous_levels[auto_pk_idx])

    parab_max = float(np.max(parab_levels))
    parab_pk_idx = int(np.argmax(parab_levels >= parab_max - 0.01))
    parab_pk_val = float(parab_levels[parab_pk_idx])
    delay_vs_parab_min = (peak_idx - parab_pk_idx) * STEP_MINUTES
    delta_vs_parab_m = peak_val - parab_pk_val

    if peak_val >= y0 + 0.05:
        if peak_idx == len(pred_levels) - 1:
            phase = "In crescita continua (colmo possibile oltre +10h)"
        elif peak_idx <= 3:
            phase = "Picco imminente (entro 1 ora)"
        elif a0 > 0.08:
            phase = "Fase di salita in accelerazione"
        else:
            phase = "Onda in crescita verso il picco"
    else:
        phase = "Fase di esaurimento / picco già transitato"

    lead_min = int(round((peak_time - t0).total_seconds() / 60.0))

    summary = {
        "target_station": target_station,
        "n_obs_used": int(len(s_reg)),
        "last_obs_time": t0,
        "last_obs_level_m": round(y0, 2),
        "velocity_m_per_h": round(v0, 2),
        "acceleration_m_per_h2": round(a0, 2),
        "forecast_peak_m": round(peak_val, 2),
        "forecast_peak_min_m": round(peak_min, 2),
        "forecast_peak_max_m": round(peak_max, 2),
        "forecast_peak_hw_m": round(peak_hw, 2),
        "forecast_peak_time": peak_time,
        "forecast_peak_lead_min": lead_min,
        "delta_to_peak_m": round(peak_val - y0, 2),
        "autonomous_peak_m": round(auto_pk_val, 2),
        "delta_vs_autonomous_m": round(peak_val - auto_pk_val, 2),
        "baseline_parabola_peak_m": round(parab_pk_val, 2),
        "delta_peak_vs_parabola_m": round(delta_vs_parab_m, 2),
        "delay_vs_parabola_min": int(delay_vs_parab_min),
        "upstream_constraint": constraint_info,
        "phase": phase,
    }
    return forecast_df, summary


# Alias di retrocompatibilità
predict_univariate_6h = predict_univariate_10h


def main() -> None:
    files = discover_arpae_csv_files(BASE_DIR)
    print(f"File storici Arpae-SIMC rilevati dinamicamente ({len(files)}): {[p.name for p in files]}")
    print(f"Addestramento modello UNIVARIATO 10 ore ({', '.join(TARGET_STATIONS)})...")
    _, metrics = train_and_evaluate(base_dir=BASE_DIR)

    print("\n" + "=" * 96)
    print(
        f"CALIBRAZIONE MODELLO UNIVARIATO 10 ORE FIUME SANTERNO SU {metrics['n_events']} EVENTI STORICI: "
        f"{', '.join(metrics['event_names'])}"
    )
    print("=" * 96)
    print(
        f"Banda di confidenza: +1h ±{BAND_HALFWIDTH_BY_H[4]:.2f}m | +2h ±{BAND_HALFWIDTH_BY_H[8]:.2f}m | "
        f"+6h ±{BAND_HALFWIDTH_BY_H[24]:.2f}m | +10h ±{BAND_HALFWIDTH_BY_H[40]:.2f}m"
    )

    for target in TARGET_STATIONS:
        m = metrics[target]
        print(
            f"\n>>> {target} | LOEO RMSE +1h:{m['rmse_1h']:.2f}m +2h:{m['rmse_2h']:.2f}m +4h:{m['rmse_4h']:.2f}m "
            f"+6h:{m['rmse_6h']:.2f}m +8h:{m['rmse_8h']:.2f}m +10h:{m['rmse_10h']:.2f}m | "
            f"Media correzione vs parabola: {m['mean_lift_vs_parabola_m']:+.2f}m, {m['mean_delay_vs_parabola_min']:+d} min"
        )
        for r in m["calibration_tests"]:
            print(
                f"  {r['evento']:14s} ({r['finestra']:13s}) | Reale={r['picco_reale_m']:5.2f}m | "
                f"Prev={r['picco_previsto_m']:5.2f}m (err {r['errore_cm']:+4d} cm, dt {r['errore_orario_min']:+4d}m) | "
                f"vs Parabola ({r['parabola_semplice_m']:5.2f}m): {r['delta_vs_parabola_m']:+.2f}m, {r['ritardo_vs_parabola_min']:+d} min"
            )

    print(f"\nSalvato in: {MODEL_PATH.name} | Metriche: {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
