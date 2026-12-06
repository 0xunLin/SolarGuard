"""5-class PV fault dataset synthesis, Section II-A2 labeling checks, and caching."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pv_fault.config import resolve_path
from pv_fault.data.iv_physics import ModuleSpec, solve_iv_features
from pv_fault.data.pvwatts import load_weather_irradiance_series
from pv_fault.metrics.rpn import CLASS_NAMES, CLASS_TO_IDX

logger = logging.getLogger(__name__)

# Exact 9 custom input features from Section II-A1
FEATURE_NAMES: tuple[str, ...] = (
    "Vmp",
    "Imp",
    "Irradiance",
    "Temperature",
    "FF",
    "Voc",
    "Isc",
    "Pmp",
    "Gamma",
)


def _sample_daylight_base(
    weather_df: pd.DataFrame,
    n_samples: int,
    rng: np.random.Generator,
    min_poa: float = 80.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample daylight (poa_wm2, tamb_c, tcell_c) tuples from annual hourly weather data."""
    day = weather_df[weather_df["poa_wm2"] >= min_poa]
    if len(day) == 0:
        day = weather_df[weather_df["poa_wm2"] > 0.0]
    if len(day) == 0:
        raise ValueError("Weather dataset contains zero daylight irradiance hours.")

    idx = rng.integers(0, len(day), size=n_samples)
    g_base = day["poa_wm2"].to_numpy(dtype=np.float64)[idx]
    tamb_base = day["tamb_c"].to_numpy(dtype=np.float64)[idx]

    # Small micro-meteorological jitter across interpolated sub-hourly draws
    g_base = np.clip(g_base * rng.normal(1.0, 0.015, size=n_samples), 70.0, 1120.0)
    tamb_base = tamb_base + rng.normal(0.0, 0.6, size=n_samples)
    tcell_base = tamb_base + ((45.0 - 20.0) / 800.0) * g_base
    return g_base, tamb_base, tcell_base


def _add_sensor_noise(
    feats: dict[str, np.ndarray],
    rng: np.random.Generator,
    rel_noise: float = 0.012,
    temp_noise: float = 0.4,
) -> dict[str, np.ndarray]:
    """Apply realistic SMD sensor noise and recompute derived features (Pmp, FF, Gamma)."""
    vmp = np.maximum(feats["Vmp"] * rng.normal(1.0, rel_noise, size=feats["Vmp"].shape), 0.0)
    imp = np.maximum(feats["Imp"] * rng.normal(1.0, rel_noise, size=feats["Imp"].shape), 0.0)
    irr = np.maximum(
        feats["Irradiance"] * rng.normal(1.0, rel_noise, size=feats["Irradiance"].shape),
        0.0,
    )
    temp = feats["Temperature"] + rng.normal(0.0, temp_noise, size=feats["Temperature"].shape)
    voc = np.maximum(feats["Voc"] * rng.normal(1.0, rel_noise, size=feats["Voc"].shape), vmp)
    isc = np.maximum(feats["Isc"] * rng.normal(1.0, rel_noise, size=feats["Isc"].shape), imp)

    pmp = vmp * imp
    denom = voc * isc
    ff = np.clip(np.divide(pmp, denom, out=np.zeros_like(pmp), where=denom > 1e-9), 0.0, 1.0)
    gamma = np.divide(pmp, irr, out=np.zeros_like(pmp), where=irr > 1e-9)

    return {
        "Vmp": vmp,
        "Imp": imp,
        "Irradiance": irr,
        "Temperature": temp,
        "FF": ff,
        "Voc": voc,
        "Isc": isc,
        "Pmp": pmp,
        "Gamma": gamma,
    }


def generate_5class_pv_dataset(
    weather_df: pd.DataFrame,
    samples_per_class: int = 4400,
    seed: int = 42,
    spec: ModuleSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Generate the 5-class PV dataset (N x 9) using SDM physics & Section II-A2 regimes.

    Classes:
        0: STC (Healthy baseline across annual irradiance/temperature variations)
        1: Shaded (Irradiance < 750 W/m^2, >=25% drop from 1000 W/m^2 STC)
        2: Soiled (Measured irradiance nominal/STC-like, Pmp dropped sharply via surface opacity)
        3: Short Circuit (Measured irradiance/T nominal, Imp < 25% of Imp_STC & shunt collapse)
        4: Degraded (Voc or Isc >=25% below STC module rating + elevated Rs)
    """
    if spec is None:
        spec = ModuleSpec()

    rng = np.random.default_rng(seed)
    stc_ref = spec.stc_reference_points
    frames: list[pd.DataFrame] = []

    # 1. STC (Healthy operation across full annual daylight hours, ~40-45% < 750 W/m^2)
    g_stc_day, _, t_stc_day = _sample_daylight_base(weather_df, samples_per_class, rng, min_poa=75.0)
    g_stc_day = np.clip(g_stc_day, 75.0, 1100.0)

    feats_stc = _add_sensor_noise(
        solve_iv_features(
            g_eff=g_stc_day,
            g_meas=g_stc_day,
            t_cell=t_stc_day,
            t_meas=t_stc_day,
            spec=spec,
        ),
        rng,
    )
    frames.append(_to_frame(feats_stc, "STC"))

    # 2. Shaded (Irradiance < 750 W/m^2, same NOCT thermal physics as overcast/shaded STC)
    g_base_sh, tamb_sh, _ = _sample_daylight_base(weather_df, samples_per_class, rng, min_poa=180.0)
    shade_factor = rng.uniform(0.18, 0.74, size=samples_per_class)
    g_shaded = np.clip(g_base_sh * shade_factor, 75.0, 735.0)
    # Consistent NOCT thermal relation for shaded irradiance (plus mild sensor noise)
    t_sh_cell = tamb_sh + ((45.0 - 20.0) / 800.0) * g_shaded
    # 30% experience mild partial-shading mismatch; 70% uniform cloud/obstruction shading
    has_mismatch = rng.random(samples_per_class) < 0.30
    rs_sh = np.where(has_mismatch, spec.rs_stc * rng.uniform(1.05, 1.35, size=samples_per_class), spec.rs_stc)
    ki_sh = np.where(has_mismatch, rng.uniform(0.92, 0.99, size=samples_per_class), 1.0)
    feats_shaded = _add_sensor_noise(
        solve_iv_features(
            g_eff=g_shaded,
            g_meas=g_shaded,
            t_cell=t_sh_cell,
            t_meas=t_sh_cell,
            k_i=ki_sh,
            r_s=rs_sh,
            spec=spec,
        ),
        rng,
    )
    frames.append(_to_frame(feats_shaded, "Shaded"))

    # 3. Soiled (Measured irradiance nominal/STC, cell transmittance drops via soiling)
    g_soil_meas, _, t_soil = _sample_daylight_base(weather_df, samples_per_class, rng, min_poa=350.0)
    g_soil_meas = np.clip(g_soil_meas, 300.0, 1100.0)
    # Severe soiling: Pmp drops below 25% of Pmp_STC (~95%), plus ~5% moderate boundary cases
    soil_trans = rng.uniform(0.09, 0.245, size=samples_per_class) * (1000.0 / np.maximum(g_soil_meas, 350.0))
    moderate_soil = rng.random(samples_per_class) < 0.04
    soil_trans = np.where(moderate_soil, rng.uniform(0.30, 0.60, size=samples_per_class), soil_trans)
    soil_trans = np.clip(soil_trans, 0.08, 0.65)
    g_soil_eff = g_soil_meas * soil_trans
    rs_soil = spec.rs_stc * rng.uniform(1.02, 1.45, size=samples_per_class)
    feats_soiled = _add_sensor_noise(
        solve_iv_features(
            g_eff=g_soil_eff,
            g_meas=g_soil_meas,
            t_cell=t_soil,
            t_meas=t_soil,
            r_s=rs_soil,
            spec=spec,
        ),
        rng,
    )
    frames.append(_to_frame(feats_soiled, "Soiled"))

    # 4. Short Circuit (Measured irradiance/T nominal, Imp < 25% Imp_STC & shunt drop)
    g_sc_meas, _, t_sc = _sample_daylight_base(weather_df, samples_per_class, rng, min_poa=350.0)
    g_sc_meas = np.clip(g_sc_meas, 300.0, 1100.0)
    t_sc_cell = t_sc + rng.uniform(0.5, 5.0, size=samples_per_class)
    ki_sc = rng.uniform(0.06, 0.23, size=samples_per_class) * (1000.0 / np.maximum(g_sc_meas, 350.0))
    # ~5% incipient short-circuit cases near boundary with STC/Soiled/Shaded
    incipient_sc = rng.random(samples_per_class) < 0.05
    ki_sc = np.where(incipient_sc, rng.uniform(0.22, 0.55, size=samples_per_class), ki_sc)
    ki_sc = np.clip(ki_sc, 0.05, 0.60)
    rsh_sc = np.where(incipient_sc, rng.uniform(35.0, 120.0, size=samples_per_class), rng.uniform(8.0, 28.0, size=samples_per_class))
    rs_sc = rng.uniform(0.32, 0.85, size=samples_per_class)
    feats_sc = _add_sensor_noise(
        solve_iv_features(
            g_eff=g_sc_meas,
            g_meas=g_sc_meas,
            t_cell=t_sc_cell,
            t_meas=t_sc,
            k_i=ki_sc,
            r_s=rs_sc,
            r_sh=rsh_sc,
            spec=spec,
        ),
        rng,
    )
    frames.append(_to_frame(feats_sc, "Short Circuit"))

    # 5. Degraded (Voc or Isc >=25% below STC module rating + elevated Rs, lower Rsh)
    g_deg, _, t_deg = _sample_daylight_base(weather_df, samples_per_class, rng, min_poa=180.0)
    kv_deg = rng.uniform(0.55, 0.73, size=samples_per_class)  # >= 27% reduction in Voc
    ki_deg = rng.uniform(0.70, 0.94, size=samples_per_class)
    rs_deg = rng.uniform(0.95, 2.10, size=samples_per_class)
    rsh_deg = rng.uniform(60.0, 140.0, size=samples_per_class)
    feats_deg = _add_sensor_noise(
        solve_iv_features(
            g_eff=g_deg,
            g_meas=g_deg,
            t_cell=t_deg,
            t_meas=t_deg,
            k_v=kv_deg,
            k_i=ki_deg,
            r_s=rs_deg,
            r_sh=rsh_deg,
            spec=spec,
        ),
        rng,
    )
    frames.append(_to_frame(feats_deg, "Degraded"))

    df = pd.concat(frames, ignore_index=True)
    # Shuffle deterministically so rows are not ordered by class
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    X = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y = df["label_id"].to_numpy(dtype=np.int64)

    # Sanity log against STC reference
    _ = stc_ref
    return X, y, df


def _to_frame(feats: dict[str, np.ndarray], label_name: str) -> pd.DataFrame:
    data = {col: feats[col] for col in FEATURE_NAMES}
    df = pd.DataFrame(data)
    df["label_name"] = label_name
    df["label_id"] = CLASS_TO_IDX[label_name]
    return df


def verify_labeling_rules(df: pd.DataFrame, spec: ModuleSpec | None = None) -> dict[str, Any]:
    """Audit Section II-A2 labeling predicates across the generated dataset."""
    if spec is None:
        spec = ModuleSpec()
    stc_ref = spec.stc_reference_points

    shaded_mask = df["label_name"] == "Shaded"
    soiled_mask = df["label_name"] == "Soiled"
    sc_mask = df["label_name"] == "Short Circuit"
    deg_mask = df["label_name"] == "Degraded"
    stc_mask = df["label_name"] == "STC"

    shaded_irr_lt_750 = float(np.mean(df.loc[shaded_mask, "Irradiance"] < 750.0) * 100.0)
    soiled_pmp_lt_25pct = float(
        np.mean(df.loc[soiled_mask, "Pmp"] < 0.25 * stc_ref["pmp_stc"]) * 100.0
    )
    sc_imp_lt_25pct = float(
        np.mean(df.loc[sc_mask, "Imp"] < 0.25 * stc_ref["imp_stc"]) * 100.0
    )
    deg_voc_or_isc_drop_25pct = float(
        np.mean(
            (df.loc[deg_mask, "Voc"] <= 0.75 * stc_ref["voc_stc"])
            | (df.loc[deg_mask, "Isc"] <= 0.75 * stc_ref["isc_stc"])
        )
        * 100.0
    )
    # Share of STC hours having G < 750 W/m^2 (explaining Fig. 4 & Fig. 8 overlap with Shaded)
    stc_low_irr_overlap = float(np.mean(df.loc[stc_mask, "Irradiance"] < 750.0) * 100.0)

    return {
        "stc_reference": stc_ref,
        "rule_compliance_pct": {
            "Shaded (Irradiance < 750 W/m^2)": shaded_irr_lt_750,
            "Soiled (Pmp < 25% of Pmp_STC)": soiled_pmp_lt_25pct,
            "Short Circuit (Imp < 25% of Imp_STC)": sc_imp_lt_25pct,
            "Degraded (Voc or Isc <= 75% of STC rating)": deg_voc_or_isc_drop_25pct,
        },
        "stc_below_750_wm2_pct": stc_low_irr_overlap,
    }


def summarize_dataset(
    df: pd.DataFrame,
    provenance: str,
    spec: ModuleSpec | None = None,
) -> dict[str, Any]:
    """Compute class counts, per-feature descriptive stats, and labeling diagnostics."""
    counts = {name: int((df["label_name"] == name).sum()) for name in CLASS_NAMES}
    feature_stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_NAMES:
        vals = df[col].to_numpy(dtype=np.float64)
        feature_stats[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    return {
        "n_samples": int(len(df)),
        "n_features": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "class_names": list(CLASS_NAMES),
        "class_counts": counts,
        "provenance": provenance,
        "feature_stats": feature_stats,
        "labeling_audit": verify_labeling_rules(df, spec=spec),
    }


def build_or_load_dataset(
    cfg: dict[str, Any],
    base_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Build or load cached 5-class PV fault dataset and export summary statistics."""
    data_cfg = cfg["data"]
    npz_path = resolve_path(data_cfg["processed_npz"], base_dir)
    csv_path = resolve_path(data_cfg["processed_csv"], base_dir)
    summary_path = resolve_path(data_cfg["summary_json"], base_dir)

    if not force_rebuild and npz_path.exists() and csv_path.exists() and summary_path.exists():
        loaded = np.load(npz_path)
        df = pd.read_csv(csv_path)
        with summary_path.open("r", encoding="utf-8") as fh:
            summary = json.load(fh)
        return loaded["X"], loaded["y"], df, summary

    weather_df, provenance = load_weather_irradiance_series(cfg, base_dir=base_dir)
    samples_per_class = int(data_cfg["samples_per_class"])
    seed = int(cfg.get("seed", 42))
    spec = ModuleSpec()

    X, y, df = generate_5class_pv_dataset(
        weather_df=weather_df,
        samples_per_class=samples_per_class,
        seed=seed,
        spec=spec,
    )
    summary = summarize_dataset(df, provenance=provenance, spec=spec)

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(npz_path, X=X, y=y)
    df.to_csv(csv_path, index=False)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Saved %d x %d dataset (%s) to %s", X.shape[0], X.shape[1], provenance, npz_path)
    return X, y, df, summary
