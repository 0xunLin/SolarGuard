"""NREL PVWatts v8 API client with local caching and offline TMY3-style fallback."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


class MissingNRELAPIKeyError(RuntimeError):
    """Raised when live NREL PVWatts API is requested without NREL_API_KEY."""


def fetch_pvwatts_v8(
    api_key: str,
    endpoint: str = "https://developer.nlr.gov/api/pvwatts/v8.json",
    lat: float = 33.4255,
    lon: float = -111.9400,
    system_capacity: float = 1.0,
    azimuth: float = 180.0,
    tilt: float = 33.0,
    array_type: int = 1,
    module_type: int = 0,
    losses: float = 14.0,
    timeframe: str = "hourly",
    timeout_sec: int = 30,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fetch hourly solar irradiance, cell temperature, and DC output from PVWatts v8."""
    if not api_key or not api_key.strip():
        raise MissingNRELAPIKeyError(
            "NREL_API_KEY environment variable is not set. "
            "Export NREL_API_KEY=<your_key> (https://developer.nrel.gov/signup/) "
            "or run with data.source='synthetic' / 'auto' for deterministic offline TMY mode."
        )

    params = {
        "api_key": api_key.strip(),
        "lat": lat,
        "lon": lon,
        "system_capacity": system_capacity,
        "azimuth": azimuth,
        "tilt": tilt,
        "array_type": array_type,
        "module_type": module_type,
        "losses": losses,
        "timeframe": timeframe,
    }
    resp = requests.get(endpoint, params=params, timeout=timeout_sec)
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()

    if payload.get("errors"):
        raise RuntimeError(f"PVWatts API returned errors: {payload['errors']}")
    if "outputs" not in payload or "poa" not in payload["outputs"]:
        raise RuntimeError("Unexpected PVWatts v8 payload structure: missing outputs.poa")

    if cache_path is not None:
        cpath = Path(cache_path)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        with cpath.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    return payload


def pvwatts_payload_to_dataframe(payload: dict[str, Any], year: int = 2006) -> pd.DataFrame:
    """Convert PVWatts v8 JSON outputs to an 8760-row hourly DataFrame."""
    outputs = payload["outputs"]
    n_hours = len(outputs["poa"])
    timestamps = pd.date_range(start=f"{year}-01-01 00:00:00", periods=n_hours, freq="h")
    poa = np.asarray(outputs["poa"], dtype=np.float64)
    tamb = np.asarray(outputs.get("tamb", np.full(n_hours, 25.0)), dtype=np.float64)
    tcell = np.asarray(
        outputs.get("tcell", tamb + (45.0 - 20.0) / 800.0 * poa),
        dtype=np.float64,
    )
    dc = np.asarray(outputs.get("dc", np.zeros(n_hours)), dtype=np.float64)
    ac = np.asarray(outputs.get("ac", np.zeros(n_hours)), dtype=np.float64)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "poa_wm2": poa,
            "tamb_c": tamb,
            "tcell_c": tcell,
            "dc_w": dc,
            "ac_w": ac,
        }
    )


def generate_tmy_hourly_series(
    seed: int = 42,
    lat: float = 33.4255,
    tilt: float = 33.0,
    year: int = 2006,
) -> pd.DataFrame:
    """Generate a deterministic 8760-hour TMY3-style meteorological dataset.

    Models solar declination, hour angle, tilted clear-sky POA irradiance,
    stochastic cloud transmittance (Arizona desert semi-arid distribution),
    seasonal/diurnal ambient temperature, and NOCT cell temperature.
    """
    rng = np.random.default_rng(seed)
    n_hours = 8760
    timestamps = pd.date_range(start=f"{year}-01-01 00:00:00", periods=n_hours, freq="h")
    hours = np.arange(n_hours, dtype=np.float64)
    day_of_year = np.floor(hours / 24.0) + 1.0
    hour_of_day = hours % 24.0

    # Solar geometry
    lat_rad = np.deg2rad(lat)
    tilt_rad = np.deg2rad(tilt)
    declination = np.deg2rad(23.45 * np.sin(np.deg2rad(360.0 * (284.0 + day_of_year) / 365.0)))
    hour_angle = np.deg2rad(15.0 * (hour_of_day - 12.0))

    cos_zenith = (
        np.sin(lat_rad) * np.sin(declination)
        + np.cos(lat_rad) * np.cos(declination) * np.cos(hour_angle)
    )
    cos_inc = (
        np.sin(lat_rad - tilt_rad) * np.sin(declination)
        + np.cos(lat_rad - tilt_rad) * np.cos(declination) * np.cos(hour_angle)
    )

    daytime = cos_zenith > 0.02
    air_mass = np.where(daytime, 1.0 / np.maximum(cos_zenith, 0.05), 40.0)
    clear_sky_beam = np.where(daytime, 1080.0 * (0.76 ** (air_mass ** 0.678)), 0.0)
    clear_sky_poa = np.where(
        daytime,
        clear_sky_beam * np.maximum(cos_inc, 0.0) / np.maximum(cos_zenith, 0.15)
        + 95.0 * np.maximum(cos_zenith, 0.0),
        0.0,
    )
    clear_sky_poa = np.clip(clear_sky_poa, 0.0, 1150.0)

    # Smooth AR(1)-filtered cloud cover index (mostly sunny Phoenix/Tempe climate + occasional clouds)
    z = rng.normal(0.0, 1.0, size=n_hours)
    ar = np.zeros(n_hours, dtype=np.float64)
    for i in range(1, n_hours):
        ar[i] = 0.78 * ar[i - 1] + 0.62 * z[i]
    # Map AR process into transmittance mostly in [0.85, 1.0], occasionally dipping to [0.25, 0.8]
    raw_kt = 0.94 + 0.12 * ar
    cloud_events = rng.random(n_hours) < 0.14
    raw_kt = np.where(cloud_events, rng.uniform(0.28, 0.78, size=n_hours), raw_kt)
    kt = np.clip(raw_kt, 0.22, 1.03)

    poa_wm2 = np.where(daytime, clear_sky_poa * kt, 0.0)

    # Ambient temperature: Phoenix/Tempe seasonal cycle (13C winter avg -> 34C summer avg) + diurnal wave
    seasonal_mean = 23.5 - 10.5 * np.cos(2.0 * np.pi * (day_of_year - 20.0) / 365.0)
    diurnal_swing = 7.5 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)
    tamb_c = seasonal_mean + diurnal_swing + rng.normal(0.0, 1.5, size=n_hours)

    # NOCT cell temperature model (NOCT = 45C)
    tcell_c = tamb_c + ((45.0 - 20.0) / 800.0) * poa_wm2
    dc_w = poa_wm2 * (1.0 - 0.004 * (tcell_c - 25.0)) * 0.86

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "poa_wm2": poa_wm2,
            "tamb_c": tamb_c,
            "tcell_c": tcell_c,
            "dc_w": np.maximum(dc_w, 0.0),
            "ac_w": np.maximum(dc_w * 0.96, 0.0),
        }
    )


def load_weather_irradiance_series(
    cfg: dict[str, Any],
    base_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load PVWatts v8 data (cached or live) or fall back to deterministic TMY generator.

    Returns (hourly_dataframe, provenance_label).
    """
    data_cfg = cfg["data"]
    pv_cfg = data_cfg["pvwatts"]
    source = str(data_cfg.get("source", "auto")).lower()
    seed = int(cfg.get("seed", 42))

    cache_file = Path(pv_cfg["cache_file"])
    if not cache_file.is_absolute() and base_dir is not None:
        cache_file = Path(base_dir) / cache_file

    api_key = os.environ.get("NREL_API_KEY", "").strip()

    if source == "synthetic":
        df = generate_tmy_hourly_series(
            seed=seed,
            lat=float(pv_cfg["lat"]),
            tilt=float(pv_cfg["tilt"]),
        )
        return df, "synthetic_tmy_offline"

    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return pvwatts_payload_to_dataframe(payload), f"pvwatts_v8_cache:{cache_file}"

    if source == "pvwatts":
        payload = fetch_pvwatts_v8(
            api_key=api_key,
            endpoint=pv_cfg["endpoint"],
            lat=float(pv_cfg["lat"]),
            lon=float(pv_cfg["lon"]),
            system_capacity=float(pv_cfg["system_capacity"]),
            azimuth=float(pv_cfg["azimuth"]),
            tilt=float(pv_cfg["tilt"]),
            array_type=int(pv_cfg["array_type"]),
            module_type=int(pv_cfg["module_type"]),
            losses=float(pv_cfg["losses"]),
            timeframe=pv_cfg["timeframe"],
            timeout_sec=int(pv_cfg.get("timeout_sec", 30)),
            cache_path=cache_file,
        )
        return pvwatts_payload_to_dataframe(payload), "pvwatts_v8_api"

    # source == "auto"
    if api_key:
        try:
            payload = fetch_pvwatts_v8(
                api_key=api_key,
                endpoint=pv_cfg["endpoint"],
                lat=float(pv_cfg["lat"]),
                lon=float(pv_cfg["lon"]),
                system_capacity=float(pv_cfg["system_capacity"]),
                azimuth=float(pv_cfg["azimuth"]),
                tilt=float(pv_cfg["tilt"]),
                array_type=int(pv_cfg["array_type"]),
                module_type=int(pv_cfg["module_type"]),
                losses=float(pv_cfg["losses"]),
                timeframe=pv_cfg["timeframe"],
                timeout_sec=int(pv_cfg.get("timeout_sec", 30)),
                cache_path=cache_file,
            )
            return pvwatts_payload_to_dataframe(payload), "pvwatts_v8_api"
        except Exception:
            pass

    df = generate_tmy_hourly_series(
        seed=seed,
        lat=float(pv_cfg["lat"]),
        tilt=float(pv_cfg["tilt"]),
    )
    return df, "synthetic_tmy_offline_fallback"
