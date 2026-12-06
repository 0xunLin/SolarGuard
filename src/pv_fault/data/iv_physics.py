"""Vectorized Single-Diode Model (SDM) I-V curve solver for PV feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModuleSpec:
    """Reference 60-cell crystalline-Si PV module parameters at STC (1000 W/m^2, 25 C)."""

    isc_stc: float = 8.80
    voc_stc: float = 37.60
    n_cells: int = 60
    ideality: float = 1.25
    rs_stc: float = 0.28
    rsh_stc: float = 250.0
    alpha_isc: float = 0.0045  # A / degC
    beta_voc: float = -0.120  # V / degC

    @property
    def stc_reference_points(self) -> dict[str, float]:
        """Return nominal STC operating points derived by the SDM solver."""
        feats = solve_iv_features(
            g_eff=np.array([1000.0]),
            g_meas=np.array([1000.0]),
            t_cell=np.array([25.0]),
            t_meas=np.array([25.0]),
            spec=self,
        )
        return {
            "vmp_stc": float(feats["Vmp"][0]),
            "imp_stc": float(feats["Imp"][0]),
            "ff_stc": float(feats["FF"][0]),
            "voc_stc": float(feats["Voc"][0]),
            "isc_stc": float(feats["Isc"][0]),
            "pmp_stc": float(feats["Pmp"][0]),
            "gamma_stc": float(feats["Gamma"][0]),
        }


def solve_iv_features(
    g_eff: np.ndarray,
    g_meas: np.ndarray,
    t_cell: np.ndarray,
    t_meas: np.ndarray | None = None,
    k_v: np.ndarray | float = 1.0,
    k_i: np.ndarray | float = 1.0,
    r_s: np.ndarray | float | None = None,
    r_sh: np.ndarray | float | None = None,
    spec: ModuleSpec | None = None,
    n_voltage_grid: int = 160,
    newton_iters: int = 12,
) -> dict[str, np.ndarray]:
    """Compute the 9 custom PV features by vectorized Single-Diode Model I-V curve solving.

    Args:
        g_eff: Effective irradiance reaching the PV cells (W/m^2).
        g_meas: Irradiance reported by the irradiance sensor (W/m^2).
        t_cell: PV cell temperature (deg C).
        t_meas: Measured temperature feature (deg C); defaults to t_cell.
        k_v: Multiplicative factor on open-circuit voltage / active cell fraction.
        k_i: Multiplicative factor on photocurrent / short-circuit current.
        r_s: Series resistance (Ohms); defaults to spec.rs_stc.
        r_sh: Shunt resistance (Ohms); defaults to spec.rsh_stc.
        spec: Reference ModuleSpec.
        n_voltage_grid: Number of points along [0, V_upper] to resolve I-V & MPP.
        newton_iters: Number of damped Newton-Raphson iterations.

    Returns:
        Dictionary containing the 9 1D float64 feature arrays:
        Vmp, Imp, Irradiance, Temperature, FF, Voc, Isc, Pmp, Gamma.
    """
    if spec is None:
        spec = ModuleSpec()

    g_eff_arr = np.asarray(g_eff, dtype=np.float64)
    g_meas_arr = np.asarray(g_meas, dtype=np.float64)
    t_cell_arr = np.asarray(t_cell, dtype=np.float64)
    t_meas_arr = t_cell_arr if t_meas is None else np.asarray(t_meas, dtype=np.float64)

    n = g_eff_arr.shape[0]
    kv_arr = np.broadcast_to(np.asarray(k_v, dtype=np.float64), (n,))
    ki_arr = np.broadcast_to(np.asarray(k_i, dtype=np.float64), (n,))
    rs_arr = np.broadcast_to(
        np.asarray(spec.rs_stc if r_s is None else r_s, dtype=np.float64), (n,)
    )
    rsh_arr = np.broadcast_to(
        np.asarray(spec.rsh_stc if r_sh is None else r_sh, dtype=np.float64), (n,)
    )

    # Thermal voltage: k_B / q = 8.617333262e-5 V/K
    vt_cell = 8.617333262e-5 * (t_cell_arr + 273.15)
    nvt_nom = spec.ideality * spec.n_cells * vt_cell
    nvt_eff = np.maximum(kv_arr, 0.05) * nvt_nom

    delta_t = t_cell_arr - 25.0
    isc_nom_t = np.maximum(spec.isc_stc + spec.alpha_isc * delta_t, 0.1)
    voc_nom_t = np.maximum(spec.voc_stc + spec.beta_voc * delta_t, 5.0)

    # Physical dark saturation current I0(T) from nominal STC diode relation
    i_0 = isc_nom_t / np.maximum(np.exp(np.clip(voc_nom_t / nvt_nom, 1.0, 60.0)) - 1.0, 1e-12)

    g_ratio = np.maximum(g_eff_arr, 0.0) / 1000.0
    i_ph = ki_arr * isc_nom_t * g_ratio * (1.0 + rs_arr / np.maximum(rsh_arr, 1e-3))
    i_ph = np.where(g_eff_arr > 1e-6, np.maximum(i_ph, 0.0), 0.0)

    # Conservative upper voltage bound guaranteed >= true Voc
    v_upper = np.where(
        g_eff_arr > 1e-6,
        np.maximum(kv_arr, 0.05) * (voc_nom_t + 1.0),
        0.0,
    )

    u = np.linspace(0.0, 1.0, n_voltage_grid, dtype=np.float64)[None, :]
    v_grid = v_upper[:, None] * u

    # Initial guess bounded in [0, i_ph]
    i_curr = np.maximum(i_ph[:, None] * (1.0 - np.power(u, 6)), 0.0)

    rs_2d = rs_arr[:, None]
    rsh_2d = np.maximum(rsh_arr[:, None], 1e-3)
    nvt_2d = np.maximum(nvt_eff[:, None], 1e-6)
    i0_2d = i_0[:, None]
    iph_2d = i_ph[:, None]

    # Solve implicit SDM equation without clipping negative I until after convergence,
    # allowing exact linear interpolation of Voc where I(V) crosses zero.
    for _ in range(newton_iters):
        arg = np.clip((v_grid + i_curr * rs_2d) / nvt_2d, -40.0, 60.0)
        exp_term = np.exp(arg)
        f_val = i_curr - iph_2d + i0_2d * (exp_term - 1.0) + (v_grid + i_curr * rs_2d) / rsh_2d
        df_val = 1.0 + i0_2d * (rs_2d / nvt_2d) * exp_term + (rs_2d / rsh_2d)
        step = f_val / np.maximum(df_val, 1e-9)
        i_curr = np.clip(i_curr - step, -0.5 * np.maximum(iph_2d, 1.0), np.maximum(iph_2d * 1.15, 0.1))

    # Extract true Isc at V=0 and Voc at zero-crossing
    isc_actual = np.maximum(i_curr[:, 0], 0.0)
    voc_actual = np.zeros(n, dtype=np.float64)

    active = (g_eff_arr > 1e-6) & (isc_actual > 1e-9)
    neg_mask = i_curr <= 0.0
    has_crossing = active & np.any(neg_mask[:, 1:], axis=1)
    cross_idx = np.argmax(neg_mask[:, 1:], axis=1) + 1

    rows_cross = np.where(has_crossing)[0]
    if rows_cross.size > 0:
        j = cross_idx[rows_cross]
        i1 = i_curr[rows_cross, j - 1]
        i2 = i_curr[rows_cross, j]
        v1 = v_grid[rows_cross, j - 1]
        v2 = v_grid[rows_cross, j]
        frac = np.clip(i1 / np.maximum(i1 - i2, 1e-12), 0.0, 1.0)
        voc_actual[rows_cross] = v1 + frac * (v2 - v1)

    no_crossing_active = active & (~has_crossing)
    if np.any(no_crossing_active):
        voc_actual[no_crossing_active] = v_upper[no_crossing_active]

    i_pos = np.maximum(i_curr, 0.0)
    p_grid = v_grid * i_pos
    mp_idx = np.argmax(p_grid, axis=1)
    row_idx = np.arange(n)

    v_mp = np.where(active, v_grid[row_idx, mp_idx], 0.0)
    i_mp = np.where(active, i_pos[row_idx, mp_idx], 0.0)
    p_mp = v_mp * i_mp

    denom_vi = voc_actual * isc_actual
    ff = np.divide(p_mp, denom_vi, out=np.zeros_like(p_mp), where=denom_vi > 1e-9)
    ff = np.clip(ff, 0.0, 1.0)

    # Safe Gamma = Pmp / Irradiance (returns 0.0 when Irradiance <= 1e-9)
    gamma = np.divide(p_mp, g_meas_arr, out=np.zeros_like(p_mp), where=g_meas_arr > 1e-9)

    return {
        "Vmp": v_mp,
        "Imp": i_mp,
        "Irradiance": g_meas_arr,
        "Temperature": t_meas_arr,
        "FF": ff,
        "Voc": voc_actual,
        "Isc": isc_actual,
        "Pmp": p_mp,
        "Gamma": gamma,
    }
