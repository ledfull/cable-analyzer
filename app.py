from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import skrf as rf
import streamlit as st


# =====================================================================
# 0. CONSTANTS AND DIAGNOSTIC THRESHOLDS
# =====================================================================
C_LIGHT = 299_792_458.0

# VF diagnostics. These are engineering checks, not metrology standards.
VF_MIN = 0.40
VF_MAX = 1.00
# Indicative typical range for many coaxial cables; not a universal limit.
VF_TYPICAL_MIN = 0.66
VF_TYPICAL_MAX = 0.85
RESONANCE_Z0_FRACTION = 0.50
MIN_RESONANCES = 4
MIN_R2 = 0.995
MAX_REL_RESIDUAL = 0.02
MAX_GAP_RATIO = 1.50

# Default radius of the excluded circles around Gamma = +1 and Gamma = -1.
# It is a tunable heuristic, not a universal metrological limit.
DEFAULT_SMITH_RADIUS = 0.35


# =====================================================================
# 1. FILE LOADING AND BASIC VALIDATION
# =====================================================================
def load_touchstone(uploaded_file) -> rf.Network:
    """Load an uploaded .s1p file using a temporary file."""
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    if suffix != ".s1p":
        raise ValueError(
            f"Ожидается однопортовый файл .s1p, получен: {uploaded_file.name}"
        )

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".s1p", delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name
        return rf.Network(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def check_network(net: rf.Network, label: str) -> None:
    f = np.asarray(net.f, dtype=float)
    if net.nports != 1:
        raise ValueError(f"{label}: нужен однопортовый файл .s1p")
    if f.ndim != 1 or len(f) < 3:
        raise ValueError(f"{label}: недостаточно частотных точек")
    if not np.all(np.isfinite(f)):
        raise ValueError(f"{label}: частотная сетка содержит NaN или Inf")
    if np.any(np.diff(f) <= 0):
        raise ValueError(f"{label}: частоты должны строго возрастать")


def reference_impedance(net: rf.Network) -> float:
    """Median real part of the Touchstone reference impedance."""
    return float(np.median(np.real(net.z0[:, 0])))


def interp_complex(f_target, f_source, values):
    """Linear interpolation of complex data (real and imaginary parts)."""
    return (
        np.interp(f_target, f_source, np.real(values))
        + 1j * np.interp(f_target, f_source, np.imag(values))
    )


# =====================================================================
# 2. NUMERICAL ROUTINES
# =====================================================================
def continuous_sqrt(values: np.ndarray) -> np.ndarray:
    """Choose a square-root branch with Re(Z0) >= 0 and frequency continuity."""
    roots = np.sqrt(np.asarray(values, dtype=complex))
    result = np.empty_like(roots)

    for i, root in enumerate(roots):
        tol = 1e-10 * max(1.0, abs(root))

        if root.real > tol:
            result[i] = root
        elif root.real < -tol:
            result[i] = -root
        elif i == 0:
            result[i] = root if root.imag >= 0 else -root
        else:
            result[i] = min(
                (root, -root),
                key=lambda candidate: abs(candidate - result[i - 1]),
            )

    return result


def smith_selection_mask(
    gamma_open: np.ndarray,
    gamma_short: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exclude samples close to Gamma=+1 or Gamma=-1 in either measurement.

    The distance is Euclidean distance in the complex Gamma plane.
    Points near the vertical Im(Gamma) axis are NOT excluded as a separate rule.
    """
    if not (0.0 < radius < 2.0):
        raise ValueError("Радиус исключения должен находиться между 0 и 2")

    # Distance from each measured Gamma to the two extreme points of the Smith chart.
    d_open = np.minimum(np.abs(gamma_open - 1.0), np.abs(gamma_open + 1.0))
    d_short = np.minimum(np.abs(gamma_short - 1.0), np.abs(gamma_short + 1.0))

    # A frequency is retained only if BOTH measurements are outside BOTH circles.
    keep = (d_open > radius) & (d_short > radius)
    return keep, d_open, d_short


def find_resonances(
    freqs: np.ndarray,
    impedance: np.ndarray,
    z0_scale: float,
    relative_threshold: float = RESONANCE_Z0_FRACTION,
):
    """Find positive-slope Im(Z) zero crossings with sufficiently low |Z|."""
    y = np.imag(impedance)
    resonances: list[dict[str, float]] = []
    rejected: list[tuple[float, str]] = []

    for i in range(len(freqs) - 1):
        y1, y2 = y[i], y[i + 1]
        if not (np.isfinite(y1) and np.isfinite(y2)) or y1 * y2 >= 0:
            continue

        df = freqs[i + 1] - freqs[i]
        slope = (y2 - y1) / df
        if slope <= 0:
            rejected.append((float(freqs[i]), "negative_slope"))
            continue

        t = -y1 / (y2 - y1)
        f_zero = freqs[i] + t * df
        z_zero = impedance[i] + t * (impedance[i + 1] - impedance[i])
        mag_zero = abs(z_zero)
        ratio = mag_zero / z0_scale if z0_scale > 0 else np.inf

        if ratio > relative_threshold:
            rejected.append((float(f_zero), "large_impedance"))
            continue

        resonances.append(
            {
                "frequency": float(f_zero),
                "magnitude": float(mag_zero),
                "relative_magnitude": float(ratio),
                "slope": float(slope),
            }
        )

    resonances.sort(key=lambda item: item["frequency"])
    return resonances, rejected


def fit_vf(resonances: list[dict[str, float]], cable_length: float) -> dict[str, Any]:
    f_res = np.array([r["frequency"] for r in resonances], dtype=float)
    f_res = np.sort(f_res)
    n = len(f_res)

    result: dict[str, Any] = {
        "n": n,
        "resonances": f_res,
        "vf": np.nan,
        "delta_f": np.nan,
        "r2": np.nan,
        "rms_relative": np.nan,
        "slope_error_vf": np.nan,
        "max_gap_ratio": np.nan,
        "reliable": False,
        "reasons": [],
        "intercept": np.nan,
        "fitted": np.array([], dtype=float),
    }

    if n < 3:
        result["reasons"].append("Меньше трех резонансов")
        return result

    # f_n = f_0 + n * Delta_f
    order = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(order, f_res, 1)
    fitted = intercept + slope * order
    residuals = f_res - fitted

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((f_res - np.mean(f_res)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rms = float(np.sqrt(np.mean(residuals**2)))
    rms_relative = rms / slope if slope > 0 else np.inf

    sxx = float(np.sum((order - np.mean(order)) ** 2))
    slope_se = (
        np.sqrt(ss_res / (n - 2) / sxx)
        if n > 2 and sxx > 0
        else np.nan
    )

    vf = 2.0 * cable_length * slope / C_LIGHT
    vf_se = 2.0 * cable_length * slope_se / C_LIGHT

    intervals = np.diff(f_res)
    gap_ratio = (
        float(np.max(intervals) / np.median(intervals))
        if len(intervals) and np.median(intervals) > 0
        else np.inf
    )

    result.update(
        {
            "vf": float(vf),
            "delta_f": float(slope),
            "r2": float(r2),
            "rms_relative": float(rms_relative),
            "slope_error_vf": float(vf_se),
            "max_gap_ratio": float(gap_ratio),
            "intercept": float(intercept),
            "fitted": fitted,
        }
    )

    if n < MIN_RESONANCES:
        result["reasons"].append("Недостаточно резонансов")
    if not (VF_MIN < vf < VF_MAX):
        result["reasons"].append("VF вне заданного физического диапазона")
    if r2 < MIN_R2:
        result["reasons"].append("Низкий R² регрессии")
    if rms_relative > MAX_REL_RESIDUAL:
        result["reasons"].append("Большие остатки регрессии")
    if gap_ratio > MAX_GAP_RATIO:
        result["reasons"].append("Возможны пропущенные резонансы")

    result["reliable"] = len(result["reasons"]) == 0
    return result


def frequency_band_spread(
    freqs_hz: np.ndarray,
    values: np.ndarray,
    f_low_hz: float,
    f_high_hz: float,
    number_of_bands: int = 5,
) -> tuple[float, list[float]]:
    """Compare medians in equal-width frequency bands."""
    edges = np.linspace(f_low_hz, f_high_hz, number_of_bands + 1)
    medians: list[float] = []

    for i in range(number_of_bands):
        if i == number_of_bands - 1:
            mask = (freqs_hz >= edges[i]) & (freqs_hz <= edges[i + 1])
        else:
            mask = (freqs_hz >= edges[i]) & (freqs_hz < edges[i + 1])

        if np.count_nonzero(mask) >= 3:
            medians.append(float(np.median(values[mask])))

    if len(medians) < 2:
        return np.nan, medians

    overall_median = float(np.median(values))
    spread = (
        100.0 * (max(medians) - min(medians)) / overall_median
        if overall_median
        else np.inf
    )
    return float(spread), medians


# =====================================================================
# 3. COMPLETE ANALYSIS
# =====================================================================
def analyze(
    open_upload,
    short_upload,
    cable_length: float,
    f_min_mhz: float,
    f_max_mhz: float,
    smith_radius: float,
) -> dict[str, Any]:
    net_open = load_touchstone(open_upload)
    net_short = load_touchstone(short_upload)

    check_network(net_open, "ХХ")
    check_network(net_short, "КЗ")

    f_open = np.asarray(net_open.f, dtype=float)
    f_short = np.asarray(net_short.f, dtype=float)

    z_open_source = net_open.z[:, 0, 0]
    z_short_source = net_short.z[:, 0, 0]
    gamma_open_source = net_open.s[:, 0, 0]
    gamma_short_source = net_short.s[:, 0, 0]

    f_low = max(f_min_mhz * 1e6, f_open.min(), f_short.min())
    f_high = min(f_max_mhz * 1e6, f_open.max(), f_short.max())
    if f_low >= f_high:
        raise ValueError("Нет общего частотного диапазона в заданных пределах")

    same_grid = (
        len(f_open) == len(f_short)
        and np.allclose(f_open, f_short, rtol=1e-10, atol=1.0)
    )

    if same_grid:
        mask = (f_open >= f_low) & (f_open <= f_high)
        freqs = f_open[mask]
        z_open = z_open_source[mask]
        z_short = z_short_source[mask]
        gamma_open = gamma_open_source[mask]
        gamma_short = gamma_short_source[mask]
        grid_note = "Частотные сетки совпадают; интерполяция не выполнялась."
    elif len(f_open) <= len(f_short):
        mask = (f_open >= f_low) & (f_open <= f_high)
        freqs = f_open[mask]
        z_open = z_open_source[mask]
        z_short = interp_complex(freqs, f_short, z_short_source)
        gamma_open = gamma_open_source[mask]
        gamma_short = interp_complex(freqs, f_short, gamma_short_source)
        grid_note = "Сетки различаются; КЗ интерполировано на сетку ХХ."
    else:
        mask = (f_short >= f_low) & (f_short <= f_high)
        freqs = f_short[mask]
        z_short = z_short_source[mask]
        z_open = interp_complex(freqs, f_open, z_open_source)
        gamma_short = gamma_short_source[mask]
        gamma_open = interp_complex(freqs, f_open, gamma_open_source)
        grid_note = "Сетки различаются; ХХ интерполировано на сетку КЗ."

    if len(freqs) < 20:
        raise ValueError("Слишком мало точек в общем частотном диапазоне")
    if cable_length <= 0:
        raise ValueError("Длина кабеля должна быть положительной")

    # ---------------------------------------------------------------
    # Z0: calculate at every common frequency point first.
    # ---------------------------------------------------------------
    z0 = continuous_sqrt(z_open * z_short)

    # Physical/numerical validity, independent of Smith-chart filtering.
    physical_mask = (
        np.isfinite(z0.real)
        & np.isfinite(z0.imag)
        & (z0.real > 0)
    )

    if not np.any(physical_mask):
        raise ValueError("Не удалось получить физически допустимые значения Z₀")

    # Smith-chart filter: exclude neighborhoods of Gamma=+1 and Gamma=-1
    # for BOTH open and short measurements. It does NOT remove points near
    # the vertical Im(Gamma) axis as a separate condition.
    smith_pair_mask, smith_dist_open, smith_dist_short = smith_selection_mask(
        gamma_open, gamma_short, smith_radius
    )

    # Classify each termination independently for the Smith-chart display.
    # A sample is outside its own exclusion circles if its distance to BOTH
    # Gamma=+1 and Gamma=-1 is greater than the selected radius.
    smith_open_mask = smith_dist_open > smith_radius
    smith_short_mask = smith_dist_short > smith_radius

    # Z0 is calculated from a PAIR of impedances at the same frequency.
    # Therefore, the pair is usable only when BOTH the OPEN and SHORT samples
    # are outside their respective exclusion regions.
    # A point outside its own region can still be absent from Z0 statistics
    # when the matching point from the other termination is inside its region.
    smith_mask = smith_open_mask & smith_short_mask

    # This mask is used ONLY for Z0 statistics and Z0 diagnostic plots.
    z0_selected_mask = smith_mask & physical_mask
    if np.count_nonzero(z0_selected_mask) < 5:
        raise ValueError(
            "После фильтрации диаграммы Смита осталось меньше пяти точек. "
            "Уменьшите радиус исключения."
        )

    z0_selected = z0[z0_selected_mask]
    freqs_z0 = freqs[z0_selected_mask]
    re_z0 = z0_selected.real
    im_z0 = z0_selected.imag
    abs_z0 = np.abs(z0_selected)

    # Statistical descriptors are calculated only from selected Z0 points.
    z0_median = float(np.median(re_z0))
    z0_im_median = float(np.median(im_z0))
    z0_abs_median = float(np.median(abs_z0))
    mad = float(np.median(np.abs(re_z0 - z0_median)))
    robust_sigma = 1.4826 * mad
    robust_cv = 100.0 * robust_sigma / z0_median if z0_median else np.inf

    im_ratio = 100.0 * np.abs(im_z0) / np.maximum(np.abs(re_z0), 1e-15)
    im_median_pct = float(np.median(im_ratio))
    im_p90_pct = float(np.percentile(im_ratio, 90))

    band_spread_pct, band_medians = frequency_band_spread(
        freqs_z0, re_z0, f_low, f_high, number_of_bands=5
    )

    smith_open_kept_count = int(np.count_nonzero(smith_open_mask))
    smith_short_kept_count = int(np.count_nonzero(smith_short_mask))
    smith_kept_count = int(np.count_nonzero(smith_mask))
    selected_count = int(np.count_nonzero(z0_selected_mask))
    smith_open_kept_fraction = 100.0 * smith_open_kept_count / len(freqs)
    smith_short_kept_fraction = 100.0 * smith_short_kept_count / len(freqs)
    smith_kept_fraction = 100.0 * smith_kept_count / len(freqs)
    selected_fraction = 100.0 * selected_count / len(freqs)
    physical_fraction_after_smith = (
        100.0 * selected_count / smith_kept_count
        if smith_kept_count
        else 0.0
    )

    # Conservative diagnostic rating. Limits are configurable in the code;
    # they are NOT normative cable acceptance criteria.
    z0_conditions = {
        "Физически допустимых среди прошедших Smith-фильтр ≥ 98%":
            physical_fraction_after_smith >= 98.0,
        "Robust CV ≤ 2%": robust_cv <= 2.0,
        "Медиана |Im/Re| ≤ 3%": im_median_pct <= 3.0,
        "90-й процентиль |Im/Re| ≤ 10%": im_p90_pct <= 10.0,
        "Разброс между частотными участками ≤ 3%":
            np.isfinite(band_spread_pct) and band_spread_pct <= 3.0,
        "После фильтра осталось ≥ 50% исходных точек":
            selected_fraction >= 50.0,
    }

    # Avoid assigning a high rating if dispersion itself is large.
    high_quality = (
        physical_fraction_after_smith >= 98.0
        and selected_fraction >= 50.0
        and robust_cv <= 2.0
        and im_median_pct <= 3.0
        and im_p90_pct <= 10.0
        and np.isfinite(band_spread_pct)
        and band_spread_pct <= 3.0
    )
    satisfactory_quality = (
        physical_fraction_after_smith >= 95.0
        and selected_fraction >= 30.0
        and robust_cv <= 10.0
        and im_median_pct <= 5.0
        and im_p90_pct <= 20.0
        and np.isfinite(band_spread_pct)
        and band_spread_pct <= 8.0
    )

    if high_quality:
        z0_quality = "ВЫСОКАЯ"
    elif satisfactory_quality:
        z0_quality = "УДОВЛЕТВОРИТЕЛЬНАЯ"
    else:
        z0_quality = "НИЗКАЯ"

    # ---------------------------------------------------------------
    # VF: intentionally use ALL original common frequency points.
    # The Smith filter must not alter resonance detection or VF.
    # Use the unfiltered physical Z0 median as the resonance scale so
    # changing the Smith radius cannot change the VF threshold.
    # ---------------------------------------------------------------
    z0_all_physical = z0[physical_mask]
    resonance_scale = float(np.median(np.abs(z0_all_physical)))

    res_open, rejected_open = find_resonances(
        freqs, z_open, resonance_scale
    )
    res_short, rejected_short = find_resonances(
        freqs, z_short, resonance_scale
    )

    fit_open = fit_vf(res_open, cable_length)
    fit_short = fit_vf(res_short, cable_length)

    valid_fits = [
        item for item in (fit_open, fit_short)
        if np.isfinite(item["vf"])
    ]
    vf_final = np.nan
    vf_fit_error = np.nan
    vf_difference_pct = np.nan

    if len(valid_fits) == 2:
        vf_final = (fit_open["vf"] + fit_short["vf"]) / 2.0
        vf_fit_error = np.sqrt(
            fit_open["slope_error_vf"] ** 2
            + fit_short["slope_error_vf"] ** 2
        ) / 2.0
        vf_difference_pct = (
            100.0 * abs(fit_open["vf"] - fit_short["vf"]) / vf_final
            if vf_final
            else np.inf
        )

        if (
            fit_open["reliable"]
            and fit_short["reliable"]
            and vf_difference_pct <= 2.0
        ):
            vf_quality = "ВЫСОКАЯ"
        elif vf_difference_pct <= 5.0:
            vf_quality = "УДОВЛЕТВОРИТЕЛЬНАЯ"
        else:
            vf_quality = "НИЗКАЯ"

    elif len(valid_fits) == 1:
        vf_final = valid_fits[0]["vf"]
        vf_fit_error = valid_fits[0]["slope_error_vf"]
        vf_quality = "ОГРАНИЧЕННАЯ"
    else:
        vf_quality = "НЕ ОПРЕДЕЛЕНА"

    # ---------------------------------------------------------------
    # Export table: include Gamma and the reason for Z0 selection.
    # ---------------------------------------------------------------
    detail_df = pd.DataFrame(
        {
            "freq_MHz": freqs / 1e6,
            "Gamma_open_Re": gamma_open.real,
            "Gamma_open_Im": gamma_open.imag,
            "Gamma_short_Re": gamma_short.real,
            "Gamma_short_Im": gamma_short.imag,
            "dist_open_to_nearest_endpoint": smith_dist_open,
            "dist_short_to_nearest_endpoint": smith_dist_short,
            "open_outside_exclusion_zone": smith_open_mask,
            "short_outside_exclusion_zone": smith_short_mask,
            "both_measurements_outside_exclusion_zones": smith_mask,
            "physical_Z0": physical_mask,
            "selected_for_Z0_statistics": z0_selected_mask,
            "Z_open_Re_Ohm": z_open.real,
            "Z_open_Im_Ohm": z_open.imag,
            "Z_short_Re_Ohm": z_short.real,
            "Z_short_Im_Ohm": z_short.imag,
            "Z0_Re_Ohm": z0.real,
            "Z0_Im_Ohm": z0.imag,
            "Z0_abs_Ohm": np.abs(z0),
        }
    )

    resonance_rows = []
    for termination, items in (("ХХ", res_open), ("КЗ", res_short)):
        for index, item in enumerate(items, start=1):
            resonance_rows.append(
                {
                    "termination": termination,
                    "order": index,
                    "frequency_MHz": item["frequency"] / 1e6,
                    "magnitude_Ohm": item["magnitude"],
                    "relative_magnitude": item["relative_magnitude"],
                    "slope_Ohm_per_Hz": item["slope"],
                }
            )
    resonance_df = pd.DataFrame(resonance_rows)

    return {
        "freqs": freqs,
        "gamma_open": gamma_open,
        "gamma_short": gamma_short,
        "z_open": z_open,
        "z_short": z_short,
        "z0": z0,
        "physical_mask": physical_mask,
        "smith_open_mask": smith_open_mask,
        "smith_short_mask": smith_short_mask,
        "smith_mask": smith_mask,
        "z0_selected_mask": z0_selected_mask,
        "detail_df": detail_df,
        "resonance_df": resonance_df,
        "res_open": res_open,
        "res_short": res_short,
        "rejected_open": rejected_open,
        "rejected_short": rejected_short,
        "fit_open": fit_open,
        "fit_short": fit_short,
        "z0_stats": {
            "median_re": z0_median,
            "median_im": z0_im_median,
            "median_abs": z0_abs_median,
            "robust_sigma": robust_sigma,
            "robust_cv": robust_cv,
            "im_median_pct": im_median_pct,
            "im_p90_pct": im_p90_pct,
            "band_spread_pct": band_spread_pct,
            "band_medians": band_medians,
            "physical_fraction_after_smith": physical_fraction_after_smith,
            "smith_open_kept_count": smith_open_kept_count,
            "smith_short_kept_count": smith_short_kept_count,
            "smith_open_kept_fraction": smith_open_kept_fraction,
            "smith_short_kept_fraction": smith_short_kept_fraction,
            "smith_kept_count": smith_kept_count,
            "selected_count": selected_count,
            "smith_kept_fraction": smith_kept_fraction,
            "selected_fraction": selected_fraction,
            "quality": z0_quality,
            "conditions": z0_conditions,
            "score": sum(z0_conditions.values()),
            "smith_radius": smith_radius,
        },
        "vf_stats": {
            "vf": vf_final,
            "fit_error": vf_fit_error,
            "difference_pct": vf_difference_pct,
            "quality": vf_quality,
            "resonance_scale_unfiltered": resonance_scale,
        },
        "metadata": {
            "open_points": len(net_open.f),
            "short_points": len(net_short.f),
            "open_f_min_mhz": float(net_open.f.min() / 1e6),
            "open_f_max_mhz": float(net_open.f.max() / 1e6),
            "short_f_min_mhz": float(net_short.f.min() / 1e6),
            "short_f_max_mhz": float(net_short.f.max() / 1e6),
            "open_zref": reference_impedance(net_open),
            "short_zref": reference_impedance(net_short),
            "f_low_mhz": f_low / 1e6,
            "f_high_mhz": f_high / 1e6,
            "used_points": len(freqs),
            "grid_note": grid_note,
            "cable_length": cable_length,
        },
    }


# =====================================================================
# 4. STREAMLIT INTERFACE
# =====================================================================
st.set_page_config(
    page_title="Анализ коаксиального кабеля",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Анализ параметров коаксиального кабеля")
st.caption(
    "Определение волнового сопротивления Z₀ и коэффициента укорочения VF "
    "по измерениям S₁₁ при холостом ходе и коротком замыкании."
)

with st.sidebar:
    st.header("Параметры измерения")

    cable_length = st.number_input(
        "Длина кабеля, м",
        min_value=0.001,
        max_value=10000.0,
        value=0.92,
        step=0.01,
        format="%.4f",
    )
    f_min_mhz = st.number_input(
        "Начальная частота, МГц",
        min_value=0.001,
        max_value=100000.0,
        value=150.0,
        step=10.0,
    )
    f_max_mhz = st.number_input(
        "Конечная частота, МГц",
        min_value=0.002,
        max_value=100000.0,
        value=1500.0,
        step=10.0,
    )

    st.divider()
    st.subheader("Фильтрация по диаграмме Смита")
    smith_radius = st.slider(
        "Радиус исключения вокруг Γ = +1 и Γ = −1",
        min_value=0.05,
        max_value=0.80,
        value=DEFAULT_SMITH_RADIUS,
        step=0.05,
        help=(
            "Безразмерный радиус в плоскости коэффициента отражения Γ. "
            "Точка исключается, если она находится ближе этого расстояния "
            "к Γ=+1 или Γ=−1 хотя бы в одном из двух измерений (ХХ или КЗ). "
            "Близость к вертикальной оси Im(Γ) сама по себе не является "
            "причиной исключения. Фильтр применяется только к статистике Z₀; "
            "поиск резонансов и расчёт VF используют все частоты."
        ),
    )

    st.caption(
        "Радиус 0,35 — исходная экспериментальная настройка для текущих данных. "
        "Это эвристика, а не нормативный метрологический порог."
    )
    st.divider()
    st.caption(
        "Показатели надёжности являются инженерными диагностическими критериями, "
        "а не нормативными метрологическими допусками."
    )

with st.form("measurement_form"):
    col1, col2 = st.columns(2)
    with col1:
        open_file = st.file_uploader(
            "Файл измерения ХХ (.s1p)",
            type=["s1p"],
            key="open_file",
        )
    with col2:
        short_file = st.file_uploader(
            "Файл измерения КЗ (.s1p)",
            type=["s1p"],
            key="short_file",
        )

    submitted = st.form_submit_button(
        "Рассчитать параметры кабеля",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if open_file is None or short_file is None:
        st.error("Загрузите оба файла: измерение ХХ и измерение КЗ.")
    elif f_min_mhz >= f_max_mhz:
        st.error("Начальная частота должна быть меньше конечной.")
    else:
        try:
            with st.spinner("Выполняется анализ измерений..."):
                analysis_result = analyze(
                    open_file,
                    short_file,
                    cable_length,
                    f_min_mhz,
                    f_max_mhz,
                    smith_radius,
                )
            st.session_state["analysis_result"] = analysis_result
            st.session_state["analysis_filenames"] = (
                open_file.name,
                short_file.name,
            )
            st.session_state["analysis_radius"] = smith_radius
            st.success("Расчёт завершён.")
        except Exception as exc:
            st.session_state.pop("analysis_result", None)
            st.error(f"Не удалось выполнить расчёт: {exc}")


result = st.session_state.get("analysis_result")
if result is not None:
    meta = result["metadata"]
    zstats = result["z0_stats"]
    vstats = result["vf_stats"]
    fit_open = result["fit_open"]
    fit_short = result["fit_short"]

    st.subheader("Исходные данные")
    filenames = st.session_state.get("analysis_filenames", ("ХХ", "КЗ"))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Точек ХХ", meta["open_points"])
    m2.metric("Точек КЗ", meta["short_points"])
    m3.metric("Опорное сопротивление ХХ", f'{meta["open_zref"]:.2f} Ом')
    m4.metric("Опорное сопротивление КЗ", f'{meta["short_zref"]:.2f} Ом')

    st.caption(
        f"ХХ: {filenames[0]} · КЗ: {filenames[1]} · "
        f"Общий диапазон: {meta['f_low_mhz']:.2f}–{meta['f_high_mhz']:.2f} МГц · "
        f"Исходных точек: {meta['used_points']}. {meta['grid_note']}"
    )

    st.subheader("Итоговые параметры")
    left, right = st.columns(2)

    with left:
        st.markdown("#### Волновое сопротивление")
        st.metric("Медиана Re(Z₀)", f'{zstats["median_re"]:.3f} Ом')
        st.metric("Медиана |Z₀|", f'{zstats["median_abs"]:.3f} Ом')
        st.metric("Robust sigma", f'{zstats["robust_sigma"]:.3f} Ом')
        st.metric("Относительный разброс", f'{zstats["robust_cv"]:.2f} %')
        st.metric(
            "Точек оставлено после Smith-фильтра",
            f'{zstats["selected_count"]} / {meta["used_points"]} '
            f'({zstats["selected_fraction"]:.1f} %)'
        )

        st.caption(
            f'Вне зоны отдельно: ХХ — {zstats["smith_open_kept_count"]}, '
            f'КЗ — {zstats["smith_short_kept_count"]}. '
            f'В статистику Z₀ входят только пары, где оба измерения вне зон.'
        )

        if zstats["quality"] == "ВЫСОКАЯ":
            st.success(f'Оценка надёжности Z₀: {zstats["quality"]}')
        elif zstats["quality"] == "УДОВЛЕТВОРИТЕЛЬНАЯ":
            st.warning(f'Оценка надёжности Z₀: {zstats["quality"]}')
        else:
            st.error(f'Оценка надёжности Z₀: {zstats["quality"]}')

    with right:
        st.markdown("#### Коэффициент укорочения")
        if np.isfinite(vstats["vf"]):
            st.metric("Итоговый VF", f'{vstats["vf"]:.6f}')
            st.metric("Ошибка регрессии", f'±{vstats["fit_error"]:.6f}')
            st.metric(
                "Расхождение ХХ и КЗ",
                f'{vstats["difference_pct"]:.3f} %'
                if np.isfinite(vstats["difference_pct"])
                else "Недоступно",
            )
            st.metric(
                "Фазовая скорость",
                f'{vstats["vf"] * C_LIGHT / 1e6:.3f} млн м/с',
            )
        else:
            st.warning("VF определить не удалось по найденным резонансам.")

        if vstats["quality"] == "ВЫСОКАЯ":
            st.success(f'Оценка надёжности VF: {vstats["quality"]}')
        elif vstats["quality"] in ("УДОВЛЕТВОРИТЕЛЬНАЯ", "ОГРАНИЧЕННАЯ"):
            st.warning(f'Оценка надёжности VF: {vstats["quality"]}')
        else:
            st.error(f'Оценка надёжности VF: {vstats["quality"]}')

        if np.isfinite(vstats["vf"]) and not (
            VF_TYPICAL_MIN <= vstats["vf"] <= VF_TYPICAL_MAX
        ):
            st.warning(
                f'Полученный коэффициент укорочения VF = {vstats["vf"]:.4f} '
                f'выходит за пределы ориентировочного типичного диапазона '
                f'{VF_TYPICAL_MIN:.2f}–{VF_TYPICAL_MAX:.2f}. '
                'Проверьте фактическое измерение длины кабеля, единицы измерения '
                'и корректность введённой длины, частотного диапазона и файлов '
                'S1P. Этот диапазон является ориентиром для многих коаксиальных '
                'кабелей, а не универсальным нормативным ограничением.'
            )

    st.info(
        "Фильтр диаграммы Смита применяется только к расчёту статистики Z₀. "
        "Поиск резонансов и VF выполняются по всем исходным точкам. "
        "Ошибка регрессии VF не включает неопределённость длины, калибровки VNA, "
        "разъёмов и окончаний ХХ/КЗ."
    )

    # ---------------------------------------------------------------
    # Two compact Smith charts side by side: OPEN and SHORT separately.
    # Each chart shows only the corresponding termination's samples.
    # ---------------------------------------------------------------
    st.subheader("Диаграммы Смита и отбор точек")
    st.caption(
        f"Радиус исключения δ = {zstats['smith_radius']:.2f}. "
        "На каждой диаграмме отдельно показаны точки соответствующего измерения. "
        "Кружками отмечены точки вне собственной зоны исключения, крестиками — "
        "точки внутри неё. Для расчёта Z₀ частота используется только тогда, "
        "когда одновременно ХХ и КЗ находятся вне своих зон."
    )

    gamma_open = result["gamma_open"]
    gamma_short = result["gamma_short"]
    keep_open_individual = result["smith_open_mask"]
    keep_short_individual = result["smith_short_mask"]
    exclusion_radius = zstats["smith_radius"]

    def make_smith_figure(
        gamma: np.ndarray,
        keep_mask: np.ndarray,
        chart_title: str,
        point_color: str,
        reference_ohm: float,
    ):
        """Create a compact conventional impedance Smith chart for one load."""
        fig, ax = plt.subplots(figsize=(3.45, 3.55), dpi=100)
        rf.plotting.smith(
            ax=ax,
            smithR=1,
            chart_type="z",
            draw_labels=True,
            ref_imm=reference_ohm,
        )

        gamma = np.asarray(gamma)
        valid_points = np.isfinite(gamma.real) & np.isfinite(gamma.imag)
        outside = valid_points & keep_mask
        inside = valid_points & ~keep_mask

        if np.any(outside):
            ax.scatter(
                gamma.real[outside],
                gamma.imag[outside],
                label="Вне зоны исключения",
                color=point_color,
                marker="o",
                alpha=0.78,
                s=15,
                zorder=5,
                edgecolors="none",
            )

        if np.any(inside):
            ax.scatter(
                gamma.real[inside],
                gamma.imag[inside],
                label="Внутри зоны исключения",
                color="#777777",
                marker="x",
                alpha=0.75,
                s=19,
                zorder=6,
            )

        # Draw the two exclusion-circle boundaries, clipped to the unit disk.
        theta = np.linspace(0.0, 2.0 * np.pi, 900)
        for center in (1.0, -1.0):
            circle_x = center + exclusion_radius * np.cos(theta)
            circle_y = exclusion_radius * np.sin(theta)
            inside_smith = circle_x**2 + circle_y**2 <= 1.0 + 1e-9
            circle_x = np.where(inside_smith, circle_x, np.nan)
            circle_y = np.where(inside_smith, circle_y, np.nan)
            ax.plot(
                circle_x,
                circle_y,
                linestyle="--",
                linewidth=1.15,
                color="#333333",
                label="Граница зоны исключения" if center == 1.0 else None,
                zorder=4,
            )

        ax.set_title(chart_title, fontsize=10, pad=6)
        ax.set_xlim(-1.035, 1.035)
        ax.set_ylim(-1.035, 1.035)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.075),
            ncol=1,
            fontsize=6.8,
            frameon=False,
            handletextpad=0.45,
            labelspacing=0.25,
        )
        fig.subplots_adjust(left=0.08, right=0.92, top=0.89, bottom=0.19)
        return fig

    smith_cols = st.columns(2, gap="small")
    with smith_cols[0]:
        st.markdown("**Холостой ход (ХХ)**")
        fig_open_smith = make_smith_figure(
            gamma_open,
            keep_open_individual,
            "Диаграмма Смита — ХХ",
            "#1f77b4",
            meta["open_zref"],
        )
        st.pyplot(
            fig_open_smith,
            width=350,
            clear_figure=True,
            alt="Диаграмма Смита измерения холостого хода",
        )
        plt.close(fig_open_smith)
        st.caption(
            f"Вне зоны: {zstats['smith_open_kept_count']} из {meta['used_points']} точек; "
            f"в зоне исключения: {meta['used_points'] - zstats['smith_open_kept_count']}."
        )

    with smith_cols[1]:
        st.markdown("**Короткое замыкание (КЗ)**")
        fig_short_smith = make_smith_figure(
            gamma_short,
            keep_short_individual,
            "Диаграмма Смита — КЗ",
            "#d62728",
            meta["short_zref"],
        )
        st.pyplot(
            fig_short_smith,
            width=350,
            clear_figure=True,
            alt="Диаграмма Смита измерения короткого замыкания",
        )
        plt.close(fig_short_smith)
        st.caption(
            f"Вне зоны: {zstats['smith_short_kept_count']} из {meta['used_points']} точек; "
            f"в зоне исключения: {meta['used_points'] - zstats['smith_short_kept_count']}."
        )

    # ---------------------------------------------------------------
    # Z0 plots: all points in grey, selected points highlighted.
    # ---------------------------------------------------------------
    st.subheader("Диагностика волнового сопротивления")
    freq_mhz = result["freqs"] / 1e6
    selected = result["z0_selected_mask"]

    c1, c2 = st.columns(2)
    with c1:
        fig_z0 = go.Figure()
        fig_z0.add_trace(
            go.Scatter(
                x=freq_mhz,
                y=result["z0"].real,
                name="Re(Z₀), все точки",
                mode="lines",
                line={"color": "#999999", "width": 1},
                opacity=0.65,
            )
        )
        fig_z0.add_trace(
            go.Scatter(
                x=freq_mhz[selected],
                y=result["z0"].real[selected],
                name="Re(Z₀), оставленные точки",
                mode="markers",
                marker={"size": 6, "color": "#1f77b4"},
            )
        )
        fig_z0.add_trace(
            go.Scatter(
                x=freq_mhz,
                y=np.abs(result["z0"]),
                name="|Z₀|, все точки",
                mode="lines",
                line={"color": "#d62728", "width": 1, "dash": "dot"},
                opacity=0.55,
            )
        )
        fig_z0.update_layout(
            title="Re(Z₀) и |Z₀|: все и отобранные точки",
            xaxis_title="Частота, МГц",
            yaxis_title="Ом",
            hovermode="x unified",
        )
        st.plotly_chart(fig_z0, use_container_width=True)

    with c2:
        fig_im = go.Figure()
        fig_im.add_trace(
            go.Scatter(
                x=freq_mhz,
                y=result["z0"].imag,
                name="Im(Z₀), все точки",
                mode="lines",
                line={"color": "#999999", "width": 1},
                opacity=0.65,
            )
        )
        fig_im.add_trace(
            go.Scatter(
                x=freq_mhz[selected],
                y=result["z0"].imag[selected],
                name="Im(Z₀), оставленные точки",
                mode="markers",
                marker={"size": 6, "color": "#2ca02c"},
            )
        )
        fig_im.update_layout(
            title="Мнимая часть Z₀",
            xaxis_title="Частота, МГц",
            yaxis_title="Ом",
            hovermode="x unified",
        )
        st.plotly_chart(fig_im, use_container_width=True)

    st.subheader("Исходные импедансы ХХ и КЗ")
    fig_inputs = go.Figure()
    fig_inputs.add_trace(
        go.Scatter(
            x=freq_mhz,
            y=np.abs(result["z_open"]),
            name="|Z ХХ|",
            mode="lines",
        )
    )
    fig_inputs.add_trace(
        go.Scatter(
            x=freq_mhz,
            y=np.abs(result["z_short"]),
            name="|Z КЗ|",
            mode="lines",
        )
    )
    fig_inputs.update_layout(
        title="Модули входных импедансов",
        xaxis_title="Частота, МГц",
        yaxis_title="Ом",
        yaxis_type="log",
        hovermode="x unified",
    )
    st.plotly_chart(fig_inputs, use_container_width=True)

    # ---------------------------------------------------------------
    # VF resonance regression; this part is not filtered by Smith mask.
    # ---------------------------------------------------------------
    st.subheader("Резонансы и регрессия VF")
    fig_res = go.Figure()
    for label, fit in (("ХХ", fit_open), ("КЗ", fit_short)):
        if fit["n"]:
            order = np.arange(1, fit["n"] + 1)
            fig_res.add_trace(
                go.Scatter(
                    x=order,
                    y=fit["resonances"] / 1e6,
                    mode="markers",
                    name=f"Резонансы {label}",
                )
            )
            if len(fit["fitted"]):
                fig_res.add_trace(
                    go.Scatter(
                        x=order,
                        y=fit["fitted"] / 1e6,
                        mode="lines",
                        name=f"Регрессия {label}",
                    )
                )

    fig_res.update_layout(
        title="Частота резонанса от порядкового номера",
        xaxis_title="Порядковый номер найденного резонанса",
        yaxis_title="Частота, МГц",
        hovermode="closest",
    )
    st.plotly_chart(fig_res, use_container_width=True)

    fit_cols = st.columns(2)
    for col, label, fit in (
        (fit_cols[0], "ХХ", fit_open),
        (fit_cols[1], "КЗ", fit_short),
    ):
        with col:
            st.markdown(f"**{label}:** {fit['n']} резонансов")
            if np.isfinite(fit["vf"]):
                st.write(
                    f"VF = {fit['vf']:.6f}; "
                    f"Δf = {fit['delta_f'] / 1e6:.4f} МГц; "
                    f"R² = {fit['r2']:.8f}"
                )
                st.write(
                    f"Относительный остаток = {fit['rms_relative'] * 100:.3f}%; "
                    f"максимальный интервал / медианный = {fit['max_gap_ratio']:.3f}"
                )
            if fit["reliable"]:
                st.success("Регрессия прошла заданные проверки")
            else:
                st.warning(
                    "; ".join(fit["reasons"])
                    if fit["reasons"]
                    else "Требуется проверка"
                )

    with st.expander("Подробные диагностические показатели Z₀"):
        st.write(
            {
                "Радиус исключения Smith, Γ": zstats["smith_radius"],
                "Точек в общем диапазоне": meta["used_points"],
                "Точек ХХ вне своих исключённых областей": zstats["smith_open_kept_count"],
                "Точек КЗ вне своих исключённых областей": zstats["smith_short_kept_count"],
                "Частотных пар, где ХХ и КЗ одновременно вне зон": zstats["smith_kept_count"],
                "Точек, использованных в статистике Z₀": zstats["selected_count"],
                "Доля исходных точек, оставшихся для Z₀, %": zstats["selected_fraction"],
                "Физически допустимые среди прошедших Smith-фильтр, %":
                    zstats["physical_fraction_after_smith"],
                "Медиана Im(Z₀), Ом": zstats["median_im"],
                "Медиана |Im/Re|, %": zstats["im_median_pct"],
                "90-й процентиль |Im/Re|, %": zstats["im_p90_pct"],
                "Разброс между частотными участками, %": zstats["band_spread_pct"],
                "Медианы Re(Z₀) по частотным участкам, Ом": zstats["band_medians"],
            }
        )
        for criterion, passed in zstats["conditions"].items():
            st.write(("✅ " if passed else "❌ ") + criterion)

    st.subheader("Таблицы и выгрузка результатов")
    st.download_button(
        "Скачать подробную таблицу Z₀ и фильтрации (CSV)",
        data=result["detail_df"].to_csv(index=False).encode("utf-8-sig"),
        file_name="cable_detailed_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.download_button(
        "Скачать таблицу резонансов (CSV)",
        data=result["resonance_df"].to_csv(index=False).encode("utf-8-sig"),
        file_name="cable_resonances.csv",
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("Показать таблицу резонансов"):
        st.dataframe(result["resonance_df"], use_container_width=True, hide_index=True)

    with st.expander("Показать подробную таблицу измерений"):
        st.dataframe(result["detail_df"], use_container_width=True, hide_index=True)
