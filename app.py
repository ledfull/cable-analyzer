from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import skrf as rf
import streamlit as st


# ================================================================
# Defaults and diagnostic thresholds
# ================================================================
C_LIGHT = 299_792_458.0
VF_MIN = 0.40
VF_MAX = 1.00
RESONANCE_Z0_FRACTION = 0.50
MIN_RESONANCES = 4
MIN_R2 = 0.995
MAX_REL_RESIDUAL = 0.02
MAX_GAP_RATIO = 1.50


# ================================================================
# Data loading
# ================================================================
def load_touchstone(uploaded_file) -> rf.Network:
    """Load an uploaded Touchstone file via a temporary .s1p file."""
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    if suffix not in {".s1p", ".s1"}:
        raise ValueError(f"Ожидается файл .s1p, получен: {uploaded_file.name}")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".s1p", delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name
        return rf.Network(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def check_frequencies(net: rf.Network, label: str) -> None:
    f = np.asarray(net.f, dtype=float)
    if f.ndim != 1 or len(f) < 3:
        raise ValueError(f"{label}: недостаточно частотных точек")
    if not np.all(np.isfinite(f)):
        raise ValueError(f"{label}: частотная сетка содержит NaN или Inf")
    if np.any(np.diff(f) <= 0):
        raise ValueError(f"{label}: частоты должны строго возрастать")
    if net.nports != 1:
        raise ValueError(f"{label}: нужен однопортовый файл .s1p")


def reference_impedance(net: rf.Network) -> float:
    return float(np.median(np.real(net.z0[:, 0])))


def interp_complex(f_target, f_source, z_source):
    return (
        np.interp(f_target, f_source, np.real(z_source))
        + 1j * np.interp(f_target, f_source, np.imag(z_source))
    )


# ================================================================
# Numerical routines (same calculation approach as the console app)
# ================================================================
def continuous_sqrt(values: np.ndarray) -> np.ndarray:
    """Choose a positive-real square-root branch, with continuity near Re=0."""
    roots = np.sqrt(np.asarray(values, dtype=complex))
    result = np.empty_like(roots)

    for i, root in enumerate(roots):
        tol = 1e-10 * max(1.0, abs(root))
        if abs(root.real) > tol:
            result[i] = root if root.real > 0 else -root
        elif i == 0:
            result[i] = root if root.imag >= 0 else -root
        else:
            result[i] = min((root, -root), key=lambda x: abs(x - result[i - 1]))

    return result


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

        resonances.append({
            "frequency": float(f_zero),
            "magnitude": float(mag_zero),
            "relative_magnitude": float(ratio),
            "slope": float(slope),
        })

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

    order = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(order, f_res, 1)
    fitted = intercept + slope * order
    residuals = f_res - fitted
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((f_res - np.mean(f_res))**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rms = float(np.sqrt(np.mean(residuals**2)))
    rms_relative = rms / slope if slope > 0 else np.inf

    sxx = float(np.sum((order - np.mean(order))**2))
    slope_se = (
        np.sqrt(ss_res / (n - 2) / sxx)
        if n > 2 and sxx > 0 else np.nan
    )
    vf = 2.0 * cable_length * slope / C_LIGHT
    vf_se = 2.0 * cable_length * slope_se / C_LIGHT

    intervals = np.diff(f_res)
    gap_ratio = (
        float(np.max(intervals) / np.median(intervals))
        if len(intervals) and np.median(intervals) > 0 else np.inf
    )

    result.update({
        "vf": float(vf),
        "delta_f": float(slope),
        "r2": float(r2),
        "rms_relative": float(rms_relative),
        "slope_error_vf": float(vf_se),
        "max_gap_ratio": gap_ratio,
        "intercept": float(intercept),
        "fitted": fitted,
    })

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


# ================================================================
# Complete analysis
# ================================================================
def analyze(
    open_upload,
    short_upload,
    cable_length: float,
    f_min_mhz: float,
    f_max_mhz: float,
) -> dict[str, Any]:
    net_open = load_touchstone(open_upload)
    net_short = load_touchstone(short_upload)

    check_frequencies(net_open, "ХХ")
    check_frequencies(net_short, "КЗ")

    f_open = np.asarray(net_open.f, dtype=float)
    f_short = np.asarray(net_short.f, dtype=float)
    z_open_source = net_open.z[:, 0, 0]
    z_short_source = net_short.z[:, 0, 0]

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
        grid_note = "Частотные сетки совпадают; интерполяция не выполнялась."
    elif len(f_open) <= len(f_short):
        mask = (f_open >= f_low) & (f_open <= f_high)
        freqs = f_open[mask]
        z_open = z_open_source[mask]
        z_short = interp_complex(freqs, f_short, z_short_source)
        grid_note = "Сетки различаются; КЗ интерполировано на сетку ХХ."
    else:
        mask = (f_short >= f_low) & (f_short <= f_high)
        freqs = f_short[mask]
        z_short = z_short_source[mask]
        z_open = interp_complex(freqs, f_open, z_open_source)
        grid_note = "Сетки различаются; ХХ интерполировано на сетку КЗ."

    if len(freqs) < 20:
        raise ValueError("Слишком мало точек в общем частотном диапазоне")

    z0 = continuous_sqrt(z_open * z_short)
    valid = (
        np.isfinite(z0.real)
        & np.isfinite(z0.imag)
        & (z0.real > 0)
    )
    if not np.any(valid):
        raise ValueError("Не удалось получить физически допустимые значения Z₀")

    z0_valid = z0[valid]
    freqs_z0 = freqs[valid]
    re_z0 = z0_valid.real
    im_z0 = z0_valid.imag
    abs_z0 = np.abs(z0_valid)

    z0_median = float(np.median(re_z0))
    z0_im_median = float(np.median(im_z0))
    z0_abs_median = float(np.median(abs_z0))
    mad = float(np.median(np.abs(re_z0 - z0_median)))
    robust_sigma = 1.4826 * mad
    robust_cv = 100.0 * robust_sigma / z0_median if z0_median else np.inf
    im_ratio = 100.0 * np.abs(im_z0) / np.maximum(np.abs(re_z0), 1e-15)
    im_median_pct = float(np.median(im_ratio))
    im_p90_pct = float(np.percentile(im_ratio, 90))

    bins = [idx for idx in np.array_split(np.arange(len(freqs_z0)), 5) if len(idx)]
    band_medians = np.array([np.median(re_z0[idx]) for idx in bins])
    band_spread_pct = (
        float(100.0 * (band_medians.max() - band_medians.min()) / z0_median)
        if z0_median else np.inf
    )
    valid_fraction = 100.0 * float(valid.sum()) / len(freqs)

    z0_conditions = {
        "Доля физически допустимых точек ≥ 98%": valid_fraction >= 98,
        "Robust CV ≤ 2%": robust_cv <= 2,
        "Медиана |Im/Re| ≤ 3%": im_median_pct <= 3,
        "90-й процентиль |Im/Re| ≤ 10%": im_p90_pct <= 10,
        "Разброс между частотными участками ≤ 3%": band_spread_pct <= 3,
    }
    z0_score = sum(z0_conditions.values())
    z0_quality = "ВЫСОКАЯ" if z0_score >= 4 else (
        "УДОВЛЕТВОРИТЕЛЬНАЯ" if z0_score >= 2 else "НИЗКАЯ"
    )

    res_open, rejected_open = find_resonances(freqs, z_open, z0_abs_median)
    res_short, rejected_short = find_resonances(freqs, z_short, z0_abs_median)
    fit_open = fit_vf(res_open, cable_length)
    fit_short = fit_vf(res_short, cable_length)

    valid_fits = [x for x in (fit_open, fit_short) if np.isfinite(x["vf"])]
    vf_final = np.nan
    vf_fit_error = np.nan
    vf_difference_pct = np.nan

    if len(valid_fits) == 2:
        vf_final = (fit_open["vf"] + fit_short["vf"]) / 2.0
        vf_fit_error = np.sqrt(
            fit_open["slope_error_vf"]**2 + fit_short["slope_error_vf"]**2
        ) / 2.0
        vf_difference_pct = (
            100.0 * abs(fit_open["vf"] - fit_short["vf"]) / vf_final
            if vf_final else np.inf
        )
        if fit_open["reliable"] and fit_short["reliable"] and vf_difference_pct <= 2:
            vf_quality = "ВЫСОКАЯ"
        elif vf_difference_pct <= 5:
            vf_quality = "УДОВЛЕТВОРИТЕЛЬНАЯ"
        else:
            vf_quality = "НИЗКАЯ"
    elif len(valid_fits) == 1:
        vf_final = valid_fits[0]["vf"]
        vf_fit_error = valid_fits[0]["slope_error_vf"]
        vf_quality = "ОГРАНИЧЕННАЯ"
    else:
        vf_quality = "НЕ ОПРЕДЕЛЕНА"

    detail_df = pd.DataFrame({
        "freq_MHz": freqs / 1e6,
        "Z_open_Re_Ohm": z_open.real,
        "Z_open_Im_Ohm": z_open.imag,
        "Z_short_Re_Ohm": z_short.real,
        "Z_short_Im_Ohm": z_short.imag,
        "Z0_Re_Ohm": z0.real,
        "Z0_Im_Ohm": z0.imag,
        "Z0_abs_Ohm": np.abs(z0),
        "valid_Z0": valid,
    })

    resonance_rows = []
    for termination, items in (("ХХ", res_open), ("КЗ", res_short)):
        for index, item in enumerate(items, start=1):
            resonance_rows.append({
                "termination": termination,
                "order": index,
                "frequency_MHz": item["frequency"] / 1e6,
                "magnitude_Ohm": item["magnitude"],
                "relative_magnitude": item["relative_magnitude"],
                "slope_Ohm_per_Hz": item["slope"],
            })
    resonance_df = pd.DataFrame(resonance_rows)

    return {
        "freqs": freqs,
        "z_open": z_open,
        "z_short": z_short,
        "z0": z0,
        "valid": valid,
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
            "valid_fraction": valid_fraction,
            "quality": z0_quality,
            "conditions": z0_conditions,
            "score": z0_score,
        },
        "vf_stats": {
            "vf": vf_final,
            "fit_error": vf_fit_error,
            "difference_pct": vf_difference_pct,
            "quality": vf_quality,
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


# ================================================================
# Streamlit UI
# ================================================================
st.set_page_config(
    page_title="Анализ коаксиального кабеля",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Анализ параметров коаксиального кабеля")
st.caption("Определение волнового сопротивления Z₀ и коэффициента укорочения VF по измерениям S₁₁ при ХХ и КЗ.")

with st.sidebar:
    st.header("Параметры измерения")
    cable_length = st.number_input(
        "Длина кабеля, м", min_value=0.001, max_value=10000.0,
        value=0.92, step=0.01, format="%.4f",
    )
    f_min_mhz = st.number_input(
        "Начальная частота, МГц", min_value=0.001,
        max_value=100000.0, value=150.0, step=10.0,
    )
    f_max_mhz = st.number_input(
        "Конечная частота, МГц", min_value=0.002,
        max_value=100000.0, value=1500.0, step=10.0,
    )
    st.divider()
    st.caption("Диагностические пороги алгоритма находятся в коде приложения. Они не являются нормативными метрологическими допусками.")

with st.form("measurement_form"):
    col1, col2 = st.columns(2)
    with col1:
        open_file = st.file_uploader(
            "Файл измерения ХХ (.s1p)", type=["s1p"], key="open_file"
        )
    with col2:
        short_file = st.file_uploader(
            "Файл измерения КЗ (.s1p)", type=["s1p"], key="short_file"
        )
    submitted = st.form_submit_button("Рассчитать параметры кабеля", type="primary", use_container_width=True)

if submitted:
    if open_file is None or short_file is None:
        st.error("Загрузите оба файла: измерение ХХ и измерение КЗ.")
    elif f_min_mhz >= f_max_mhz:
        st.error("Начальная частота должна быть меньше конечной.")
    else:
        try:
            with st.spinner("Выполняется анализ измерений..."):
                result = analyze(
                    open_file, short_file, cable_length, f_min_mhz, f_max_mhz
                )
            st.session_state["analysis_result"] = result
            st.session_state["analysis_filenames"] = (open_file.name, short_file.name)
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
        f"Использовано точек: {meta['used_points']}. {meta['grid_note']}"
    )

    st.subheader("Итоговые параметры")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Волновое сопротивление")
        st.metric("Медиана Re(Z₀)", f'{zstats["median_re"]:.3f} Ом')
        st.metric("Медиана |Z₀|", f'{zstats["median_abs"]:.3f} Ом')
        st.metric("Robust sigma", f'{zstats["robust_sigma"]:.3f} Ом')
        st.metric("Относительный разброс", f'{zstats["robust_cv"]:.2f} %')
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
                if np.isfinite(vstats["difference_pct"]) else "Недоступно",
            )
            st.metric("Фазовая скорость", f'{vstats["vf"] * C_LIGHT / 1e6:.3f} млн м/с')
        else:
            st.warning("VF определить не удалось по найденным резонансам.")
        if vstats["quality"] == "ВЫСОКАЯ":
            st.success(f'Оценка надёжности VF: {vstats["quality"]}')
        elif vstats["quality"] in ("УДОВЛЕТВОРИТЕЛЬНАЯ", "ОГРАНИЧЕННАЯ"):
            st.warning(f'Оценка надёжности VF: {vstats["quality"]}')
        else:
            st.error(f'Оценка надёжности VF: {vstats["quality"]}')

    st.info(
        "Показатели надёжности являются внутренними диагностическими критериями программы. "
        "Ошибка регрессии VF не включает неопределённость длины, калибровки VNA, разъёмов и окончаний ХХ/КЗ."
    )

    st.subheader("Диагностика волнового сопротивления")
    c1, c2 = st.columns(2)
    with c1:
        fig_z0 = go.Figure()
        fig_z0.add_trace(go.Scatter(x=result["freqs"] / 1e6,
                                    y=result["z0"].real, name="Re(Z₀)", mode="lines"))
        fig_z0.add_trace(go.Scatter(x=result["freqs"] / 1e6,
                                    y=np.abs(result["z0"]), name="|Z₀|", mode="lines"))
        fig_z0.update_layout(title="Действительная часть и модуль Z₀", xaxis_title="Частота, МГц", yaxis_title="Ом", hovermode="x unified")
        st.plotly_chart(fig_z0, use_container_width=True)
    with c2:
        fig_im = go.Figure()
        fig_im.add_trace(go.Scatter(x=result["freqs"] / 1e6,
                                    y=result["z0"].imag, name="Im(Z₀)", mode="lines"))
        fig_im.update_layout(title="Мнимая часть Z₀", xaxis_title="Частота, МГц", yaxis_title="Ом", hovermode="x unified")
        st.plotly_chart(fig_im, use_container_width=True)

    st.subheader("Исходные импедансы ХХ и КЗ")
    fig_inputs = go.Figure()
    freq_mhz = result["freqs"] / 1e6
    fig_inputs.add_trace(go.Scatter(x=freq_mhz, y=np.abs(result["z_open"]), name="|Z ХХ|", mode="lines"))
    fig_inputs.add_trace(go.Scatter(x=freq_mhz, y=np.abs(result["z_short"]), name="|Z КЗ|", mode="lines"))
    fig_inputs.update_layout(title="Модули входных импедансов", xaxis_title="Частота, МГц", yaxis_title="Ом", yaxis_type="log", hovermode="x unified")
    st.plotly_chart(fig_inputs, use_container_width=True)

    st.subheader("Резонансы и регрессия VF")
    fig_res = go.Figure()
    for label, fit, color in (("ХХ", fit_open, "#1f77b4"), ("КЗ", fit_short, "#d62728")):
        if fit["n"]:
            order = np.arange(1, fit["n"] + 1)
            fig_res.add_trace(go.Scatter(x=order, y=fit["resonances"] / 1e6, mode="markers", name=f"Резонансы {label}"))
            if len(fit["fitted"]):
                fig_res.add_trace(go.Scatter(x=order, y=fit["fitted"] / 1e6, mode="lines", name=f"Регрессия {label}"))
    fig_res.update_layout(title="Частота резонанса от порядкового номера", xaxis_title="Порядковый номер найденного резонанса", yaxis_title="Частота, МГц", hovermode="closest")
    st.plotly_chart(fig_res, use_container_width=True)

    fit_cols = st.columns(2)
    for col, label, fit in ((fit_cols[0], "ХХ", fit_open), (fit_cols[1], "КЗ", fit_short)):
        with col:
            st.markdown(f"**{label}:** {fit['n']} резонансов")
            if np.isfinite(fit["vf"]):
                st.write(f"VF = {fit['vf']:.6f}; Δf = {fit['delta_f']/1e6:.4f} МГц; R² = {fit['r2']:.8f}")
            if fit["reliable"]:
                st.success("Регрессия прошла заданные проверки")
            else:
                st.warning("; ".join(fit["reasons"]) if fit["reasons"] else "Требуется проверка")

    with st.expander("Подробные диагностические показатели Z₀"):
        st.write({
            "Медиана Im(Z₀), Ом": zstats["median_im"],
            "Медиана |Im/Re|, %": zstats["im_median_pct"],
            "90-й процентиль |Im/Re|, %": zstats["im_p90_pct"],
            "Разброс между пятью частотными участками, %": zstats["band_spread_pct"],
            "Физически допустимые точки, %": zstats["valid_fraction"],
        })
        for criterion, passed in zstats["conditions"].items():
            st.write(("✅ " if passed else "❌ ") + criterion)

    st.subheader("Таблицы и выгрузка результатов")
    st.download_button(
        "Скачать подробную таблицу Z₀ (CSV)",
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
